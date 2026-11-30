"""Walk-forward validation: train only on races before the one being predicted."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr
from sklearn.metrics import mean_absolute_error, r2_score

from ..config import Config
from .pace_finish import PACE_FEATURES

LOG = logging.getLogger("f1predict.models")

PACE_TARGET = "race_pace_gap_pct"
FINISH_TARGET = "finish_position"
FINISH_DIRECT = ["grid_position", "driver_form", "dnf_rate"]
FINISH_WITH_PACE = ["pred_pace", "grid_position", "dnf_rate"]
FINISH_ACTUAL = ["race_pace_gap_pct", "grid_position", "dnf_rate"]
TEST_ROUNDS = tuple(range(6, 17))


def _fit(frame: pd.DataFrame, features: list[str], target: str):
    X = frame[features].apply(pd.to_numeric, errors="coerce")
    medians = X.median().to_dict()
    if pd.isna(pd.Series(medians)).any():
        raise ValueError("A predictor has no training values in this fold.")
    X = X.fillna(pd.Series(medians))
    A = np.column_stack([np.ones(len(X)), X.to_numpy(float)])
    beta = np.linalg.lstsq(A, frame[target].to_numpy(float), rcond=None)[0]
    return beta, medians


def _predict(frame: pd.DataFrame, features: list[str], beta, medians) -> np.ndarray:
    X = frame[features].apply(pd.to_numeric, errors="coerce").fillna(pd.Series(medians))
    return np.column_stack([np.ones(len(X)), X.to_numpy(float)]) @ beta


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = y - pred
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(r2_score(y, pred)),
        "spearman": float(spearmanr(y, pred).statistic),
        "std_ratio": float(np.std(pred) / np.std(y)),
        "compression_slope": float(linregress(pred, y).slope),
        "n": int(len(y)),
    }


def run_walk_forward(config: Config, *, out_dir: Path | None = None) -> dict[str, Any]:
    frame = pd.read_csv(config.paths.root / "data" / "features" / "race_model_frame.csv")
    out_dir = out_dir or (config.paths.reports / "walk_forward")
    out_dir.mkdir(parents=True, exist_ok=True)

    # One pace prediction per row, using only rounds before that row.
    frame = frame.copy()
    frame["pred_pace_walk"] = np.nan
    for r in sorted(frame["round"].unique()):
        train = frame[(frame["round"] < r) & frame[PACE_TARGET].notna()]
        if len(train) < 2:
            continue
        try:
            beta, med = _fit(train, PACE_FEATURES, PACE_TARGET)
        except ValueError:
            continue
        test = frame["round"].eq(r) & frame[PACE_TARGET].notna()
        frame.loc[test, "pred_pace_walk"] = _predict(frame.loc[test], PACE_FEATURES, beta, med)

    rows = []
    pace_parts = []
    for r in TEST_ROUNDS:
        train_pace = frame[(frame["round"] < r) & frame[PACE_TARGET].notna()]
        test = frame[(frame["round"] == r) & frame[FINISH_TARGET].notna() & frame[PACE_TARGET].notna()].copy()
        if train_pace.empty or test.empty:
            continue
        # Stage 1: fit on past rounds, predict the current round.
        beta, med = _fit(train_pace, PACE_FEATURES, PACE_TARGET)
        test["pred_pace"] = _predict(test, PACE_FEATURES, beta, med)
        pace_parts.append(test[["round", "code", PACE_TARGET, "pred_pace"]].assign(
            pred_pace=test["pred_pace"]
        ))

        # Stage 2 training uses past rows and only their walk-forward pace estimates.
        train_finish = frame[
            (frame["round"] < r) & frame[FINISH_TARGET].notna() & frame["pred_pace_walk"].notna()
        ].copy()
        train_finish = train_finish.rename(columns={"pred_pace_walk": "pred_pace"})
        if len(train_finish) < 2:
            continue
        beta_d, med_d = _fit(train_finish, FINISH_DIRECT, FINISH_TARGET)
        beta_p, med_p = _fit(train_finish, FINISH_WITH_PACE, FINISH_TARGET)
        # Actual-pace model is explanatory and uses realised pace for the test row.
        fit_actual = frame[(frame["round"] < r) & frame[FINISH_TARGET].notna()]
        beta_a, med_a = _fit(fit_actual, FINISH_ACTUAL, FINISH_TARGET)

        direct = _predict(test, FINISH_DIRECT, beta_d, med_d)
        with_pace = _predict(test, FINISH_WITH_PACE, beta_p, med_p)
        actual = _predict(test, FINISH_ACTUAL, beta_a, med_a)
        for i, (_, row) in enumerate(test.iterrows()):
            rows.append({
                "round": int(row["round"]), "code": row["code"],
                "actual_finish": float(row[FINISH_TARGET]),
                "grid_only": float(row["grid_position"]),
                "direct": float(np.clip(direct[i], 1, 22)),
                "predicted_pace": float(np.clip(with_pace[i], 1, 22)),
                "actual_pace": float(np.clip(actual[i], 1, 22)),
            })

    preds = pd.DataFrame(rows)
    preds.to_csv(out_dir / "predictions.csv", index=False)
    pace_pred = pd.concat(pace_parts, ignore_index=True) if pace_parts else pd.DataFrame()
    pace_pred.to_csv(out_dir / "pace_predictions.csv", index=False)

    metrics = []
    if not pace_pred.empty:
        p = pace_pred.dropna()
        metrics.append({"model": "Pace (walk-forward)", **_metrics(p[PACE_TARGET].to_numpy(float), p["pred_pace"].to_numpy(float))})
    for col, name in [("grid_only", "Grid only"), ("direct", "Direct finish"),
                      ("predicted_pace", "Two-stage predicted pace"),
                      ("actual_pace", "Conditional on actual pace")]:
        if not preds.empty:
            metrics.append({"model": name, **_metrics(preds["actual_finish"].to_numpy(float), preds[col].to_numpy(float))})
    table = pd.DataFrame(metrics)
    table.to_csv(out_dir / "metrics.csv", index=False)

    payload = {
        "test_rounds": list(TEST_ROUNDS),
        "n_finish": len(preds),
        "n_pace": len(pace_pred),
        "metrics": table.to_dict("records"),
        "note": "Train on rounds strictly before each test round; no future races.",
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / "report.md").write_text(_report(payload, table), encoding="utf-8")
    LOG.info("Walk-forward: %s", out_dir / "report.md")
    return payload


def _report(payload: dict[str, Any], table: pd.DataFrame) -> str:
    lines = [
        "# Walk-forward check",
        "",
        "Each test round is predicted using only races before it. The pace prediction",
        "for a past race is also made only from races before that past race.",
        "",
        f"Test rounds: R{payload['test_rounds'][0]}–R{payload['test_rounds'][-1]}.",
        f"Finish predictions: {payload['n_finish']}; pace predictions: {payload['n_pace']}.",
        "",
        "| Model | MAE | R² | Spearman | slope | n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in table.to_dict("records"):
        lines.append(
            f"| {row['model']} | {row['mae']:.3f} | {row['r2']:.3f} | "
            f"{row['spearman']:.3f} | {row['compression_slope']:.3f} | {row['n']} |"
        )
    lines += [
        "",
        "This is a stricter check than leave-one-round-out: a race cannot learn from",
        "later races. The numbers will usually be less optimistic.",
        "",
    ]
    return "\n".join(lines)
