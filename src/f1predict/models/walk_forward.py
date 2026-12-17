"""Walk-forward validation: train only on races before the one being predicted."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr
from sklearn.metrics import mean_absolute_error, r2_score

from ..config import Config
from .pace_finish import BASIC_PACE_FEATURES, PACE_FEATURES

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
        "mean_error_pred_minus_actual": float(np.mean(pred - y)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(r2_score(y, pred)),
        "spearman": float(spearmanr(y, pred).statistic),
        "std_ratio": float(np.std(pred) / np.std(y)),
        "compression_slope": float(linregress(pred, y).slope),
        "n": int(len(y)),
    }


def _plot_pace_distribution(race: pd.DataFrame, path: Path) -> None:
    """Plot forecast and measured gaps for the same drivers in one race."""
    values = race[["basic_pace", PACE_TARGET]]
    lower = np.floor(values.min().min())
    upper = max(lower + 1, np.ceil(values.max().max()))
    edges = np.arange(lower, upper + 1)
    fig, ax = plt.subplots(figsize=(7.2, 3.4), layout="constrained")
    ax.hist([values["basic_pace"], values[PACE_TARGET]], bins=edges, rwidth=0.88,
            color=["#23678a", "#d08132"], label=["Four-input prediction", "Measured in the race"])
    ax.axvline(0, color="#444444", linestyle="--", linewidth=1)
    ax.set(title=f"Round {int(race['round'].iloc[0])} race pace · {len(race)} drivers",
           xlabel="Gap from the race reference lap (%)", ylabel="Number of drivers", xticks=edges)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_walk_forward(config: Config, *, out_dir: Path | None = None) -> dict[str, Any]:
    frame = pd.read_csv(config.paths.root / "data" / "features" / "race_model_frame.csv")
    if "season" in frame:
        frame = frame.loc[frame["season"].eq(config.season)].copy()
    out_dir = out_dir or (config.paths.reports / "walk_forward")
    out_dir.mkdir(parents=True, exist_ok=True)

    pace_models = {"basic_pace": BASIC_PACE_FEATURES, "pred_pace": PACE_FEATURES}
    rounds = sorted(frame.loc[frame["round"] <= TEST_ROUNDS[-1], "round"].unique())
    measured = frame.dropna(subset=[PACE_TARGET])
    first_fits = {}
    for column, features in pace_models.items():
        frame[column] = np.nan
        for r in rounds:
            train = measured[measured["round"] < r]
            if len(train) < 2:
                continue
            try:
                beta, med = _fit(train, features, PACE_TARGET)
            except ValueError:
                continue  # Early rounds may have no past results for a whole input.
            race = frame["round"] == r
            frame.loc[race, column] = _predict(frame.loc[race], features, beta, med)
            if r == TEST_ROUNDS[0]:
                first_fits[column] = {"intercept": float(beta[0]), "weights": dict(zip(features, beta[1:]))}

    # Compare both versions on the same entries, including when fitting the finish model.
    paired = frame.dropna(subset=[FINISH_TARGET, PACE_TARGET, *pace_models])
    finish_parts, pace_parts = [], []
    for r in TEST_ROUNDS:
        train = paired[paired["round"] < r]
        race = paired[paired["round"] == r].copy()
        if race.empty:
            continue
        pace_parts.append(race[["round", "code", PACE_TARGET, "pred_pace", "basic_pace"]])
        if len(train) < 2:
            continue
        for column, features in [
            ("direct", FINISH_DIRECT),
            ("finish_from_basic_pace", ["basic_pace", "grid_position", "dnf_rate"]),
            ("predicted_pace", FINISH_WITH_PACE),
        ]:
            beta, med = _fit(train, features, FINISH_TARGET)
            race[column] = np.clip(_predict(race, features, beta, med), 1, 22)
        # The measured-pace comparison uses a value that only becomes known after the race.
        past = measured[(measured["round"] < r) & measured[FINISH_TARGET].notna()]
        beta, med = _fit(past, FINISH_ACTUAL, FINISH_TARGET)
        race["actual_pace"] = np.clip(_predict(race, FINISH_ACTUAL, beta, med), 1, 22)
        race["grid_only"] = race["grid_position"].astype(float)
        race["actual_finish"] = race[FINISH_TARGET]
        finish_parts.append(race[["round", "code", "actual_finish", "grid_only", "direct",
                                  "predicted_pace", "actual_pace", "finish_from_basic_pace"]])

    preds = pd.concat(finish_parts, ignore_index=True) if finish_parts else pd.DataFrame()
    preds.to_csv(out_dir / "predictions.csv", index=False)
    pace_pred = pd.concat(pace_parts, ignore_index=True) if pace_parts else pd.DataFrame()
    pace_pred.to_csv(out_dir / "pace_predictions.csv", index=False)

    metrics = []
    if pace_parts:
        _plot_pace_distribution(pace_parts[0], out_dir / "race_pace_distribution.png")
        for col, name in [("basic_pace", "Pace (four inputs)"), ("pred_pace", "Pace (walk-forward)")]:
            metrics.append({"model": name, **_metrics(pace_pred[PACE_TARGET].to_numpy(), pace_pred[col].to_numpy())})
    for col, name in [("grid_only", "Grid only"), ("direct", "Direct finish"),
                      ("finish_from_basic_pace", "Finish from four-input pace"),
                      ("predicted_pace", "Two-stage predicted pace"),
                      ("actual_pace", "Conditional on actual pace")]:
        if not preds.empty:
            metrics.append({"model": name, **_metrics(preds["actual_finish"].to_numpy(float), preds[col].to_numpy(float))})
    table = pd.DataFrame(metrics)
    table.to_csv(out_dir / "metrics.csv", index=False)

    payload = {
        "test_rounds": list(TEST_ROUNDS),
        "pace_inputs": pace_models,
        "first_test_round_fits": first_fits,
        "method": "Ordinary least squares with an intercept (rcond=None). Missing inputs use training medians.",
        "random_seed": None,  # The fits and round splits are deterministic.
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
        f"Rounds {payload['test_rounds'][0]}–{payload['test_rounds'][-1]} gave "
        f"{payload['n_finish']} finish predictions and {payload['n_pace']} pace predictions.",
        "",
        "The four-input pace model uses practice, qualifying, the driver's gap to their teammate, and recent finishes.",
        "The five-input model adds the team's practice-to-race gap from earlier rounds.",
        "Bias is the average predicted value minus the measured value. The slope fits measured values against predictions.",
        "Pace errors are in percentage points and finish errors are in places.",
        "",
        "| Model | MAE | Bias | R² | Spearman | Slope | n |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"Pace (walk-forward)": "Pace (five inputs)", "Two-stage predicted pace": "Finish from five-input pace"}
    for row in table.to_dict("records"):
        label = labels.get(row["model"], row["model"])
        lines.append(
            f"| {label} | {row['mae']:.3f} | {row['mean_error_pred_minus_actual']:+.3f} | {row['r2']:.3f} | "
            f"{row['spearman']:.3f} | {row['compression_slope']:.3f} | {row['n']} |"
        )
    if payload["n_pace"]:
        lines += ["", "![Pace gaps in the first scored race](race_pace_distribution.png)"]
    lines.append("")
    return "\n".join(lines)
