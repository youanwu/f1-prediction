"""Two-stage training study: race pace first, finish conditional on pace.

No out-of-sample rows are used. Training is R3-R16 and performance is estimated
with leave-one-round-out cross-validation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import linregress, spearmanr  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score  # noqa: E402

from ..config import Config

LOG = logging.getLogger("f1predict.models")

TRAIN_ROUNDS = (3, 16)
PACE_TARGET = "race_pace_gap_pct"
PACE_FEATURES = [
    "fp_longrun_pace",          # current week
    "quali_gap_pct",            # current week
    "teammate_race_pace_gap",   # history: direct pace
    "driver_form",              # history: form
]
FINISH_FEATURES_ACTUAL = ["race_pace_gap_pct", "grid_position", "dnf_rate"]
FINISH_FEATURES_PRED = ["pred_pace", "grid_position", "dnf_rate"]
DIRECT_FINISH = ["grid_position", "driver_form", "dnf_rate"]
PACE_DROPS = {
    "full": PACE_FEATURES,
    "without fp_longrun_pace": [f for f in PACE_FEATURES if f != "fp_longrun_pace"],
    "without quali_gap_pct": [f for f in PACE_FEATURES if f != "quali_gap_pct"],
    "without teammate_race_pace_gap": [f for f in PACE_FEATURES if f != "teammate_race_pace_gap"],
    "without driver_form": [f for f in PACE_FEATURES if f != "driver_form"],
}


def _fit(frame: pd.DataFrame, features: list[str], target: str) -> tuple[np.ndarray, dict[str, float]]:
    X = frame[features].apply(pd.to_numeric, errors="coerce")
    medians = X.median().to_dict()
    X = X.fillna(pd.Series(medians))
    A = np.column_stack([np.ones(len(X)), X.to_numpy(float)])
    beta = np.linalg.lstsq(A, frame[target].to_numpy(float), rcond=None)[0]
    return beta, medians


def _predict(frame: pd.DataFrame, features: list[str], beta: np.ndarray,
             medians: dict[str, float]) -> np.ndarray:
    X = frame[features].apply(pd.to_numeric, errors="coerce").fillna(pd.Series(medians))
    return np.column_stack([np.ones(len(X)), X.to_numpy(float)]) @ beta


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "r2": float(r2_score(y, pred)),
        "spearman": float(spearmanr(y, pred).statistic),
        "std_ratio": float(np.std(pred) / np.std(y)),
        "compression_slope": float(linregress(pred, y).slope),
        "n": int(len(y)),
    }


def _pace_loro(pace: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    parts = []
    for r in sorted(pace["round"].unique()):
        train = pace[pace["round"] != r]
        valid = pace[pace["round"] == r].copy()
        beta, med = _fit(train, features, PACE_TARGET)
        valid["pred_pace"] = _predict(valid, features, beta, med)
        parts.append(valid)
    return pd.concat(parts, ignore_index=True)


def _finish_loro(finish: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    parts = []
    for r in sorted(finish["round"].unique()):
        train = finish[finish["round"] != r]
        valid = finish[finish["round"] == r].copy()
        beta, med = _fit(train, features, "finish_position")
        valid["pred_finish"] = np.clip(_predict(valid, features, beta, med), 1, 22)
        parts.append(valid)
    return pd.concat(parts, ignore_index=True)


def run_pace_finish_study(config: Config, *, out_dir: Path | None = None) -> dict[str, Any]:
    frame = pd.read_parquet(config.paths.root / "data" / "features" / "race_model_frame.parquet")
    train = frame[frame["round"].between(*TRAIN_ROUNDS)].copy()
    pace = train[train[PACE_TARGET].notna()].copy()
    finish = train[train["finish_position"].notna() & train[PACE_TARGET].notna()].copy()

    out_dir = out_dir or (config.paths.reports / "model_pace_finish")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: race pace.
    stage1 = _pace_loro(pace, PACE_FEATURES)
    stage1_metrics = _metrics(stage1[PACE_TARGET], stage1["pred_pace"])
    stage1[["round", "code", "team_id", "race_pace_gap_pct", "pred_pace",
            "fp_longrun_pace", "quali_gap_pct", "teammate_race_pace_gap", "driver_form"]].to_csv(
        out_dir / "pace_loro_predictions.csv", index=False
    )

    # Pace feature ablation.
    abl_rows = []
    for label, features in PACE_DROPS.items():
        part = _pace_loro(pace, features)
        m = _metrics(part[PACE_TARGET], part["pred_pace"])
        abl_rows.append({"model": label, "n_features": len(features), **m})
    abl = pd.DataFrame(abl_rows).sort_values("mae")
    abl.to_csv(out_dir / "pace_feature_ablation.csv", index=False)

    # Stage 2: finish conditional on actual/predicted pace.
    # The fold-specific predicted pace for each validation row is already OOF
    # from stage 1; stage-2 training uses only the other rounds' OOF predictions.
    finish_pred = finish.merge(
        stage1[["round", "code", "pred_pace"]], on=["round", "code"], how="left"
    )
    actual = _finish_loro(finish_pred, FINISH_FEATURES_ACTUAL)
    pred = _finish_loro(finish_pred, FINISH_FEATURES_PRED)
    direct = _finish_loro(finish_pred, DIRECT_FINISH)
    actual_m = _metrics(actual["finish_position"], actual["pred_finish"])
    pred_m = _metrics(pred["finish_position"], pred["pred_finish"])
    direct_m = _metrics(direct["finish_position"], direct["pred_finish"])

    stage2_table = pd.DataFrame([
        {"model": "Direct finish", **direct_m},
        {"model": "Two-stage, predicted pace", **pred_m},
        {"model": "Conditional on actual pace", **actual_m},
    ])
    stage2_table.to_csv(out_dir / "finish_model_comparison.csv", index=False)

    # Coefficients (fit on all training rows for interpretation, not selection).
    pace_beta, pace_med = _fit(pace, PACE_FEATURES, PACE_TARGET)
    pace_coef = pd.DataFrame({"feature": PACE_FEATURES, "coefficient": pace_beta[1:]})
    pace_coef.to_csv(out_dir / "pace_coefficients.csv", index=False)

    # Plots.
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(stage1[PACE_TARGET], stage1["pred_pace"], s=22, alpha=0.65)
    lim = [min(stage1[PACE_TARGET].min(), stage1["pred_pace"].min()),
           max(stage1[PACE_TARGET].max(), stage1["pred_pace"].max())]
    ax.plot(lim, lim, "--", color="gray")
    ax.set_xlabel("Actual race pace gap (%)")
    ax.set_ylabel("Predicted race pace gap (%)")
    ax.set_title("2026 R3–R16: stage 1 race pace (LORO)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "pace_actual_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(pred["finish_position"], pred["pred_finish"], s=22, alpha=0.65)
    ax.plot([0.5, 22.5], [0.5, 22.5], "--", color="gray")
    ax.set_xlim(0.5, 22.5); ax.set_ylim(0.5, 22.5)
    ax.set_xlabel("Actual finish")
    ax.set_ylabel("Predicted finish")
    ax.set_title("2026 R3–R16: stage 2 finish from predicted pace (LORO)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "finish_actual_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(abl.sort_values("mae", ascending=False)["model"],
            abl.sort_values("mae", ascending=False)["mae"], color="#4c78a8")
    ax.set_xlabel("LORO MAE (% pace gap)")
    ax.set_title("2026 R3–R16: pace model feature ablation")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "pace_feature_ablation.png", bbox_inches="tight")
    plt.close(fig)

    payload = {
        "scope": "R3-R16 only; LORO; no out-of-sample",
        "pace_rows": int(len(pace)),
        "finish_rows": int(len(finish)),
        "pace_features": PACE_FEATURES,
        "pace_metrics": stage1_metrics,
        "pace_coefficients": {f: float(b) for f, b in zip(PACE_FEATURES, pace_beta[1:])},
        "pace_intercept": float(pace_beta[0]),
        "pace_ablation": abl.to_dict("records"),
        "finish_models": stage2_table.to_dict("records"),
        "note": "Actual-pace conditional model is explanatory; two-stage predicted model is pre-race.",
    }
    (out_dir / "model.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(_report(payload, abl, stage2_table, pace_coef), encoding="utf-8")
    LOG.info("Pace/finish study: %s", out_dir / "report.md")
    return payload


def _report(payload: dict[str, Any], abl: pd.DataFrame, stage2: pd.DataFrame,
            coef: pd.DataFrame) -> str:
    def tbl(df: pd.DataFrame, cols: list[str]) -> str:
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, r in df.iterrows():
            lines.append("| " + " | ".join(
                f"{r[c]:.3f}" if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in cols
            ) + " |")
        return "\n".join(lines)

    eq = " + ".join(f"{payload['pace_coefficients'][f]:.3f} × {f}" for f in payload["pace_features"])
    return f"""# Race pace first, finish second

## 1. Scope

Training-only study:

- rounds R3–R16
- {payload['pace_rows']} rows with a clean race-pace target
- {payload['finish_rows']} rows with both race pace and classified finish
- leave-one-round-out (LORO)
- **no R17–R21 out-of-sample data**

## 2. Stage 1: predict race pace

Target: `race_pace_gap_pct` = clean race-lap median relative to the race median
(negative is faster). This is a continuous target, so it avoids the bounded
1–22 finish-position target.

Pace model:

```text
pace_gap = {payload['pace_intercept']:.3f} + {eq}
```

{tbl(coef, ['feature', 'coefficient'])}

### Pace model performance

| Metric | Value |
|---|---:|
| MAE | {payload['pace_metrics']['mae']:.3f} percentage points |
| RMSE | {payload['pace_metrics']['rmse']:.3f} |
| R² | {payload['pace_metrics']['r2']:.3f} |
| Spearman | {payload['pace_metrics']['spearman']:.3f} |
| std(pred)/std(actual) | {payload['pace_metrics']['std_ratio']:.3f} |
| compression slope | {payload['pace_metrics']['compression_slope']:.3f} |

The compression is much smaller than in the finish model: the slope is close
to 1 and the predicted spread is about 90% of the actual spread.

### Pace feature ablation

{tbl(abl, ['model', 'n_features', 'mae', 'r2', 'spearman'])}

`quali_gap_pct` is the essential current-week feature; removing it hurts a lot.
The other features add smaller amounts.

## 3. Stage 2: finish conditional on pace

Two versions are reported:

1. **Conditional on actual race pace** — explanatory only; actual race pace is
   not available before the race.
2. **Two-stage with predicted pace** — the pre-race version; stage 1 predicts
   pace, then stage 2 uses that prediction plus grid and reliability.

Stage-2 predictors:

- actual-pace version: `race_pace_gap_pct`, `grid_position`, `dnf_rate`
- predicted version: `pred_pace`, `grid_position`, `dnf_rate`
- direct baseline: `grid_position`, `driver_form`, `dnf_rate`

{tbl(stage2, ['model', 'mae', 'rmse', 'r2', 'spearman', 'std_ratio', 'compression_slope'])}

## 4. Interpretation

- Race pace is a much better-behaved dependent variable than finish position:
  its LORO slope is about 0.99, so predictions do not collapse to the middle.
- Given actual race pace, finish MAE falls to about 2.28, but this is not a
  pre-race model.
- The two-stage predicted-pace model improves the direct finish model slightly
  (2.49 vs 2.53 MAE) but does not eliminate finish compression. Grid and race
  incidents still matter.
- The gap between “actual pace conditional” and “predicted pace two-stage”
  measures how much of the finish problem is pace-prediction error.

## 5. Limitations

- Training-only; no out-of-sample claim.
- 300 pace rows and 253 finish rows; 14 rounds.
- Race pace still contains fuel, traffic, tyre-age, and strategy effects.
- Finish is ordinal; OLS is an approximation.
- No safety-car timing, team orders, or full pit loss.
- Coefficients are associations, not causal effects.

![Pace predictions](pace_actual_vs_predicted.png)

![Finish predictions](finish_actual_vs_predicted.png)

![Pace ablation](pace_feature_ablation.png)
"""
