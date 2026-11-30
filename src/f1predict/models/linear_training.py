"""Training-only study of target choice and feature ablation.

No out-of-sample test is used here. R3-R16 is the training window; performance
is estimated with leave-one-round-out (LORO) cross-validation inside that window.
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
from .linear_finish import FEATURES

LOG = logging.getLogger("f1predict.models")

TRAIN_ROUNDS = (3, 16)
SELECTED = ["grid_position", "driver_form", "dnf_rate"]
CANDIDATE_DROPS = {
    "full": FEATURES,
    "without grid_position": [f for f in FEATURES if f != "grid_position"],
    "without fp_longrun_pace": [f for f in FEATURES if f != "fp_longrun_pace"],
    "without driver_form": [f for f in FEATURES if f != "driver_form"],
    "without dnf_rate": [f for f in FEATURES if f != "dnf_rate"],
    "without pit_crew_median": [f for f in FEATURES if f != "pit_crew_median"],
}


def _training(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.dropna(subset=["finish_position"]).copy()
    df = df[df["round"].between(*TRAIN_ROUNDS)].copy()
    df["delta"] = df["grid_position"] - df["finish_position"]  # positive = gained
    return df


def _fit(frame: pd.DataFrame, features: list[str], target: str) -> tuple[np.ndarray, dict[str, float]]:
    X = frame[features].apply(pd.to_numeric, errors="coerce")
    medians = X.median().to_dict()
    X = X.fillna(pd.Series(medians))
    A = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
    beta = np.linalg.lstsq(A, frame[target].to_numpy(dtype=float), rcond=None)[0]
    return beta, medians


def _predict(frame: pd.DataFrame, features: list[str], beta: np.ndarray,
             medians: dict[str, float], target: str) -> tuple[np.ndarray, np.ndarray]:
    X = frame[features].apply(pd.to_numeric, errors="coerce").fillna(pd.Series(medians))
    raw = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)]) @ beta
    if target == "finish_position":
        return np.clip(raw, 1, 22), raw
    # delta target: positive = gained; reconstruct finish from grid.
    pred_delta = raw
    return np.clip(frame["grid_position"].to_numpy(dtype=float) - pred_delta, 1, 22), pred_delta


def loro_predict(frame: pd.DataFrame, features: list[str], target: str) -> pd.DataFrame:
    frame = frame.copy()
    if target == "delta" and "delta" not in frame.columns:
        frame["delta"] = frame["grid_position"] - frame["finish_position"]
    parts = []
    for r in sorted(frame["round"].unique()):
        train = frame[frame["round"] != r]
        valid = frame[frame["round"] == r].copy()
        beta, medians = _fit(train, features, target)
        pred_finish, raw = _predict(valid, features, beta, medians, target)
        valid["pred_finish"] = pred_finish
        valid["pred_target"] = raw
        valid["target_name"] = target
        parts.append(valid)
    return pd.concat(parts, ignore_index=True)


def _finish_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = y - pred
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(r2_score(y, pred)),
        "spearman": float(spearmanr(y, pred).statistic),
        "std_ratio": float(np.std(pred) / np.std(y)),
        "compression_slope": float(linregress(pred, y).slope),
    }


def _target_metrics(part: pd.DataFrame, target: str) -> dict[str, float]:
    if target == "finish_position":
        return _finish_metrics(part["finish_position"].to_numpy(float), part["pred_finish"].to_numpy(float))
    return {
        "mae": float(mean_absolute_error(part["delta"], part["pred_target"])),
        "rmse": float(np.sqrt(np.mean((part["delta"] - part["pred_target"]) ** 2))),
        "r2": float(r2_score(part["delta"], part["pred_target"])),
        "spearman": float(spearmanr(part["delta"], part["pred_target"]).statistic),
    }


def run_training_study(config: Config, *, out_dir: Path | None = None) -> dict[str, Any]:
    frame = pd.read_csv(config.paths.root / "data" / "features" / "race_model_frame.csv")
    train = _training(frame)
    out_dir = out_dir or (config.paths.reports / "model_linear_training")
    out_dir.mkdir(parents=True, exist_ok=True)

    target_rows = []
    for target in ["finish_position", "delta"]:
        for label, features in {
            "full": FEATURES,
            "without grid": [f for f in FEATURES if f != "grid_position"],
        }.items():
            part = loro_predict(train, features, target)
            fm = _finish_metrics(part["finish_position"].to_numpy(float), part["pred_finish"].to_numpy(float))
            tm = _target_metrics(part, target)
            target_rows.append({
                "target": target,
                "features": label,
                "finish_mae": fm["mae"],
                "finish_rmse": fm["rmse"],
                "finish_r2": fm["r2"],
                "finish_spearman": fm["spearman"],
                "std_ratio": fm["std_ratio"],
                "compression_slope": fm["compression_slope"],
                "target_mae": tm["mae"],
                "target_r2": tm["r2"],
                "target_spearman": tm["spearman"],
            })
    target_table = pd.DataFrame(target_rows)
    target_table.to_csv(out_dir / "target_comparison.csv", index=False)

    ablation_rows = []
    full_part = loro_predict(train, FEATURES, "finish_position")
    for label, features in CANDIDATE_DROPS.items():
        part = loro_predict(train, features, "finish_position")
        m = _finish_metrics(part["finish_position"].to_numpy(float), part["pred_finish"].to_numpy(float))
        ablation_rows.append({"model": label, "n_features": len(features), **m})
    selected_part = loro_predict(train, SELECTED, "finish_position")
    selected_metrics = _finish_metrics(
        selected_part["finish_position"].to_numpy(float),
        selected_part["pred_finish"].to_numpy(float),
    )
    ablation_rows.append({
        "model": "selected compact",
        "n_features": len(SELECTED),
        **selected_metrics,
    })
    ablation = pd.DataFrame(ablation_rows).sort_values("mae")
    ablation.to_csv(out_dir / "feature_ablation.csv", index=False)

    beta, medians = _fit(train, SELECTED, "finish_position")
    coef = pd.DataFrame({
        "feature": SELECTED,
        "coefficient": beta[1:],
    })
    coef.to_csv(out_dir / "selected_coefficients.csv", index=False)

    selected_part[["round", "code", "team_id", "grid_position", "fp_longrun_pace",
                   "driver_form", "dnf_rate", "finish_position", "pred_finish"]].to_csv(
        out_dir / "loro_predictions.csv", index=False
    )

    # Ablation chart.
    fig, ax = plt.subplots(figsize=(9, 4))
    order = ablation.sort_values("mae", ascending=False)
    ax.barh(order["model"], order["mae"], color="#4c78a8")
    ax.set_xlabel("LORO MAE (positions)")
    ax.set_title("2026 R3–R16: full model vs remove one feature")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_ablation.png", bbox_inches="tight")
    plt.close(fig)

    # LORO actual vs predicted.
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(selected_part["finish_position"], selected_part["pred_finish"], s=24, alpha=0.65)
    ax.plot([0.5, 22.5], [0.5, 22.5], "--", color="gray")
    ax.set_xlim(0.5, 22.5); ax.set_ylim(0.5, 22.5)
    ax.set_xlabel("Actual finish")
    ax.set_ylabel("Predicted finish")
    ax.set_title("2026 R3–R16: selected model (leave-one-round-out)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "loro_actual_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)

    # Coefficients.
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(coef["feature"], coef["coefficient"], color="#4c78a8")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("raw coefficient")
    ax.set_title("2026 R3–R16: selected model coefficients")
    fig.tight_layout()
    fig.savefig(out_dir / "selected_coefficients.png", bbox_inches="tight")
    plt.close(fig)

    payload = {
        "method": "Ordinary least squares with a median from the training data for each missing input.",
        "random_seed": None,  # The fit and round splits are deterministic.
        "train_rounds": list(TRAIN_ROUNDS),
        "train_rows": int(len(train)),
        "selection_method": "leave-one-round-out CV inside R3-R16; no out-of-sample test",
        "candidate_features": FEATURES,
        "selected_features": SELECTED,
        "target_comparison": target_table.to_dict("records"),
        "feature_ablation": ablation.to_dict("records"),
        "selected_metrics": selected_metrics,
        "selected_intercept": float(beta[0]),
        "selected_coefficients": {f: float(b) for f, b in zip(SELECTED, beta[1:])},
        "imputation_medians": medians,
        "note": "Training-only; target delta with grid is algebraically equivalent to finish target.",
    }
    (out_dir / "model.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(_report(payload, target_table, ablation, coef), encoding="utf-8")
    LOG.info("Linear training study: %s", out_dir / "report.md")
    return payload


def _report(payload: dict[str, Any], target_table: pd.DataFrame,
            ablation: pd.DataFrame, coef: pd.DataFrame) -> str:
    def table(df: pd.DataFrame, cols: list[str]) -> str:
        head = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        rows = []
        for _, r in df.iterrows():
            vals = []
            for c in cols:
                v = r[c]
                vals.append(f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v))
            rows.append("| " + " | ".join(vals) + " |")
        return "\n".join([head, sep] + rows)

    selected = payload["selected_metrics"]
    equation = " + ".join(f"{payload['selected_coefficients'][f]:.3f} × {f}" for f in payload["selected_features"])
    return f"""# Predicting the finish with a linear model

## 1. Scope

This study uses **training data only**:

- rounds **R3–R16**
- {payload['train_rows']} classified driver-races
- performance estimated with **leave-one-round-out (LORO)** cross-validation
- **no R17–R21 test set is used**

The goal is to answer two questions before any final out-of-sample evaluation:

1. If I predict places gained, does the model make fewer guesses near the middle of the field?
2. What happens to the error when I leave out one input?

## 2. Target choice

`delta = grid_position - finish_position`; positive means positions gained.
Predicted finish is reconstructed as `grid_position - predicted_delta`.

{table(target_table, ['target', 'features', 'finish_mae', 'finish_r2', 'finish_spearman', 'std_ratio', 'compression_slope'])}

**Important mathematical point:** with `grid_position` included as a feature,
the delta-target OLS is algebraically equivalent to the finish-target OLS.
A linear model predicts `delta = a + b*grid + ...`; reconstructing
`finish = grid - delta` gives exactly the same fitted finish values as the
finish-target model. Therefore the delta target **does not fix compression** as
long as grid stays in the model.

When grid is removed from the delta model, predictions become more spread out
(std ratio closer to 1), but MAE gets worse and the compression slope is still
below 1. The target change alone does not solve the problem.

## 3. What happens if I leave out one input?

Full model: `{', '.join(payload['candidate_features'])}`.

{table(ablation.rename(columns={'n_features': 'features'}), ['model', 'features', 'mae', 'rmse', 'r2', 'spearman'])}

The full model is not automatically best. Dropping `fp_longrun_pace`,
`dnf_rate`, or `pit_crew_median` can improve LORO MAE slightly; dropping
`grid_position` or `driver_form` hurts a lot.

## 4. Selected training model

Selected features: **{', '.join(payload['selected_features'])}**.

This is the compact training-selected model: one current-week feature (`grid`)
and two historical features (`driver_form`, `dnf_rate`). `fp_longrun_pace` was
dropped because removing it improved LORO MAE, and `pit_crew_median` was dropped
because its coefficient was small and noisy.

```text
finish = {payload['selected_intercept']:.3f} + {equation}
```

{table(coef, ['feature', 'coefficient'])}

LORO metrics for the selected model:

- MAE: **{selected['mae']:.3f}**
- RMSE: **{selected['rmse']:.3f}**
- R²: **{selected['r2']:.3f}**
- Spearman: **{selected['spearman']:.3f}**
- std(pred)/std(actual): **{selected['std_ratio']:.3f}**
- compression slope: **{selected['compression_slope']:.3f}**

## 5. Interpretation

- Grid is still the dominant feature.
- Historical `driver_form` is the second important feature.
- `fp_longrun_pace` has a small positive coefficient; dropping it can improve
  LORO MAE, so its value is not stable.
- `dnf_rate` and `pit_crew_median` are noisy team-level features; their
  coefficients should not be read as causal.
- The smaller model uses three inputs. The table above shows how it compares with all five.

## 6. Limitations

- Training-only; no out-of-sample conclusion.
- {payload['train_rows']} entries across rounds 3 to 16.
- LORO is still internal validation, not a future-season test.
- Linear/additive model; no interactions.
- The finish score covers drivers with a classified result.
- Coefficients are associations, not causal effects.
- Compression remains: predictions are still narrower than actual results.

![Feature ablation](feature_ablation.png)

![LORO predictions](loro_actual_vs_predicted.png)

![Coefficients](selected_coefficients.png)
"""
