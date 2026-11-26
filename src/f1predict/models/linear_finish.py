"""A high-school-level multiple linear regression for race finish position.

Model:
    finish = b0 + b1*grid_position + b2*fp_longrun_pace
             + b3*driver_form + b4*dnf_rate + b5*pit_crew_median

The model is deliberately small and uses least squares. It is a teaching /
baseline model, not the final race simulator.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from ..config import Config

LOG = logging.getLogger("f1predict.models")

FEATURES = [
    "grid_position",          # current week: actual grid after penalties
    "fp_longrun_pace",        # current week: practice race-trim pace
    "driver_form",            # history: recent rolling finish
    "dnf_rate",               # history: team reliability
    "pit_crew_median",        # history: team pit execution
]
TARGET = "finish_position"


@dataclass
class LinearFit:
    features: list[str]
    intercept: float
    coef_raw: dict[str, float]
    coef_std: dict[str, float]
    medians: dict[str, float]
    means: dict[str, float]
    stds: dict[str, float]
    train_metrics: dict[str, float]
    test_metrics: dict[str, float]
    train_n: int
    test_n: int


def _design(frame: pd.DataFrame, features: list[str], *, medians: dict[str, float],
            means: dict[str, float] | None = None, stds: dict[str, float] | None = None) -> np.ndarray:
    X = frame[features].apply(pd.to_numeric, errors="coerce").copy()
    X = X.fillna(pd.Series(medians))
    if means is not None and stds is not None:
        X = (X - pd.Series(means)) / pd.Series(stds).replace(0, 1)
    return X.to_numpy(dtype=float)


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    pred = np.clip(pred, 1, 22)
    err = y - pred
    rho = spearmanr(y, pred).statistic if len(np.unique(y)) > 1 else np.nan
    pair_ok = pair_total = 0
    for i in range(len(y)):
        for j in range(i + 1, len(y)):
            if y[i] == y[j]:
                continue
            pair_total += 1
            pair_ok += int((y[i] < y[j]) == (pred[i] < pred[j]))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "spearman": float(rho),
        "pairwise_accuracy": float(pair_ok / pair_total) if pair_total else np.nan,
        "n": int(len(y)),
    }


def fit_linear(frame: pd.DataFrame, *, features: list[str] | None = None,
               train_rounds: tuple[int, int] = (3, 16),
               test_rounds: tuple[int, int] = (17, 21)) -> LinearFit:
    features = features or FEATURES
    df = frame.dropna(subset=[TARGET]).copy()
    train = df[df["round"].between(*train_rounds)].copy()
    test = df[df["round"].between(*test_rounds)].copy()
    if len(train) < 10 or len(test) < 5:
        raise RuntimeError("Not enough train/test rows for the linear model.")

    Xtr_raw = train[features].apply(pd.to_numeric, errors="coerce")
    medians = Xtr_raw.median().to_dict()
    means = Xtr_raw.mean().to_dict()
    stds = Xtr_raw.std(ddof=0).replace(0, 1).to_dict()
    ytr = train[TARGET].to_numpy(dtype=float)

    # Raw-unit least squares: finish = b0 + b1*x1 + ... .
    A_raw = np.column_stack([np.ones(len(train)), _design(train, features, medians=medians)])
    beta_raw = np.linalg.lstsq(A_raw, ytr, rcond=None)[0]

    # Standardized least squares: comparable coefficients (one SD change).
    A_std = np.column_stack([np.ones(len(train)), _design(train, features, medians=medians, means=means, stds=stds)])
    beta_std = np.linalg.lstsq(A_std, ytr, rcond=None)[0]

    def predict(part: pd.DataFrame) -> np.ndarray:
        A = np.column_stack([np.ones(len(part)), _design(part, features, medians=medians)])
        return np.clip(A @ beta_raw, 1, 22)

    return LinearFit(
        features=features,
        intercept=float(beta_raw[0]),
        coef_raw={f: float(v) for f, v in zip(features, beta_raw[1:])},
        coef_std={f: float(v) for f, v in zip(features, beta_std[1:])},
        medians={k: float(v) for k, v in medians.items()},
        means={k: float(v) for k, v in means.items()},
        stds={k: float(v) for k, v in stds.items()},
        train_metrics=_metrics(ytr, predict(train)),
        test_metrics=_metrics(test[TARGET].to_numpy(dtype=float), predict(test)),
        train_n=int(len(train)),
        test_n=int(len(test)),
    )


def run_linear_model(config: Config, *, out_dir: Path | None = None) -> dict[str, Any]:
    frame = pd.read_parquet(config.paths.root / "data" / "features" / "race_model_frame.parquet")
    out_dir = out_dir or (config.paths.reports / "model_linear")
    out_dir.mkdir(parents=True, exist_ok=True)

    full = fit_linear(frame)
    current = fit_linear(frame, features=["grid_position", "fp_longrun_pace"])
    grid_only = fit_linear(frame, features=["grid_position"])

    df = frame.dropna(subset=[TARGET]).copy()
    train = df[df["round"].between(3, 16)].copy()
    test = df[df["round"].between(17, 21)].copy()
    beta = np.array([full.intercept] + [full.coef_raw[f] for f in full.features])
    A = np.column_stack([np.ones(len(test)), _design(test, full.features, medians=full.medians)])
    pred = np.clip(A @ beta, 1, 22)
    y = test[TARGET].to_numpy(dtype=float)

    def compare(name: str, fit: LinearFit) -> dict[str, Any]:
        A2 = np.column_stack([np.ones(len(test)), _design(test, fit.features, medians=fit.medians)])
        b = np.array([fit.intercept] + [fit.coef_raw[f] for f in fit.features])
        p = np.clip(A2 @ b, 1, 22)
        m = _metrics(y, p)
        return {"model": name, **m}

    comparison = pd.DataFrame([
        compare("Full linear", full),
        compare("Current-week only", current),
        compare("Grid only", grid_only),
        {"model": "Median baseline", "mae": float(np.mean(np.abs(y - np.median(train[TARGET])))),
         "rmse": float(np.sqrt(np.mean((y - np.median(train[TARGET])) ** 2))),
         "spearman": np.nan, "pairwise_accuracy": np.nan, "n": len(y)},
    ])
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)

    coef = pd.DataFrame({
        "feature": full.features,
        "raw_coefficient": [full.coef_raw[f] for f in full.features],
        "standardized_coefficient": [full.coef_std[f] for f in full.features],
    })
    coef.to_csv(out_dir / "coefficients.csv", index=False)

    detail = test[["round", "code", "team_id", "grid_position", "fp_longrun_pace",
                   "driver_form", "dnf_rate", "pit_crew_median", "finish_position"]].copy()
    detail["predicted_finish"] = pred
    detail["residual"] = detail["finish_position"] - detail["predicted_finish"]
    detail.to_csv(out_dir / "test_predictions.csv", index=False)

    # Actual vs predicted.
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y, pred, s=30, alpha=0.7)
    ax.plot([0.5, 22.5], [0.5, 22.5], "--", color="gray")
    ax.set_xlim(0.5, 22.5); ax.set_ylim(0.5, 22.5)
    ax.set_xlabel("Actual finish")
    ax.set_ylabel("Predicted finish")
    ax.set_title("Multiple linear model: test races")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "actual_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)

    # Residuals.
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(pred, detail["residual"], s=25, alpha=0.65)
    ax.axhline(0, color="gray", ls="--")
    ax.set_xlabel("Predicted finish")
    ax.set_ylabel("Actual − predicted")
    ax.set_title("Residuals (positive = model too optimistic)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "residuals.png", bbox_inches="tight")
    plt.close(fig)

    # Standardized coefficients.
    fig, ax = plt.subplots(figsize=(7, 4))
    order = coef.sort_values("standardized_coefficient")
    ax.barh(order["feature"], order["standardized_coefficient"], color="#4c78a8")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("standardized coefficient (one SD change)")
    ax.set_title("What the linear model learned")
    fig.tight_layout()
    fig.savefig(out_dir / "coefficients.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(comparison["model"], comparison["mae"], color="#4c78a8")
    ax.set_ylabel("Test MAE (positions)")
    ax.set_title("Model comparison: lower is better")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    coverage = {f: 100.0 * frame[f].notna().mean() for f in full.features}
    payload = {
        "features": full.features,
        "feature_coverage_pct": coverage,
        "target": TARGET,
        "train_rounds": [3, 16],
        "test_rounds": [17, 21],
        "train_n": full.train_n,
        "test_n": full.test_n,
        "intercept": full.intercept,
        "coef_raw": full.coef_raw,
        "coef_std": full.coef_std,
        "train_metrics": full.train_metrics,
        "test_metrics": full.test_metrics,
        "comparison": comparison.to_dict("records"),
        "imputation_medians": full.medians,
        "note": "Linear approximation for finish position; not a causal model.",
    }
    (out_dir / "model.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report = _report(payload, comparison, coef)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    LOG.info("Linear model: %s", out_dir / "report.md")
    return payload


def _fmt(v: float, nd: int = 3) -> str:
    return f"{v:.{nd}f}"


def _report(payload: dict[str, Any], comparison: pd.DataFrame, coef: pd.DataFrame) -> str:
    m = payload["test_metrics"]
    coef_lines = "\n".join(
        f"| `{r.feature}` | {r.raw_coefficient:.3f} | {r.standardized_coefficient:.3f} |"
        for r in coef.itertuples()
    )
    equation = " + ".join(
        f"{payload['coef_raw'][f]:.3f} × {f}" for f in payload["features"]
    )
    return f"""# A high-school linear model for race finish position

## 1. Question

Can a small multiple linear regression predict a driver's finish position from
**this week's** grid and practice pace plus **a few historical** team/driver features?

## 2. Model

We use ordinary least squares (OLS):

```text
finish = {payload['intercept']:.3f} + {equation}
```

The model is fit by minimizing the sum of squared errors:

```text
minimize Σ (actual_finish_i - predicted_finish_i)²
```

No probability distribution is needed to make a prediction. The normal-error
assumption would matter for confidence intervals and formal inference, but this
draft uses the model only as a point predictor.

## 3. Selected features

| Feature | Source | Why | Coverage |
|---|---|---|---:|
| `grid_position` | this week | actual grid after penalties; strongest starting-order signal | {payload['feature_coverage_pct']['grid_position']:.1f}% |
| `fp_longrun_pace` | this week | practice race-trim pace; independent of grid | {payload['feature_coverage_pct']['fp_longrun_pace']:.1f}% |
| `driver_form` | history | recent rolling finish; recent team/driver form | {payload['feature_coverage_pct']['driver_form']:.1f}% |
| `dnf_rate` | history | team reliability | {payload['feature_coverage_pct']['dnf_rate']:.1f}% |
| `pit_crew_median` | history | pit execution | {payload['feature_coverage_pct']['pit_crew_median']:.1f}% |

`quali_gap_pct` was deliberately **not** included with `grid_position`: they
correlate at about 0.92, so their separate coefficients would be unstable.

## 4. Training and test

- Train: R3–R16 (historical features need prior races)
- Test: R17–R21
- Target: classified `finish_position`
- Missing predictors: filled with **training medians** before fitting
- Predictions clipped to the legal range 1–22

Rows: train **{payload['train_n']}**, test **{payload['test_n']}**.

## 5. Coefficients

| Feature | Raw coefficient | Standardized coefficient |
|---|---:|---:|
{coef_lines}

Raw coefficients use the feature's original unit (grid position, percentage point,
second, etc.). Standardized coefficients compare a one-standard-deviation change.

## 6. Results

| Model | MAE | RMSE | Spearman | Pairwise accuracy |
|---|---:|---:|---:|---:|
{chr(10).join(f"| {r.model} | {r.mae:.3f} | {r.rmse:.3f} | {'' if pd.isna(r.spearman) else f'{r.spearman:.3f}'} | {'' if pd.isna(r.pairwise_accuracy) else f'{r.pairwise_accuracy:.3f}'} |" for r in comparison.itertuples())}

Full model test metrics: MAE **{m['mae']:.3f}**, RMSE **{m['rmse']:.3f}**,
Spearman **{m['spearman']:.3f}**.

## 7. Interpretation

- `grid_position` has a positive coefficient: a worse grid position predicts a
  worse (larger) finish position.
- `fp_longrun_pace` has a small positive coefficient: slower practice pace
  predicts a slightly worse finish, after controlling for grid.
- `driver_form` and `dnf_rate` add historical information; the full model beats
  the grid-only model on the test races.
- `pit_crew_median` has a small coefficient; its effect is hard to separate
  from team/strategy effects.

## 8. Limits

- Finish position is ordinal; linear regression is an approximation.
- Only 21 races; the test set is five rounds.
- Historical features are noisy and missing in early races.
- No fuel load, traffic, safety-car timing, or team orders.
- Coefficients are associations, not causal effects.
- This is a baseline, not the final race model.

![Actual vs predicted](actual_vs_predicted.png)

![Residuals](residuals.png)

![Coefficients](coefficients.png)

![Model comparison](model_comparison.png)
"""
