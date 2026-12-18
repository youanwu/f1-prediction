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
from ..features.practice_study import LONG_RUN_MINIMUM, write_practice_study
from .pace_finish import BASIC_PACE_FEATURES, PACE_FEATURES
from .pace_plots import plot_coefficients, plot_measured_inputs, plot_normalization

LOG = logging.getLogger("f1predict.models")

PACE_TARGET = "race_pace_gap_pct"
FINISH_TARGET = "finish_position"
FINISH_DIRECT = ["grid_position", "driver_form", "dnf_rate"]
FINISH_WITH_PACE = ["pred_pace", "grid_position", "dnf_rate"]
FINISH_ACTUAL = ["race_pace_gap_pct", "grid_position", "dnf_rate"]
FINISH_MODELS = {
    "no_pace": ["grid_position", "dnf_rate"],
    "direct": FINISH_DIRECT,
    "finish_from_basic_pace": ["basic_pace", "grid_position", "dnf_rate"],
    "predicted_pace": FINISH_WITH_PACE,
}
DNF_THRESHOLD = 0.5
FINISH_LIMITS = (1, 22)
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


def _plot_pace_distribution(race: pd.DataFrame, path: Path, population: str = "classified drivers") -> None:
    """Plot forecast and measured gaps for the same drivers in one race."""
    values = race[["basic_pace", PACE_TARGET]]
    lower = np.floor(values.min().min())
    upper = max(lower + 1, np.ceil(values.max().max()))
    edges = np.arange(lower, upper + 1)
    fig, ax = plt.subplots(figsize=(8.4, 3.5), layout="constrained")
    _, _, bars = ax.hist([values["basic_pace"], values[PACE_TARGET]], bins=edges, rwidth=0.82,
                         color=["#28648c", "#cb702e"], label=["Four-input prediction", "Measured in the race"])
    for group in bars:
        ax.bar_label(group, fmt=lambda count: str(int(count)) if count else "", padding=3, color="#182f43")
    ax.axvline(0, color="#6a7e8c", linestyle="--", linewidth=1)
    ax.set_title(f"Round {int(race['round'].iloc[0])} race pace · {len(race)} {population}",
                 loc="left", color="#182f43", weight="bold", pad=10)
    ax.set(xlabel="Gap from the race reference lap (%)", ylabel="Number of drivers", xticks=edges)
    ax.margins(x=0.02, y=0.14)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8ec", lw=0.7)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _full_grid_scores(forecasts: pd.DataFrame) -> dict[str, Any]:
    """Score podium picks and a simple retirement rule before filtering out unclassified cars."""
    podium_hits = {}
    for column in ["grid_only", *FINISH_MODELS]:
        ordered = forecasts.sort_values([column, "grid_position"])
        picks = ordered.groupby("round").head(3)
        podium_hits[column] = int(picks[FINISH_TARGET].le(3).sum())
    flagged = forecasts["dnf_rate"].ge(DNF_THRESHOLD)
    return {
        "entries": len(forecasts), "podium_places": 3 * forecasts["round"].nunique(),
        "podium_hits": podium_hits, "dnf_rate_threshold": DNF_THRESHOLD,
        "flagged": int(flagged.sum()), "dnfs_caught": int(forecasts.loc[flagged, "dnf"].sum()),
        "dnfs": int(forecasts["dnf"].sum()),
    }


def _coefficient_row(number, stage, sample, features, beta):
    """Record the exact rounds, driver count and parameters of one pace regression."""
    return {
        "round": int(number), "fit": stage, "first_round": int(sample["round"].min()),
        "last_round": int(sample["round"].max()), "entries": len(sample),
        "intercept": float(beta[0]), **dict(zip(features, beta[1:], strict=True)),
    }


def _fit_pace_models(frame: pd.DataFrame, pace_models: dict[str, list[str]], *,
                     through: int = TEST_ROUNDS[-1], basic_history: list[dict] | None = None) -> dict[str, Any]:
    """Forecast from all earlier measured races and optionally save the four-input fits as used."""
    rounds = sorted(frame.loc[frame["round"] <= through, "round"].unique())
    measured = frame.dropna(subset=[PACE_TARGET])
    first_fits = {}
    for column, features in pace_models.items():
        frame[column] = np.nan
        for number in rounds:
            train = measured[measured["round"] < number]
            if len(train) < 2:
                continue
            try:
                beta, med = _fit(train, features, PACE_TARGET)
            except ValueError:
                continue  # Early rounds may have no past results for a whole input.
            race = frame["round"] == number
            frame.loc[race, column] = _predict(frame.loc[race], features, beta, med)
            if basic_history is not None and column == "basic_pace" and number >= TEST_ROUNDS[0]:
                basic_history.append(_coefficient_row(number, "forecast", train, features, beta))
            if number == TEST_ROUNDS[0]:
                first_fits[column] = {"intercept": float(beta[0]), "weights": dict(zip(features, beta[1:]))}
    return first_fits


def _retrospective_fits(scored: pd.DataFrame, features: list[str]):
    """Fit scored driver records cumulatively through each completed race, for description only."""
    for number in sorted(scored["round"].unique()):
        sample = scored.loc[scored["round"] <= number]
        beta, medians = _fit(sample, features, PACE_TARGET)
        yield _coefficient_row(number, "retrospective", sample, features, beta), beta, medians


def _without_large_qualifying_gaps(sample: pd.DataFrame) -> dict[str, Any]:
    """Check the influence of qualifying gaps above 10% without changing the scored forecasts."""
    subset = sample.loc[~sample["quali_gap_pct"].gt(10)]
    beta, _ = _fit(subset, BASIC_PACE_FEATURES, PACE_TARGET)
    return {
        "entries": len(subset), "intercept": float(beta[0]),
        "weights": dict(zip(BASIC_PACE_FEATURES, beta[1:], strict=True)),
    }


def _write_pace_study(frame: pd.DataFrame, output: Path) -> dict[str, Any]:
    """Score the pre-race forecasts separately from the cumulative post-race fits."""
    observations = frame[["round", "code", *BASIC_PACE_FEATURES, PACE_TARGET]]
    plot_measured_inputs(observations, output / "actual_race_pace_by_input.png")
    models = {
        "basic_pace": BASIC_PACE_FEATURES,
        "pred_pace": PACE_FEATURES,
        "seconds_pace": [*BASIC_PACE_FEATURES, "practice_seconds_gain"],
        "rank_pace": [*BASIC_PACE_FEATURES, "practice_rank_gain"],
    }
    for name in BASIC_PACE_FEATURES:
        models[f"without_{name}"] = [feature for feature in BASIC_PACE_FEATURES if feature != name]
    history = []
    first_fits = _fit_pace_models(frame, models, through=int(frame["round"].max()), basic_history=history)
    data = frame.loc[frame["round"].ge(TEST_ROUNDS[0]) & frame[PACE_TARGET].notna()].copy()
    metrics = {name: _metrics(data[PACE_TARGET].to_numpy(), data[name].to_numpy()) for name in models}
    retrospective = list(_retrospective_fits(data, BASIC_PACE_FEATURES))
    history.extend(row for row, _, _ in retrospective)
    coefficients = pd.DataFrame(history).sort_values(["round", "fit"])
    coefficients.to_csv(output / "pace_coefficients.csv", index=False)
    _, beta, medians = retrospective[-1]
    data["fitted_gap"] = _predict(data, BASIC_PACE_FEATURES, beta, medians)
    last_round = int(data["round"].max())
    earlier = frame.loc[frame["round"].lt(last_round) & frame[PACE_TARGET].notna()]
    inputs = list(dict.fromkeys(feature for features in models.values() for feature in features))
    data[["round", "code", "team_name", *inputs, PACE_TARGET, *models, "fitted_gap"]].to_csv(
        output / "pace_study.csv", index=False
    )
    summary = {
        "rounds": sorted(data["round"].unique().tolist()), "entries": len(data),
        "method": "OLS with intercept, rcond=None. Fill missing inputs with medians from the fit sample.",
        "random_seed": None, "practice_minimum_clean_laps_for_seconds_and_ranks": LONG_RUN_MINIMUM,
        "pre_race_inputs": models, "post_race_target": PACE_TARGET,
        "first_round_forecast_fits": first_fits,
        "forecast_metrics_earlier_rounds_only": metrics,
        "last_round_forecast_check": {
            "round": last_round, "training_entries": len(earlier),
            "excluding_qualifying_gaps_above_10_pct": _without_large_qualifying_gaps(earlier),
        },
        "retrospective_fit": {
            "intercept": float(beta[0]), "weights": dict(zip(BASIC_PACE_FEATURES, beta[1:])),
            "medians": medians,
            "excluding_qualifying_gaps_above_10_pct": _without_large_qualifying_gaps(data),
        },
    }
    (output / "pace_study.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_normalization(frame, output / "normalized_gaps.png")
    plot_coefficients(coefficients, output / "pace_coefficients.png")
    first = data[data["round"].eq(TEST_ROUNDS[0])]
    _plot_pace_distribution(first, output / "monaco_pace.png", "drivers with measured pace")
    return metrics


def run_walk_forward(config: Config, *, out_dir: Path | None = None, check_practice: bool = False) -> dict[str, Any]:
    frame = pd.read_csv(config.paths.root / "data" / "features" / "race_model_frame.csv")
    if "season" in frame:
        frame = frame.loc[frame["season"].eq(config.season)].copy()
    out_dir = out_dir or (config.paths.reports / "walk_forward")
    out_dir.mkdir(parents=True, exist_ok=True)

    pace_models = {"basic_pace": BASIC_PACE_FEATURES, "pred_pace": PACE_FEATURES}
    first_fits = _fit_pace_models(frame, pace_models)
    measured = frame.dropna(subset=[PACE_TARGET])

    # Compare both versions on the same entries, including when fitting the finish model.
    paired = frame.dropna(subset=[FINISH_TARGET, PACE_TARGET, *pace_models])
    finish_parts, pace_parts, grids = [], [], []
    pace_columns = ["round", "code", PACE_TARGET, "pred_pace", "basic_pace"]
    for r in TEST_ROUNDS:
        train = paired[paired["round"] < r]
        grid = frame.loc[frame["round"].eq(r)].copy()
        if grid.empty:
            continue
        scored = paired.loc[paired["round"].eq(r)]
        if not scored.empty:
            pace_parts.append(scored[[*pace_columns, "team_name", "practice_race_gap"]])
        if len(train) < 2:
            continue
        for column, features in FINISH_MODELS.items():
            beta, med = _fit(train, features, FINISH_TARGET)
            grid[column] = np.clip(_predict(grid, features, beta, med), *FINISH_LIMITS)
        grid["grid_only"] = grid["grid_position"].astype(float)
        grids.append(grid)
        if scored.empty:
            continue
        race = grid.loc[scored.index].copy()
        # The measured-pace comparison uses a value that only becomes known after the race.
        past = measured[(measured["round"] < r) & measured[FINISH_TARGET].notna()]
        beta, med = _fit(past, FINISH_ACTUAL, FINISH_TARGET)
        race["actual_pace"] = np.clip(_predict(race, FINISH_ACTUAL, beta, med), *FINISH_LIMITS)
        race["actual_finish"] = race[FINISH_TARGET]
        finish_parts.append(race[["round", "code", "actual_finish", "grid_only", *FINISH_MODELS, "actual_pace"]])

    preds = pd.concat(finish_parts, ignore_index=True) if finish_parts else pd.DataFrame()
    preds.to_csv(out_dir / "predictions.csv", index=False)
    pace_pred = pd.concat(pace_parts, ignore_index=True) if pace_parts else pd.DataFrame()
    pace_pred.reindex(columns=pace_columns).to_csv(out_dir / "pace_predictions.csv", index=False)

    metrics = []
    if pace_parts:
        _plot_pace_distribution(pace_parts[0], out_dir / "race_pace_distribution.png")
        for col, name in [("basic_pace", "Pace (four inputs)"), ("pred_pace", "Pace (walk-forward)")]:
            metrics.append({"model": name, **_metrics(pace_pred[PACE_TARGET].to_numpy(), pace_pred[col].to_numpy())})
    for col, name in [("grid_only", "Grid only"), ("no_pace", "Grid + retirement rate"), ("direct", "Direct finish"),
                      ("finish_from_basic_pace", "Finish from four-input pace"),
                      ("predicted_pace", "Two-stage predicted pace"),
                      ("actual_pace", "Conditional on actual pace")]:
        if not preds.empty:
            metrics.append({"model": name, **_metrics(preds["actual_finish"].to_numpy(float), preds[col].to_numpy(float))})
    table = pd.DataFrame(metrics)
    table.to_csv(out_dir / "metrics.csv", index=False)

    recheck = {}
    pace_study = {}
    if check_practice and pace_parts:
        revised = write_practice_study(config, frame, out_dir)
        pace_study = _write_pace_study(revised, out_dir)
        same_entries = revised.loc[paired.index[paired["round"].isin(TEST_ROUNDS)]]
        for column in pace_models:
            recheck[column] = _metrics(same_entries[PACE_TARGET].to_numpy(), same_entries[column].to_numpy())

    payload = {
        "test_rounds": list(TEST_ROUNDS),
        "pace_inputs": pace_models,
        "pre_race_finish_inputs": FINISH_MODELS,
        "finish_limits": list(FINISH_LIMITS),
        "full_grid": _full_grid_scores(pd.concat(grids)) if grids else {},
        "without_late_practice_runs": recheck,
        "first_test_round_fits": first_fits,
        "method": "Ordinary least squares with an intercept (rcond=None). Missing inputs use training medians.",
        "random_seed": None,  # The fits and round splits are deterministic.
        "n_finish": len(preds),
        "n_pace": len(pace_pred),
        "metrics": table.to_dict("records"),
        "note": "Train on rounds strictly before each test round; no future races.",
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / "report.md").write_text(_report(payload, table, pace_pred, preds), encoding="utf-8")
    LOG.info("Walk-forward: %s", out_dir / "report.md")
    return {**payload, "pace_study": pace_study}


def _calibration_checks(pace: pd.DataFrame) -> list[str]:
    """Compare both forecasts on groups defined by the four-input prediction alone."""
    history = pace["practice_race_gap"]
    basic_error = pace["basic_pace"] - pace[PACE_TARGET]
    extra_error = pace["pred_pace"] - pace[PACE_TARGET]
    prediction_correlation = history.corr(pace["basic_pace"], method="spearman")
    error_correlation = history.corr(basic_error, method="spearman")
    lines = [
        "", "## Where did the predictions change?", "",
        "I grouped drivers by my first prediction and kept them in the same group for the second one.",
        "Each number is the group's average gap from the race reference.", "",
        "| Four-input prediction | Entries | Four inputs | Five inputs | Measured |",
        "|---|---:|---:|---:|---:|",
    ]
    bands = pd.cut(pace["basic_pace"], [-np.inf, -1, 0, 1, np.inf],
                   labels=["≤ −1%", "Above −1% to 0%", "Above 0% to +1%", "Above +1%"])
    for label, group in pace.groupby(bands, observed=True):
        values = group[["basic_pace", "pred_pace", PACE_TARGET]].mean()
        lines.append(f"| {label} | {len(group)} | " + " | ".join(f"{value:+.2f}%" for value in values) + " |")
    lines += [
        "", f"The team's earlier practice-to-race gap had a Spearman correlation of {prediction_correlation:+.2f}",
        f"with the first model's predictions and {error_correlation:+.2f} with its signed errors (prediction minus measurement).",
        "", "### Did it help the same teams?", "",
        "Each miss is an average absolute pace error in percentage points. Bias keeps the sign, so a positive number means I guessed too slow.", "",
        "| Team | Entries | Miss, four | Miss, five | Bias, four | Bias, five |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    errors = pd.DataFrame({"four": basic_error, "five": extra_error})
    for team, group in errors.groupby(pace["team_name"]):
        misses = group.abs().mean()
        bias = group.mean()
        lines.append(f"| {team} | {len(group)} | {misses.four:.3f} | {misses.five:.3f} | {bias.four:+.3f} | {bias.five:+.3f} |")
    return lines


def _report(payload: dict[str, Any], table: pd.DataFrame, pace: pd.DataFrame, finish: pd.DataFrame) -> str:
    lines = [
        "# Walk-forward check for the finish models",
        "",
        "I trained on earlier rounds only. For example, when the finish model learned from my Monaco pace guesses,",
        "those guesses had been made using rounds 1–5. [Weights and settings](results.json)",
        "",
        f"Rounds {payload['test_rounds'][0]}–{payload['test_rounds'][-1]} gave "
        f"{payload['n_finish']} scored finishes and {payload['n_pace']} scored pace gaps. Both checks require",
        "a measured pace and a classified finish. The last row uses actual race pace, which I only knew afterward.",
        "",
        "The four-input pace model uses practice, qualifying, the driver's gap to their teammate, and recent finishes.",
        "The five-input model adds the team's practice-to-race gap from earlier rounds.",
        "Both finish models use predicted pace, starting position and the team's past retirement rate.",
        "The direct model uses recent finishes in place of predicted pace.",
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
        lines += _calibration_checks(pace)
    if payload["without_late_practice_runs"]:
        lines[2:2] = [
            "The README's [pace study](pace_study.json) scores every measurable pace from round 6 onward,",
            "including retirements. The separate comparison below keeps the original finish sample and practice inputs.",
            "",
        ]
        lines += [
            "", "## What if I leave out late practice runs?", "",
            "I dropped a run only if every timed lap outside the pits started at or after the chequered flag.",
            "I kept runs when the end time was missing. I recalculated practice pace and each team's history,",
            "then refitted both pace models in the same order on the same rounds. The main results use the original runs.",
            "[All-session rankings and long runs](team_weekends.csv) · [Long-run team chart](team_pace.png)", "",
            "| Pace model | Entries | Average miss (points) | Bias (points) | Slope |",
            "|---|---:|---:|---:|---:|",
        ]
        for column, stats in payload["without_late_practice_runs"].items():
            inputs = len(payload["pace_inputs"][column])
            lines.append(f"| {inputs} inputs | {stats['n']} | {stats['mae']:.4f} | "
                         f"{stats['mean_error_pred_minus_actual']:+.3f} | {stats['compression_slope']:.3f} |")
    if payload["n_finish"]:
        lines += [
            "", "## How much did I miss by at each race?", "",
            "The first two errors are in percentage points. The last four are in finishing places.",
            "[Pace predictions](pace_predictions.csv) · [Finish predictions](predictions.csv)", "",
            "| Round | Drivers | Pace, four | Pace, five | Grid | Grid + retirement rate | Finish, four | Finish, five |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        results = pace.merge(finish, on=["round", "code"], validate="one_to_one")
        for number, race in results.groupby("round"):
            pace_errors = race[["basic_pace", "pred_pace"]].sub(race[PACE_TARGET], axis=0).abs().mean()
            columns = ["grid_only", "no_pace", "finish_from_basic_pace", "predicted_pace"]
            finish_errors = race[columns].sub(race["actual_finish"], axis=0).abs().mean()
            values = " | ".join(f"{value:.3f}" for value in [*pace_errors, *finish_errors])
            lines.append(f"| {number} | {len(race)} | {values} |")
    if payload["full_grid"]:
        grid = payload["full_grid"]
        hits = grid["podium_hits"]
        recall = f"{grid['dnfs_caught'] / grid['dnfs']:.0%}" if grid["dnfs"] else "undefined"
        lines += [
            "", "## What about the whole grid?", "",
            f"I picked three drivers per race from all {grid['entries']} entries, including anyone who later retired.",
            "A pick counted if the driver finished on the podium in any order. I broke ties by starting position.",
            f"Of {grid['podium_places']} podium spots, the grid picked {hits['grid_only']}, the four-input model",
            f"picked {hits['finish_from_basic_pace']} and the five-input model picked {hits['predicted_pace']}.", "",
            "Neither pace model predicts retirements. As a separate check, I flagged cars whose team's weighted",
            f"retirement rate over the previous ten rounds was at least {grid['dnf_rate_threshold']:.0%}.",
            f"That flagged {grid['flagged']} entries and caught {grid['dnfs_caught']} of {grid['dnfs']} retirements ({recall} recall).",
        ]
    lines.append("")
    return "\n".join(lines)
