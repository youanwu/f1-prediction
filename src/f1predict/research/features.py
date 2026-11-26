"""Feature components for the pre-race practice ranking."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from .registry import register
from .types import CleanResult, FeatureResult

LOG = logging.getLogger("f1predict.research")

DEFAULT_SESSION_WEIGHTS = {"FP1": 0.5, "FP2": 1.0, "FP3": 0.5}
DEFAULT_K = 5.0
DEFAULT_BOOTSTRAP = 1000
DEFAULT_SEED = 20260308


def _as_session_weight(session_type: str, weights: dict[str, float]) -> float:
    return float(weights.get(session_type, 0.5))


@register(
    "feature",
    "practice_pace_a",
    description=(
        "Empirical-Bayes weighted median of 107%-clean practice laps: "
        "w=n/(n+k), session weights, bootstrap CI and pairwise P(A faster). "
        "No hard 5-lap inclusion gate."
    ),
)
def practice_pace_a(clean: CleanResult, *, params: dict[str, Any]) -> FeatureResult:
    cfg = {
        "k": DEFAULT_K,
        "session_weights": DEFAULT_SESSION_WEIGHTS,
        "bootstrap_samples": DEFAULT_BOOTSTRAP,
        "seed": DEFAULT_SEED,
        "metric_type": "practice_all",
        **(params or {}),
    }
    laps = clean.clean_laps.copy()
    if laps.empty:
        return FeatureResult(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {"status": "empty"})

    keys = [
        "season", "round", "event_id", "session_id", "session_type",
        "driver_id", "code", "team_id", "team_name", "stint_number", "compound",
    ]
    stints = (
        laps.groupby(keys, dropna=False)
        .agg(
            n_laps=("gap_l", "size"),
            median_gap=("gap_l", "median"),
            best_gap=("gap_l", "min"),
        )
        .reset_index()
    )
    stints["stint_key"] = stints["session_id"].astype(str) + "-" + stints["stint_number"].astype(str)
    stints["session_weight"] = stints["session_type"].map(
        lambda s: _as_session_weight(str(s), cfg["session_weights"])
    )
    k = float(cfg["k"])
    # Shrink each stint median toward the session baseline (gap_l=0).
    stints["shrink_w"] = stints["n_laps"] / (stints["n_laps"] + k)
    stints["score_gap"] = stints["shrink_w"] * stints["median_gap"]
    stints["v"] = stints["shrink_w"] * stints["session_weight"]
    stints["contrib"] = stints["v"] * stints["score_gap"]

    pace = (
        stints.groupby(["season", "round", "event_id", "driver_id", "code", "team_id", "team_name"], dropna=False)
        .agg(
            score_gap=("contrib", "sum"),
            v=("v", "sum"),
            clean_laps=("n_laps", "sum"),
            n_stints=("stint_key", "nunique"),
            sessions=("session_id", "nunique"),
            best_gap=("best_gap", "min"),
        )
        .reset_index()
    )
    pace["score_gap"] = pace["score_gap"] / pace["v"]
    pace = pace.drop(columns=["v"])
    pace["score_pct"] = 100.0 * pace["score_gap"]
    pace["metric_type"] = str(cfg["metric_type"])
    pace["confidence"] = np.select(
        [pace["clean_laps"] >= 5, pace["clean_laps"] >= 3],
        ["high", "medium"],
        default="low",
    )
    pace["is_low_sample"] = pace["clean_laps"] < 5
    pace = pace.sort_values(["round", "score_gap"]).reset_index(drop=True)
    pace["rank"] = pace.groupby("round")["score_gap"].rank(method="min").astype(int)

    # ------------------------------------------------------------------
    # Bootstrap: resample stints and laps within each driver.
    # ------------------------------------------------------------------
    rng = np.random.default_rng(int(cfg["seed"]))
    b = int(cfg["bootstrap_samples"])
    driver_groups: dict[tuple, list[dict]] = {}
    for (round_no, driver_id), group in stints.groupby(["round", "driver_id"]):
        driver_groups[(round_no, driver_id)] = [
            {
                "n": int(row["n_laps"]),
                "median_gap": float(row["median_gap"]),
                "w": float(row["shrink_w"]),
                "session_weight": float(row["session_weight"]),
                "gaps": laps[
                    (laps["round"] == round_no)
                    & (laps["driver_id"] == driver_id)
                    & (laps["session_id"] == row["session_id"])
                    & (laps["stint_number"] == row["stint_number"])
                ]["gap_l"].to_numpy(),
            }
            for _, row in group.iterrows()
        ]

    keys_order = [(int(r), str(d)) for r, d in zip(pace["round"], pace["driver_id"])]
    boot = np.full((len(keys_order), b), np.nan)
    for i, (round_no, driver_id) in enumerate(keys_order):
        entries = driver_groups.get((round_no, driver_id), [])
        if not entries:
            continue
        for j in range(b):
            chosen = [entries[rng.integers(0, len(entries))] for _ in range(len(entries))]
            num = 0.0
            den = 0.0
            for e in chosen:
                gaps = e["gaps"]
                if len(gaps) == 0:
                    continue
                sample = gaps[rng.integers(0, len(gaps), size=len(gaps))]
                med = float(np.median(sample))
                v = e["w"] * e["session_weight"]
                num += v * (e["w"] * med)
                den += v
            if den > 0:
                boot[i, j] = num / den
    ci_low = np.nanpercentile(boot, 10, axis=1)
    ci_high = np.nanpercentile(boot, 90, axis=1)
    pace["ci_low_pct"] = 100.0 * ci_low
    pace["ci_high_pct"] = 100.0 * ci_high
    pace["ci_width_pct"] = pace["ci_high_pct"] - pace["ci_low_pct"]

    # Ranks per bootstrap replicate -> P(top3).
    ranks = np.full_like(boot, np.nan)
    for j in range(b):
        col = boot[:, j]
        order = np.argsort(np.where(np.isnan(col), np.inf, col))
        for rank, idx in enumerate(order, start=1):
            if not np.isnan(col[idx]):
                ranks[idx, j] = rank
    pace["p_top3"] = np.nanmean(ranks <= 3, axis=1)

    # Pairwise P(A faster than B) = P(score_A < score_B).
    n = len(pace)
    matrix = pd.DataFrame(np.nan, index=range(n), columns=range(n))
    long_rows = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a = boot[i]
            bj = boot[j]
            mask = ~np.isnan(a) & ~np.isnan(bj)
            p = float(np.mean(a[mask] < bj[mask])) if mask.any() else np.nan
            matrix.iat[i, j] = p
            long_rows.append({
                "round": int(pace.iloc[i]["round"]),
                "driver_a": pace.iloc[i]["driver_id"],
                "driver_b": pace.iloc[j]["driver_id"],
                "p_a_faster": p,
            })
    matrix.index = [f"{int(r)}:{d}" for r, d in zip(pace["round"], pace["driver_id"])]
    matrix.columns = matrix.index
    pairwise = pd.DataFrame(long_rows)

    metadata = {
        "component": "practice_pace_a",
        "formula": (
            "w_s = n_s/(n_s+k); score_s = w_s*median_gap_s; "
            "driver_score = sum(v_s*score_s)/sum(v_s), "
            "v_s = w_s*session_weight_s; gap_l = lap/session_median - 1"
        ),
        "params": cfg,
        "n_drivers": int(len(pace)),
        "n_laps": int(len(laps)),
        "session_weights": cfg["session_weights"],
        "shrinkage_k": k,
        "bootstrap_samples": b,
        "seed": int(cfg["seed"]),
        "prior": "session baseline gap_l=0",
    }
    LOG.info(
        "Feature practice_pace_a: drivers=%d laps=%d k=%.1f bootstrap=%d",
        len(pace), len(laps), k, b,
    )
    return FeatureResult(pace, pairwise, matrix, metadata)


@register(
    "feature",
    "practice_pace_b",
    available=False,
    description=(
        "Planned hierarchical Bayesian model with session/compound/tyre-age "
        "covariates and driver/stint random effects."
    ),
)
def practice_pace_b(clean: CleanResult, *, params: dict[str, Any]) -> FeatureResult:  # pragma: no cover
    raise NotImplementedError("practice_pace_b is a planned component")
