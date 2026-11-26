"""Sliding-window helpers with exponential decay.

All historical features use only races strictly before the target round. The
window is measured in race counts, not calendar days, so a long summer break
does not change the sample.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def decay_weights(ages: pd.Series | np.ndarray, *, half_life_races: float, mode: str = "decay") -> np.ndarray:
    ages = np.asarray(ages, dtype=float)
    if mode == "uniform":
        return np.ones_like(ages)
    if mode != "decay":
        raise ValueError(f"Unknown weight mode {mode!r}")
    if half_life_races <= 0:
        raise ValueError("half_life_races must be > 0")
    return np.power(0.5, ages / float(half_life_races))


def _prior_rows(history: pd.DataFrame, row: pd.Series, keys: list[str], window_races: int) -> pd.DataFrame:
    mask = np.ones(len(history), dtype=bool)
    for key in keys:
        mask &= history[key].eq(row[key]).to_numpy()
    mask &= history["round"].lt(row["round"]).to_numpy()
    mask &= history["round"].ge(row["round"] - int(window_races)).to_numpy()
    return history.loc[mask]


def rolling_mean(
    frame: pd.DataFrame,
    history: pd.DataFrame,
    *,
    keys: list[str],
    value_col: str,
    window_races: int,
    half_life_races: float,
    min_periods: int = 1,
    mode: str = "decay",
) -> pd.Series:
    """For every frame row, weighted mean of prior history values."""
    out = np.full(len(frame), np.nan)
    for i, (_, row) in enumerate(frame.iterrows()):
        prior = _prior_rows(history, row, keys, window_races)
        vals = pd.to_numeric(prior[value_col], errors="coerce").to_numpy()
        good = ~np.isnan(vals)
        if good.sum() < min_periods:
            continue
        ages = (row["round"] - prior.loc[good, "round"]).to_numpy()
        w = decay_weights(ages, half_life_races=half_life_races, mode=mode)
        out[i] = float(np.average(vals[good], weights=w))
    return pd.Series(out, index=frame.index)


def rolling_ratio(
    frame: pd.DataFrame,
    history: pd.DataFrame,
    *,
    keys: list[str],
    numerator_col: str,
    denominator_col: str,
    window_races: int,
    half_life_races: float,
    min_periods: int = 1,
    mode: str = "decay",
) -> pd.Series:
    """For every frame row, weighted sum(events)/sum(opportunities)."""
    out = np.full(len(frame), np.nan)
    for i, (_, row) in enumerate(frame.iterrows()):
        prior = _prior_rows(history, row, keys, window_races)
        num = pd.to_numeric(prior[numerator_col], errors="coerce").to_numpy()
        den = pd.to_numeric(prior[denominator_col], errors="coerce").to_numpy()
        good = ~np.isnan(num) & ~np.isnan(den) & (den > 0)
        if good.sum() < min_periods:
            continue
        ages = (row["round"] - prior.loc[good, "round"]).to_numpy()
        w = decay_weights(ages, half_life_races=half_life_races, mode=mode)
        out[i] = float(np.sum(num[good] * w) / np.sum(den[good] * w))
    return pd.Series(out, index=frame.index)
