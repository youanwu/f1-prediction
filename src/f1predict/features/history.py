"""Historical, lagged features computed with parameterized decay windows."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .windows import decay_weights, rolling_mean, rolling_ratio


def add_history_features(
    frame: pd.DataFrame,
    history: pd.DataFrame,
    *,
    params: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    out = frame.copy()
    team_hist = history.drop_duplicates(["round", "team_id"]).copy()
    driver_hist = history.copy()

    def p(name: str) -> dict[str, Any]:
        return params.get(name, {})

    out["pit_crew_median"] = rolling_mean(
        out, team_hist, keys=["team_id"], value_col="pit_crew_median_round",
        **{k: p("pit_crew_median")[k] for k in ("window_races", "half_life_races", "min_periods", "mode")},
    )
    out["pit_outlier_rate"] = rolling_ratio(
        out, team_hist, keys=["team_id"], numerator_col="pit_outliers_round",
        denominator_col="pit_stops_round",
        **{k: p("pit_outlier_rate")[k] for k in ("window_races", "half_life_races", "min_periods", "mode")},
    )
    out["finish_grid_delta"] = rolling_mean(
        out, driver_hist, keys=["driver_id"], value_col="positions_gained",
        **{k: p("finish_grid_delta")[k] for k in ("window_races", "half_life_races", "min_periods", "mode")},
    )
    out["dnf_rate"] = rolling_ratio(
        out, team_hist, keys=["team_id"], numerator_col="team_dnf",
        denominator_col="team_entries",
        **{k: p("dnf_rate")[k] for k in ("window_races", "half_life_races", "min_periods", "mode")},
    )
    out["team_avg_stops"] = rolling_mean(
        out, team_hist, keys=["team_id"], value_col="team_avg_stops_round",
        **{k: p("team_avg_stops")[k] for k in ("window_races", "half_life_races", "min_periods", "mode")},
    )
    out["driver_form"] = rolling_mean(
        out, driver_hist, keys=["driver_id"], value_col="finish_position",
        **{k: p("driver_form")[k] for k in ("window_races", "half_life_races", "min_periods", "mode")},
    )
    out["teammate_race_pace_gap"] = teammate_gap(
        out, driver_hist, **p("teammate_race_pace_gap")
    )
    return out


def teammate_gap(frame: pd.DataFrame, history: pd.DataFrame, *, window_races: int,
                 half_life_races: float, min_periods: int = 1, mode: str = "decay") -> pd.Series:
    """Weighted historical driver-minus-teammate clean race-pace gap."""
    out = np.full(len(frame), np.nan)
    for i, (_, row) in enumerate(frame.iterrows()):
        prior = history[
            history["team_id"].eq(row["team_id"])
            & history["round"].lt(row["round"])
            & history["round"].ge(row["round"] - int(window_races))
        ]
        diffs: list[float] = []
        ages: list[float] = []
        for r in sorted(prior["round"].unique()):
            this = prior[(prior["round"] == r) & (prior["driver_id"] == row["driver_id"])]
            mates = prior[(prior["round"] == r) & (prior["driver_id"] != row["driver_id"])]
            if this.empty or mates.empty:
                continue
            own = this["race_pace_green"].iloc[0]
            mate_vals = mates["race_pace_green"].dropna()
            if pd.isna(own) or mate_vals.empty:
                continue
            diffs.append(float(own - mate_vals.mean()))
            ages.append(float(row["round"] - r))
        if len(diffs) < int(min_periods):
            continue
        w = decay_weights(np.asarray(ages), half_life_races=half_life_races, mode=mode)
        out[i] = float(np.average(diffs, weights=w))
    return pd.Series(out, index=frame.index)
