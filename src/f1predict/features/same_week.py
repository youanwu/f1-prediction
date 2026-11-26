"""Same-week features: qualifying, actual grid, and practice long-run pace."""

from __future__ import annotations

import logging
from typing import Any

import duckdb
import numpy as np
import pandas as pd

LOG = logging.getLogger("f1predict.features")


def load_qualifying(con: duckdb.DuckDBPyConnection, season: int, rounds: list[int]) -> pd.DataFrame:
    rp = ",".join(str(int(r)) for r in rounds)
    q = con.execute(
        f"""
        SELECT round, driver_id, team_id, position AS quali_rank,
               fastest_lap_s AS quali_pace
        FROM fact_session_results
        WHERE season = ? AND session_type = 'Q' AND round IN ({rp})
          AND fastest_lap_s IS NOT NULL
        """,
        [season],
    ).fetchdf()
    if q.empty:
        return q
    # Normalize across circuits: raw seconds are dominated by lap length.
    q["quali_gap_pct"] = 100.0 * (
        q["quali_pace"] / q.groupby("round")["quali_pace"].transform("median") - 1.0
    )
    # Teammate gap: own pace minus the fastest teammate in the same round.
    q["teammate_quali_gap"] = np.nan
    for _, idx in q.groupby(["round", "team_id"]).groups.items():
        group = q.loc[idx]
        for i, row in group.iterrows():
            others = group[group["driver_id"] != row["driver_id"]]["quali_pace"]
            if not others.empty:
                q.at[i, "teammate_quali_gap"] = float(row["quali_pace"] - others.min())
    return q


def load_practice_pace(con: duckdb.DuckDBPyConnection, season: int, rounds: list[int],
                       *, params: dict[str, Any]) -> pd.DataFrame:
    """Practice feature from the research component; returns empty when unavailable."""
    from ..research.cleaning import clean_practice_v1
    from ..research.features import practice_pace_a

    rows = []
    for r in rounds:
        try:
            clean = clean_practice_v1(
                con, rounds=[int(r)], sessions=["FP1", "FP2", "FP3"],
                params={"min_clean_laps": None},
            )
            if clean.clean_laps.empty:
                continue
            feat = practice_pace_a(clean, params={**params, "bootstrap_samples": 10})
            for _, row in feat.pace.iterrows():
                rows.append({
                    "round": int(r),
                    "driver_id": row["driver_id"],
                    "fp_longrun_pace": float(row["score_pct"]),
                    "fp_clean_laps": int(row["clean_laps"]),
                })
        except Exception as exc:  # missing practice data is expected for most rounds
            LOG.debug("No practice feature for R%s: %s", r, exc)
    return pd.DataFrame(rows)
