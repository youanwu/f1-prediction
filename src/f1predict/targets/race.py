"""Build race-level targets from the star schema.

Targets:
- race_pace_green: clean green-flag race pace (no pit/SC/red/first lap)
- race_time_total: official total race time for lead-lap cars
- non_sc_mean_lap_s: all non-SC laps including pit stops (diagnostic)
- race_finish: official finish position for classified cars
- race_delta: grid -> finish position delta (positive = positions gained)

The module deliberately does not pretend that ``green_lap_sum + pit_stationary``
is an official total time. The official total is only available for lead-lap
cars in the current Jolpica feed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from ..research.cleaning import clean_practice_v1
from ..research.types import CleanResult

LOG = logging.getLogger("f1predict.targets")

PIT_MIN_S = 1.0
PIT_MAX_S = 120.0


@dataclass
class TargetBundle:
    clean: CleanResult
    pace: pd.DataFrame
    results: pd.DataFrame
    pits: pd.DataFrame
    pit_detail: pd.DataFrame
    targets: pd.DataFrame
    stats: dict[str, Any]


def _load_results(con: duckdb.DuckDBPyConnection, round_no: int) -> pd.DataFrame:
    df = con.execute(
        """
        SELECT r.season, r.round, r.driver_id, d.code, r.team_id, t.team_name,
               e.event_name,
               r.position, r.grid_position, r.is_pit_lane_start,
               r.status, r.status_code, r.laps_completed, r.points,
               r.race_time_s, r.gap_to_winner_s, r.time_str,
               r.is_classified, r.is_dnf, r.is_dns, r.is_dsq
        FROM fact_session_results r
        LEFT JOIN dim_driver d ON d.driver_id = r.driver_id
        LEFT JOIN dim_team t ON t.season = r.season AND t.team_id = r.team_id
        LEFT JOIN dim_event e ON e.event_id = r.event_id
        WHERE r.round = ? AND r.session_type = 'R'
        ORDER BY r.position
        """,
        [round_no],
    ).fetchdf()
    if df.empty:
        raise RuntimeError(f"No R results for round {round_no}; run ingest first.")
    df["position"] = pd.to_numeric(df["position"], errors="coerce")
    df["grid_position"] = pd.to_numeric(df["grid_position"], errors="coerce")
    for c in ("is_classified", "is_dnf", "is_dns", "is_dsq", "is_pit_lane_start"):
        df[c] = df[c].fillna(False).astype(bool)
    # Keep the official position separately; the continuous finish target is
    # only defined for classified cars. DNF/DNS are handled by their own flags.
    return derive_finish_columns(df)


def derive_finish_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Pure finish/delta derivation, separated for unit testing."""
    df = df.copy()
    df["official_position"] = df["position"]
    df["finish_position"] = df["position"].where(df["is_classified"])
    df["start_position"] = df["grid_position"].where(df["grid_position"] > 0)
    df["positions_gained"] = np.where(
        df["is_classified"] & df["start_position"].notna() & df["finish_position"].notna(),
        df["start_position"] - df["finish_position"],
        np.nan,
    )
    df["delta_finish_minus_grid"] = -df["positions_gained"]
    df["time_available"] = df["race_time_s"].notna()
    return df


def _load_pits(con: duckdb.DuckDBPyConnection, round_no: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    detail = con.execute(
        """
        SELECT p.round, p.driver_id, d.code, p.stop_number, p.lap_number, p.duration_s, p.duration_str
        FROM fact_pit_stops p
        LEFT JOIN dim_driver d ON d.driver_id = p.driver_id
        WHERE p.round = ?
        ORDER BY p.driver_id, p.stop_number
        """,
        [round_no],
    ).fetchdf()
    if detail.empty:
        out = pd.DataFrame(columns=["driver_id", "pit_stops", "valid_pit_stops",
                                    "pit_stationary_s", "pit_stop_median_s",
                                    "pit_stop_max_s", "pit_outlier_stops"])
        return out, detail
    detail["valid"] = detail["duration_s"].between(PIT_MIN_S, PIT_MAX_S, inclusive="both")
    detail["outlier"] = detail["duration_s"].notna() & ~detail["valid"]
    agg = (
        detail.groupby("driver_id", as_index=False)
        .agg(
            pit_stops=("stop_number", "size"),
            valid_pit_stops=("valid", "sum"),
            pit_stationary_s=("duration_s", lambda s: float(s[detail.loc[s.index, "valid"]].sum())),
            pit_stop_median_s=("duration_s", lambda s: float(s[detail.loc[s.index, "valid"]].median()) if detail.loc[s.index, "valid"].any() else np.nan),
            pit_stop_max_s=("duration_s", lambda s: float(s[detail.loc[s.index, "valid"]].max()) if detail.loc[s.index, "valid"].any() else np.nan),
            pit_outlier_stops=("outlier", "sum"),
        )
    )
    return agg, detail


def _load_pace(con: duckdb.DuckDBPyConnection, round_no: int) -> tuple[CleanResult, pd.DataFrame]:
    clean = clean_practice_v1(
        con,
        rounds=[round_no],
        sessions=["R"],
        params={
            "exclude_first_lap": True,
            "exclude_pit_in": True,
            "exclude_pit_out": True,
            "exclude_flags": True,
            "pct_of_stint_best": 1.07,
            "single_lap_max_gap": 0.10,
            "min_clean_laps": None,
        },
    )
    if clean.clean_laps.empty:
        raise RuntimeError("No clean race laps; is the round enriched?")
    laps = clean.clean_laps
    pace = (
        laps.groupby(["driver_id", "code", "team_id", "team_name"], dropna=False)
        .agg(
            clean_laps=("lap_time_s", "size"),
            median_lap_s=("lap_time_s", "median"),
            mean_lap_s=("lap_time_s", "mean"),
            best_lap_s=("lap_time_s", "min"),
            p10_lap_s=("lap_time_s", lambda s: s.quantile(0.10)),
            p90_lap_s=("lap_time_s", lambda s: s.quantile(0.90)),
            std_lap_s=("lap_time_s", "std"),
            median_gap_l=("gap_l", "median"),
            best_gap_l=("gap_l", "min"),
            green_lap_sum_s=("lap_time_s", "sum"),
            compounds=("compound", lambda s: ",".join(sorted({str(x) for x in s.dropna()}))),
        )
        .reset_index()
    )
    pace["pace_gap_pct"] = 100.0 * pace["median_gap_l"]
    pace = pace.sort_values("median_lap_s").reset_index(drop=True)
    pace["pace_rank"] = np.arange(1, len(pace) + 1)
    return clean, pace



def _load_non_sc(con: duckdb.DuckDBPyConnection, round_no: int) -> pd.DataFrame:
    """Average of all race laps except SC/VSC/red-flag laps.

    This deliberately includes pit in/out and pit lane time. It is the
    "all non-SC laps" diagnostic, not pure pace and not official total time.
    """
    laps = con.execute(
        """
        SELECT l.driver_id, d.code, l.lap_number, l.lap_time_s, l.lap_start_utc
        FROM v_laps l
        LEFT JOIN dim_driver d ON d.driver_id = l.driver_id
        WHERE l.round = ? AND l.session_type = 'R'
        """,
        [round_no],
    ).fetchdf()
    if laps.empty:
        return pd.DataFrame(columns=["driver_id", "non_sc_laps", "non_sc_mean_lap_s",
                                     "non_sc_median_lap_s", "non_sc_lap_sum_s"])
    laps["lap_start_utc"] = pd.to_datetime(laps["lap_start_utc"], utc=True, errors="coerce")
    laps["lap_end_utc"] = laps["lap_start_utc"] + pd.to_timedelta(laps["lap_time_s"], unit="s")
    flags = con.execute(
        """
        SELECT message_time_utc, flag, category
        FROM fact_race_control
        WHERE session_id = (
            SELECT session_id FROM dim_session
            WHERE round = ? AND session_type = 'R'
        )
        """,
        [round_no],
    ).fetchdf()
    if not flags.empty:
        flags["message_time_utc"] = pd.to_datetime(flags["message_time_utc"], utc=True, errors="coerce")
        flag = flags["flag"].fillna("").str.upper()
        cat = flags["category"].fillna("").str.upper()
        flags = flags[(flag == "RED") | cat.str.contains("SAFETY", na=False)].dropna(subset=["message_time_utc"])
    marked = pd.Series(False, index=laps.index)
    if not flags.empty:
        times = flags["message_time_utc"].to_numpy()
        for i, (start, end) in enumerate(zip(laps["lap_start_utc"], laps["lap_end_utc"])):
            if pd.isna(start) or pd.isna(end):
                continue
            if np.any((times >= start) & (times <= end)):
                marked.iat[i] = True
    keep = laps[~marked & laps["lap_time_s"].notna()].copy()
    if keep.empty:
        return pd.DataFrame(columns=["driver_id", "non_sc_laps", "non_sc_mean_lap_s",
                                     "non_sc_median_lap_s", "non_sc_lap_sum_s"])
    return (
        keep.groupby("driver_id", as_index=False)
        .agg(
            non_sc_laps=("lap_time_s", "size"),
            non_sc_mean_lap_s=("lap_time_s", "mean"),
            non_sc_median_lap_s=("lap_time_s", "median"),
            non_sc_lap_sum_s=("lap_time_s", "sum"),
        )
    )


def build_bundle(con: duckdb.DuckDBPyConnection, *, season: int, round_no: int) -> TargetBundle:
    clean, pace = _load_pace(con, round_no)
    results = _load_results(con, round_no)
    pits, pit_detail = _load_pits(con, round_no)
    non_sc = _load_non_sc(con, round_no)

    targets = results.merge(
        pace.drop(columns=["team_id", "team_name"], errors="ignore"),
        on=["driver_id", "code"], how="left",
    ).merge(pits, on="driver_id", how="left").merge(non_sc, on="driver_id", how="left")
    for c in ("pit_stops", "valid_pit_stops", "pit_outlier_stops"):
        if c in targets:
            targets[c] = targets[c].fillna(0).astype(int)
    targets["green_plus_pit_s"] = targets["green_lap_sum_s"] + targets["pit_stationary_s"]
    targets["race_time_rank"] = targets["race_time_s"].rank(method="min")
    targets["finish_rank"] = targets["finish_position"].rank(method="min")
    targets["pace_available"] = targets["median_lap_s"].notna()
    targets["clean_lap_share"] = np.where(
        targets["laps_completed"].gt(0),
        targets["clean_laps"] / targets["laps_completed"],
        np.nan,
    )

    stats = compute_stats(targets, clean, pits, pit_detail)
    return TargetBundle(clean, pace, results, pits, pit_detail, targets, stats)


def _spearman(df: pd.DataFrame, a: str, b: str) -> dict[str, Any]:
    from scipy.stats import spearmanr

    sub = df[[a, b]].dropna()
    if len(sub) < 3:
        return {"target_a": a, "target_b": b, "n": int(len(sub)), "rho": None, "p": None}
    res = spearmanr(sub[a], sub[b])
    return {
        "target_a": a,
        "target_b": b,
        "n": int(len(sub)),
        "rho": float(res.statistic),
        "p": float(res.pvalue),
    }


def compute_stats(
    targets: pd.DataFrame,
    clean: CleanResult,
    pits: pd.DataFrame,
    pit_detail: pd.DataFrame,
) -> dict[str, Any]:
    corr_pairs = [
        ("grid_position", "finish_position"),
        ("pace_gap_pct", "finish_position"),
        ("pace_gap_pct", "race_time_s"),
        ("non_sc_mean_lap_s", "finish_position"),
        ("non_sc_mean_lap_s", "race_time_s"),
        ("non_sc_mean_lap_s", "pace_gap_pct"),
        ("valid_pit_stops", "pace_gap_pct"),
        ("valid_pit_stops", "finish_position"),
        ("positions_gained", "pace_gap_pct"),
        ("grid_position", "positions_gained"),
    ]
    corr_pairs = [(a, b) for a, b in corr_pairs if a in targets.columns and b in targets.columns]
    corr = pd.DataFrame([_spearman(targets, a, b) for a, b in corr_pairs])

    pace = targets.dropna(subset=["pace_gap_pct"]).sort_values("pace_gap_pct")
    gains = targets[targets["positions_gained"].gt(0)].sort_values("positions_gained", ascending=False)
    losses = targets[targets["positions_gained"].lt(0)].sort_values("positions_gained")
    return {
        "drivers": int(len(targets)),
        "classified": int(targets["is_classified"].sum()),
        "dnf": int(targets["is_dnf"].sum()),
        "dns": int(targets["is_dns"].sum()),
        "with_pace": int(targets["pace_available"].sum()),
        "with_official_total_time": int(targets["time_available"].sum()),
        "non_sc_laps": int(targets["non_sc_laps"].fillna(0).sum()) if "non_sc_laps" in targets else 0,
        "clean_laps": int(len(clean.clean_laps)),
        "raw_laps": int(clean.metadata.get("raw_laps", 0)),
        "pit_stops": int(len(pit_detail)),
        "valid_pit_stops": int(pit_detail["valid"].sum()) if not pit_detail.empty else 0,
        "pit_outliers": int(pit_detail["outlier"].sum()) if not pit_detail.empty else 0,
        "fastest_pace": pace.head(5)[["code", "pace_gap_pct", "median_lap_s", "clean_laps"]].to_dict("records"),
        "biggest_gains": gains.head(5)[["code", "start_position", "finish_position", "positions_gained"]].to_dict("records"),
        "biggest_losses": losses.head(5)[["code", "start_position", "finish_position", "positions_gained"]].to_dict("records"),
        "correlations": corr.to_dict("records"),
    }
