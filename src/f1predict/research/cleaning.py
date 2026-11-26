"""Practice/race lap cleaning used by the research pipeline.

The component is intentionally parameterized: the paper's cleaning section is
generated from the parameters and the resulting funnel, not hard-coded prose.
"""

from __future__ import annotations

import logging
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from .registry import register
from .types import CleanResult

LOG = logging.getLogger("f1predict.research")

FLAG_EXCLUDES = {"YELLOW", "DOUBLE YELLOW", "RED", "BLACK"}

DEFAULTS = {
    "exclude_first_lap": True,
    "exclude_pit_in": True,
    "exclude_pit_out": True,
    "exclude_flags": True,
    "pct_of_stint_best": 1.07,
    # A one-lap stint has no within-stint reference for 107%; if it is also
    # far off the session median it is almost certainly an in/out/session-end
    # lap. This is not a 5-lap gate.
    "single_lap_max_gap": 0.10,
    "min_clean_laps": None,  # None = deliberately no hard per-stint gate
}


def _load_laps(
    con: duckdb.DuckDBPyConnection, rounds: list[int], sessions: list[str]
) -> pd.DataFrame:
    if not rounds or not sessions:
        return pd.DataFrame()
    rp = ",".join(str(int(r)) for r in rounds)
    sp = ",".join("?" * len(sessions))
    df = con.execute(
        f"""
        SELECT
            l.season, l.round, l.event_id, l.session_id, l.session_type,
            l.driver_id, d.code, l.team_id, t.team_name,
            l.lap_number, l.lap_time_s, l.lap_start_utc,
            l.compound, l.stint_number, l.tyre_life_laps,
            l.is_pit_in_lap, l.is_pit_out_lap
        FROM v_laps l
        LEFT JOIN dim_driver d ON d.driver_id = l.driver_id
        LEFT JOIN dim_team t ON t.season = l.season AND t.team_id = l.team_id
        WHERE l.round IN ({rp}) AND l.session_type IN ({sp})
        ORDER BY l.round, l.session_id, l.driver_id, l.lap_number
        """,
        list(sessions),
    ).fetchdf()
    if df.empty:
        return df
    df["lap_start_utc"] = pd.to_datetime(df["lap_start_utc"], utc=True, errors="coerce")
    df["lap_end_utc"] = df["lap_start_utc"] + pd.to_timedelta(df["lap_time_s"], unit="s")
    return df


def _load_flags(
    con: duckdb.DuckDBPyConnection, rounds: list[int], sessions: list[str]
) -> pd.DataFrame:
    if not rounds or not sessions:
        return pd.DataFrame()
    rp = ",".join(str(int(r)) for r in rounds)
    sp = ",".join("?" * len(sessions))
    df = con.execute(
        f"""
        SELECT r.session_id, r.message_time_utc, r.flag, r.category, r.scope, r.message
        FROM fact_race_control r
        JOIN dim_session s ON s.session_id = r.session_id
        WHERE s.round IN ({rp}) AND s.session_type IN ({sp})
        """,
        list(sessions),
    ).fetchdf()
    if df.empty:
        return df
    df["message_time_utc"] = pd.to_datetime(df["message_time_utc"], utc=True, errors="coerce")
    flag = df["flag"].fillna("").str.upper()
    category = df["category"].fillna("").str.upper()
    df = df[flag.isin(FLAG_EXCLUDES) | category.str.contains("SAFETY", na=False)].copy()
    return df.dropna(subset=["message_time_utc"])


def _mark_flags(laps: pd.DataFrame, flags: pd.DataFrame) -> pd.Series:
    marked = pd.Series(False, index=laps.index)
    if flags.empty or laps.empty:
        return marked
    for session_id, group in flags.groupby("session_id"):
        idx = laps.index[laps["session_id"] == session_id]
        if len(idx) == 0:
            continue
        starts = laps.loc[idx, "lap_start_utc"].to_numpy()
        ends = laps.loc[idx, "lap_end_utc"].to_numpy()
        times = group["message_time_utc"].to_numpy()
        for i, (start, end) in zip(idx, zip(starts, ends)):
            if pd.isna(start) or pd.isna(end):
                continue
            if np.any((times >= start) & (times <= end)):
                marked.at[i] = True
    return marked


@register(
    "cleaner",
    "practice_v1",
    description=(
        "Lap-level cleaning: first lap, pit in/out, yellow/SC/red flag overlap, "
        "107% of stint best. The 5-lap gate is intentionally optional (default off)."
    ),
)
def clean_practice_v1(
    con: duckdb.DuckDBPyConnection,
    *,
    rounds: list[int],
    sessions: list[str],
    params: dict[str, Any],
) -> CleanResult:
    cfg = {**DEFAULTS, **(params or {})}
    laps = _load_laps(con, rounds, sessions)
    if laps.empty:
        return CleanResult(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {"rows": 0})

    flags = _load_flags(con, rounds, sessions) if cfg["exclude_flags"] else pd.DataFrame()
    laps["is_pit_in_lap"] = laps["is_pit_in_lap"].fillna(False).astype(bool)
    laps["is_pit_out_lap"] = laps["is_pit_out_lap"].fillna(False).astype(bool)
    laps = laps.sort_values(["round", "session_id", "driver_id", "lap_number"]).reset_index(drop=True)

    next_is_out = laps.groupby(["round", "session_id", "driver_id"], sort=False)[
        "is_pit_out_lap"
    ].shift(-1)
    laps["is_pit_in_derived"] = laps["is_pit_in_lap"] | (
        next_is_out.astype("boolean").fillna(False).astype(bool)
    )
    laps["flag_excluded"] = _mark_flags(laps, flags) if cfg["exclude_flags"] else False

    laps["basic_excluded"] = (
        (laps["lap_number"].le(1) if cfg["exclude_first_lap"] else False)
        | (laps["is_pit_out_lap"] if cfg["exclude_pit_out"] else False)
        | (laps["is_pit_in_derived"] if cfg["exclude_pit_in"] else False)
        | (laps["flag_excluded"] if cfg["exclude_flags"] else False)
        | laps["lap_time_s"].isna()
        | laps["lap_start_utc"].isna()
    )
    laps["excluded_107"] = False
    candidates = laps[~laps["basic_excluded"]].copy()

    # Session baseline: median of representative laps only. Using all laps
    # would be inflated by out-laps/installation laps and make every gap
    # absurdly negative.
    if not candidates.empty:
        med = candidates.groupby(["round", "session_id"])["lap_time_s"].median()
    else:
        med = pd.Series(dtype="float64")
    med_map = med.to_dict()
    laps["session_median_s"] = [
        med_map.get((r, sid)) for r, sid in zip(laps["round"], laps["session_id"])
    ]
    laps["gap_l"] = laps["lap_time_s"] / laps["session_median_s"] - 1.0
    candidates = laps[~laps["basic_excluded"]].copy()

    if cfg.get("pct_of_stint_best") is not None and not candidates.empty:
        keys = ["round", "session_id", "driver_id", "stint_number"]
        candidates["stint_best_s"] = candidates.groupby(keys, sort=False)["lap_time_s"].transform("min")
        candidates["excluded_107"] = candidates["lap_time_s"] > (
            float(cfg["pct_of_stint_best"]) * candidates["stint_best_s"]
        )
        candidates = candidates[~candidates["excluded_107"]].copy()
    else:
        candidates["stint_best_s"] = np.nan
        candidates["excluded_107"] = False

    if cfg.get("single_lap_max_gap") is not None and not candidates.empty:
        keys = ["round", "session_id", "driver_id", "stint_number"]
        candidates["stint_n"] = candidates.groupby(keys, sort=False)["lap_number"].transform("size")
        candidates["single_lap_outlier"] = (
            (candidates["stint_n"] == 1)
            & (candidates["gap_l"] > float(cfg["single_lap_max_gap"]))
        )
        candidates = candidates[~candidates["single_lap_outlier"]].copy()

    if cfg.get("min_clean_laps") is not None and not candidates.empty:
        keys = ["round", "session_id", "driver_id", "stint_number"]
        candidates["stint_clean_laps"] = candidates.groupby(keys, sort=False)["lap_number"].transform("size")
        candidates = candidates[candidates["stint_clean_laps"] >= int(cfg["min_clean_laps"])].copy()
    elif not candidates.empty:
        keys = ["round", "session_id", "driver_id", "stint_number"]
        candidates["stint_clean_laps"] = candidates.groupby(keys, sort=False)["lap_number"].transform("size")

    stint_summary = pd.DataFrame()
    if not candidates.empty:
        stint_summary = (
            candidates.groupby(
                ["season", "round", "event_id", "session_id", "session_type",
                 "driver_id", "code", "team_id", "team_name", "stint_number", "compound"],
                dropna=False,
            )
            .agg(
                clean_laps=("lap_time_s", "size"),
                median_gap=("gap_l", "median"),
                best_gap=("gap_l", "min"),
                p10_gap=("gap_l", lambda s: s.quantile(0.10)),
                p90_gap=("gap_l", lambda s: s.quantile(0.90)),
                median_lap_s=("lap_time_s", "median"),
                best_lap_s=("lap_time_s", "min"),
                first_lap=("lap_number", "min"),
                last_lap=("lap_number", "max"),
                session_median_s=("session_median_s", "first"),
            )
            .reset_index()
        )

    # Funnel diagnostics, per driver/session; useful for the paper and for
    # explaining why a driver is missing/low-sample.
    d = laps.copy()
    d["after_basic"] = ~d["basic_excluded"]
    d["after_107"] = d["after_basic"] & (~d["excluded_107"].astype(bool))
    keep_keys = set(
        zip(candidates["session_id"], candidates["driver_id"], candidates["lap_number"])
        if not candidates.empty else []
    )
    d["kept"] = [
        (sid, did, lap) in keep_keys
        for sid, did, lap in zip(d["session_id"], d["driver_id"], d["lap_number"])
    ]
    diagnostics = (
        d.groupby(["season", "round", "session_id", "session_type", "driver_id", "code"], dropna=False)
        .agg(
            raw_laps=("lap_number", "size"),
            lap1=("lap_number", lambda s: int((s <= 1).sum())),
            pit_out=("is_pit_out_lap", "sum"),
            pit_in=("is_pit_in_derived", "sum"),
            flag=("flag_excluded", "sum"),
            no_time=("lap_time_s", lambda s: int(s.isna().sum())),
            no_start=("lap_start_utc", lambda s: int(s.isna().sum())),
            after_basic=("after_basic", "sum"),
            after_107=("after_107", "sum"),
            clean_laps=("kept", "sum"),
        )
        .reset_index()
    )
    max_stint = (
        candidates.groupby(["round", "session_id", "driver_id"], as_index=False)
        .agg(max_stint_clean=("stint_clean_laps", "max"))
        if not candidates.empty
        else pd.DataFrame(columns=["round", "session_id", "driver_id", "max_stint_clean"])
    )
    diagnostics = diagnostics.merge(
        max_stint, on=["round", "session_id", "driver_id"], how="left"
    )
    diagnostics["max_stint_clean"] = (
        pd.to_numeric(diagnostics["max_stint_clean"], errors="coerce").fillna(0).astype(int)
    )
    diagnostics["eligible_5"] = diagnostics["max_stint_clean"] >= 5
    diagnostics["reason"] = np.select(
        [
            diagnostics["clean_laps"] == 0,
            diagnostics["max_stint_clean"] < 5,
        ],
        ["no_clean_laps", "lt_5_in_single_stint"],
        default="ok",
    )

    metadata = {
        "sessions": sessions,
        "rounds": rounds,
        "params": cfg,
        "raw_laps": int(len(laps)),
        "clean_laps": int(len(candidates)),
        "stint_rows": int(len(stint_summary)),
        "drivers": int(candidates["driver_id"].nunique()) if not candidates.empty else 0,
        "session_median": {
            f"R{int(r)}-{sid}": round(float(v), 4)
            for (r, sid), v in med.items()
        },
    }
    LOG.info(
        "Cleaning %s: raw=%d clean=%d drivers=%d (min_clean_laps=%s)",
        sessions, len(laps), len(candidates), metadata["drivers"],
        cfg.get("min_clean_laps"),
    )
    return CleanResult(candidates.reset_index(drop=True), stint_summary, diagnostics, metadata)
