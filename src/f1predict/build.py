"""Build the processed star schema from per-round interim extracts.

No network access happens here. This stage is deterministic given the interim
files plus the config, which makes reruns cheap and safe.
"""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
import pyarrow

from . import SCHEMA_VERSION, __version__, schema
from .config import Config
from .identity import build_identity
from .ingest import load_interim_context
from .utils import (
    atomic_write_json,
    sha256_file,
    utcnow,
    utcnow_iso,
)

LOG = logging.getLogger("f1predict")

RACE_LIKE = {"R", "S"}
PRACTICE = {"FP1", "FP2", "FP3"}
OPENF1_LAP_METRICS = [
    "lap_start_utc", "sector1_s", "sector2_s", "sector3_s", "speed_trap_kph",
    "compound", "tyre_life_laps", "stint_number",
    "is_pit_in_lap", "is_pit_out_lap",
]


def _read_round_table(config: Config, table_name: str) -> pd.DataFrame:
    tbl = schema.table(table_name)
    paths = sorted(config.paths.interim.glob(f"season={config.season}/round=*/{table_name}.parquet"))
    frames = [tbl.read_parquet(path) for path in paths]
    if not frames:
        return tbl.empty_frame()
    return pd.concat(frames, ignore_index=True)


def _read_openf1_table(config: Config, name: str) -> pd.DataFrame:
    paths = sorted(config.paths.interim.glob(f"season={config.season}/round=*/{name}.parquet"))
    frames = [pd.read_parquet(path) for path in paths]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _merge_openf1_laps(base: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """Merge OpenF1 laps without overwriting Jolpica's classification/lap times.

    Base (Jolpica) wins on lap time and position; OpenF1 wins on sectors,
    tyres, stint and pit flags. Rows that only exist in OpenF1 (practice,
    qualifying, sprint qualifying) are appended.
    """
    if extra is None or extra.empty:
        return base
    keys = ["session_id", "driver_id", "lap_number"]
    left = base.copy()
    right = extra.copy()
    merged = left.merge(right, on=keys, how="outer", suffixes=("", "_o1"), indicator=True)

    # Identity columns: fill from the OpenF1 side for new rows.
    for col in ("event_id", "season", "round", "session_type", "team_id"):
        other = f"{col}_o1"
        if other in merged.columns:
            merged[col] = merged[col].where(merged[col].notna(), merged[other])

    # Metrics: OpenF1 takes precedence where present.
    for col in OPENF1_LAP_METRICS:
        other = f"{col}_o1"
        if other in merged.columns:
            merged[col] = merged[other].where(merged[other].notna(), merged[col])

    # Jolpica lap time first; use OpenF1 only when Jolpica has no time.
    if "lap_time_s_o1" in merged.columns:
        merged["lap_time_s"] = merged["lap_time_s"].where(
            merged["lap_time_s"].notna(), merged["lap_time_s_o1"]
        )

    if "ingested_at_utc_o1" in merged.columns:
        merged["ingested_at_utc"] = pd.concat(
            [merged["ingested_at_utc"], merged["ingested_at_utc_o1"]], axis=1
        ).max(axis=1)

    merged["source"] = np.select(
        [
            merged["_merge"].eq("both"),
            merged["_merge"].eq("right_only"),
        ],
        ["fastf1_ergast+openf1", "openf1"],
        default=merged.get("source", pd.Series("fastf1_ergast", index=merged.index)),
    )
    merged["lap_time_str"] = merged["lap_time_s"].map(
        lambda v: None if pd.isna(v) else _format_seconds(float(v))
    )
    drop_cols = [c for c in merged.columns if c.endswith("_o1")] + ["_merge"]
    return merged.drop(columns=drop_cols, errors="ignore")


def _format_seconds(value: float) -> str:
    minutes, rem = divmod(float(value), 60.0)
    if minutes >= 60:
        hours, minutes = divmod(int(minutes), 60)
        return f"{hours}:{minutes:02d}:{rem:06.3f}"
    return f"{int(minutes)}:{rem:06.3f}"


def _write_processed(config: Config, table_name: str, df: pd.DataFrame) -> dict[str, Any]:
    tbl = schema.table(table_name)
    path = config.paths.processed / f"{table_name}.parquet"
    tbl.write_parquet(df, path)
    return {
        "path": str(path.relative_to(config.paths.root)),
        "rows": int(len(df)),
        "columns": len(tbl.columns),
        "sha256": sha256_file(path),
    }


def _fill_team_from_results(
    facts: pd.DataFrame, results: pd.DataFrame
) -> pd.DataFrame:
    """Attach team_id to laps/pit stops using that round's race/sprint entries."""
    out = facts.copy()
    if out.empty:
        return out
    if "team_id" not in out.columns:
        out["team_id"] = pd.NA
    reference = results[results["session_type"].isin(RACE_LIKE)][
        ["season", "round", "driver_id", "team_id"]
    ].dropna(subset=["team_id"]).drop_duplicates()
    if reference.empty:
        return out
    out = out.drop(columns=["team_id"]).merge(
        reference, on=["season", "round", "driver_id"], how="left"
    )
    return out


def _session_status(
    sessions: pd.DataFrame,
    *,
    results: pd.DataFrame,
    laps: pd.DataFrame,
    pits: pd.DataFrame,
    now: pd.Timestamp,
    weather: pd.DataFrame | None = None,
    race_control: pd.DataFrame | None = None,
) -> pd.DataFrame:
    out = sessions.copy()
    result_ids = set(results["session_id"].dropna().astype(str))
    lap_ids = set(laps["session_id"].dropna().astype(str))
    pit_ids = set(pits["session_id"].dropna().astype(str))
    weather_ids = (
        set(weather["session_id"].dropna().astype(str))
        if weather is not None and not weather.empty else set()
    )
    rc_ids = (
        set(race_control["session_id"].dropna().astype(str))
        if race_control is not None and not race_control.empty else set()
    )

    out["has_results"] = out["session_id"].astype(str).isin(result_ids)
    out["has_laps"] = out["session_id"].astype(str).isin(lap_ids)
    out["has_pit_stops"] = out["session_id"].astype(str).isin(pit_ids)
    out["has_weather"] = out["session_id"].astype(str).isin(weather_ids)
    out["has_track_status"] = False
    out["has_race_control"] = out["session_id"].astype(str).isin(rc_ids)

    starts = pd.to_datetime(out["start_utc"], utc=True)
    durations = pd.to_numeric(out["expected_duration_min"], errors="coerce").fillna(60)
    estimated_end = starts + pd.to_timedelta(durations, unit="m")

    status: list[str] = []
    note: list[str] = []
    source: list[str] = []
    for _, row in out.iterrows():
        stype = str(row["session_type"])
        has_results = bool(row["has_results"])
        has_laps = bool(row["has_laps"])
        start = row["start_utc"]
        end = estimated_end.loc[row.name]
        if pd.notna(start) and start > now + timedelta(minutes=5):
            status.append("scheduled")
            note.append("尚未开始")
        elif has_results:
            status.append("complete")
            note.append("名次由 Sprint 发车位反推，无圈速" if stype == "SQ" else "")
        elif stype in PRACTICE and has_laps:
            status.append("complete")
            note.append("OpenF1 仅有圈速/分段，无官方练习赛分类")
        elif stype in PRACTICE:
            status.append("missing_source")
            note.append("练习赛计时需要 F1 账号或 OpenF1；免费源不提供")
        elif pd.notna(end) and end < now - timedelta(minutes=15):
            status.append("missing")
            note.append("会话已结束，但免费源尚无结果")
        else:
            status.append("in_progress")
            note.append("会话进行中或结果尚未发布")

        if stype == "SQ" and has_results:
            source.append("derived:fastf1_ergast:sprint_grid")
        elif bool(row["has_results"]) and (has_laps or bool(row["has_weather"])):
            source.append("fastf1_ergast+openf1")
        elif has_results or bool(row["has_pit_stops"]):
            source.append("fastf1_ergast")
        elif has_laps or bool(row["has_weather"]) or bool(row["has_race_control"]):
            source.append("openf1")
        else:
            source.append("")
    out["data_status"] = pd.Series(status, index=out.index, dtype="string")
    out["data_note"] = pd.Series(note, index=out.index, dtype="string")
    out["data_source"] = pd.Series(source, index=out.index, dtype="string")
    return out


def _build_season_dim(events: pd.DataFrame, sessions: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for season, ev in events.groupby("season"):
        rounds = sorted(int(r) for r in ev["round"].unique() if int(r) > 0)
        race_starts = pd.to_datetime(
            sessions[(sessions["season"] == season) & (sessions["session_type"] == "R")]["start_utc"],
            utc=True,
        )
        races_with_results = set(
            results[(results["season"] == season) & (results["session_type"] == "R")]["round"]
        )
        rows.append(
            {
                "season": int(season),
                "rounds": len(rounds),
                "sprint_rounds": int(ev["is_sprint"].fillna(False).astype(bool).sum()),
                "first_race_utc": race_starts.min() if len(race_starts) else pd.NaT,
                "last_race_utc": race_starts.max() if len(race_starts) else pd.NaT,
                "is_complete": all(r in races_with_results for r in rounds),
            }
        )
    return pd.DataFrame(rows)


def _build_driver_season(results: pd.DataFrame, drivers: pd.DataFrame) -> pd.DataFrame:
    rs = results[results["session_type"].isin(RACE_LIKE)].copy()
    if rs.empty:
        return schema.table("dim_driver_season").empty_frame()
    rs = rs.dropna(subset=["driver_id"])
    rs["team_id"] = rs["team_id"].fillna("")
    rs["classified"] = rs["is_classified"].fillna(False).astype(bool)
    keys = ["season", "driver_id", "team_id"]
    base = (
        rs.groupby(keys, as_index=False)
        .agg(
            first_round=("round", "min"),
            last_round=("round", "max"),
            rounds_entered=("round", "nunique"),
        )
    )
    classified = (
        rs[rs["classified"]]
        .groupby(keys, as_index=False)["round"]
        .nunique()
        .rename(columns={"round": "rounds_classified"})
    )
    out = base.merge(classified, on=keys, how="left")
    out["rounds_classified"] = out["rounds_classified"].fillna(0).astype("int16")
    driver_info = drivers[["driver_id", "code", "number"]].drop_duplicates("driver_id")
    out = out.merge(driver_info, on="driver_id", how="left")
    return out


def _coverage(config: Config, loaded: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, tbl in schema.SCHEMA.items():
        df = loaded.get(name, tbl.empty_frame())
        n = len(df)
        for col in tbl.columns:
            non_null = int(df[col.name].notna().sum()) if n else 0
            rows.append(
                {
                    "table_name": name,
                    "column_name": col.name,
                    "dtype": col.dtype,
                    "rows": n,
                    "non_null": non_null,
                    "coverage_pct": round(100.0 * non_null / n, 2) if n else 0.0,
                    "availability": col.availability,
                    "description": col.description,
                }
            )
    return pd.DataFrame(rows)


def build(config: Config) -> dict[str, Any]:
    """Assemble all processed tables and write manifest + coverage."""
    config.paths.ensure()
    now = pd.Timestamp(utcnow())
    context = load_interim_context(config)
    if context.events.empty:
        raise RuntimeError(
            f"No interim calendar for season {config.season}. Run `f1predict ingest` first."
        )

    results = _read_round_table(config, "fact_session_results")
    laps = _read_round_table(config, "fact_laps")
    pits = _read_round_table(config, "fact_pit_stops")

    openf1_laps = _read_openf1_table(config, "openf1_laps")
    openf1_stints = _read_openf1_table(config, "openf1_stints")
    openf1_weather = _read_openf1_table(config, "openf1_weather")
    openf1_rc = _read_openf1_table(config, "openf1_race_control")
    if not openf1_laps.empty:
        LOG.info("Merging %d OpenF1 lap rows into %d race laps", len(openf1_laps), len(laps))
        laps = _merge_openf1_laps(laps, openf1_laps)

    # Keep only sessions that exist in the season's calendar.
    known_sessions = set(context.sessions["session_id"].dropna().astype(str))
    for df_name, df in (("results", results), ("laps", laps), ("pits", pits)):
        before = len(df)
        df.drop(df[~df["session_id"].astype(str).isin(known_sessions)].index, inplace=True)
        if before != len(df):
            LOG.warning("%s: dropped %d rows with unknown session_id", df_name, before - len(df))

    laps = _fill_team_from_results(laps, results)
    pits = _fill_team_from_results(pits, results)

    identity_tables = build_identity(config, context, results, ingested_at=now.to_pydatetime())
    sessions = _session_status(
        context.sessions, results=results, laps=laps, pits=pits, now=now,
        weather=openf1_weather, race_control=openf1_rc,
    )
    season_dim = _build_season_dim(context.events, sessions, results)
    driver_season = _build_driver_season(results, context.drivers)

    stints = (
        schema.table("fact_stints").cast(openf1_stints)
        if not openf1_stints.empty
        else schema.table("fact_stints").empty_frame()
    )
    weather = (
        schema.table("fact_weather").cast(openf1_weather)
        if not openf1_weather.empty
        else schema.table("fact_weather").empty_frame()
    )
    # OpenF1 occasionally returns rows without a sample timestamp; they cannot
    # form a primary key and are not useful for time-series joins.
    weather = weather.dropna(subset=["sample_time_utc"]).drop_duplicates(
        subset=["session_id", "sample_time_utc"], keep="first"
    ).reset_index(drop=True)
    empty_track = schema.table("fact_track_status").empty_frame()
    race_control = (
        schema.table("fact_race_control").cast(openf1_rc)
        if not openf1_rc.empty
        else schema.table("fact_race_control").empty_frame()
    )

    order = {
        "FP1": 0, "FP2": 1, "FP3": 2, "SQ": 3, "S": 4, "Q": 5, "R": 6,
    }
    results = results.drop_duplicates(subset=["session_id", "driver_id"], keep="first").copy()
    results["_order"] = results["session_type"].map(order).fillna(99)
    results = results.sort_values(["season", "round", "_order", "position"]).drop(columns="_order")
    laps = laps.drop_duplicates(
        subset=["session_id", "driver_id", "lap_number"], keep="first"
    ).sort_values(["season", "round", "driver_id", "lap_number"])
    pits = pits.drop_duplicates(
        subset=["session_id", "driver_id", "stop_number"], keep="first"
    ).sort_values(["season", "round", "driver_id", "stop_number"])

    loaded = {
        "dim_season": season_dim,
        "dim_event": context.events,
        "dim_session": sessions,
        "dim_circuit": context.circuits,
        "dim_driver": context.drivers,
        "dim_team": context.constructors,
        "dim_driver_season": driver_season,
        "fact_session_results": results,
        "fact_laps": laps,
        "fact_pit_stops": pits,
        **identity_tables,
        "fact_stints": stints,
        "fact_weather": weather,
        "fact_track_status": empty_track,
        "fact_race_control": race_control,
    }

    table_info: dict[str, Any] = {}
    for name, df in loaded.items():
        table_info[name] = _write_processed(config, name, df)
        LOG.info("Wrote %-22s %6d rows", name, len(df))

    coverage = _coverage(config, loaded)
    coverage_path = config.paths.processed / "_meta" / "coverage.csv"
    coverage_path.parent.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(coverage_path, index=False)

    rounds = sorted(int(r) for r in context.events["round"].unique() if int(r) > 0)
    round_metas = []
    for path in sorted(config.paths.interim.glob(f"season={config.season}/round=*/meta.json")):
        try:
            round_metas.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            LOG.warning("Could not read interim meta %s", path)

    status_counts = sessions["data_status"].value_counts(dropna=False).to_dict()
    manifest = {
        "generated_at_utc": utcnow_iso(),
        "season": config.season,
        "rounds": rounds,
        "interim_rounds": [m.get("round") for m in round_metas],
        "schema_version": SCHEMA_VERSION,
        "package_version": __version__,
        "config_hash": config.hash(),
        "config_file": str(config.config_path),
        "source": {
            "name": "fastf1_ergast",
            "backend": "api.jolpi.ca (Ergast successor)",
            "fastf1_version": _fastf1_version(),
            "pyarrow_version": pyarrow.__version__,
            "pandas_version": pd.__version__,
            "notes": (
                "Live timing feed requires F1 credentials; practice/SQ timings and "
                "tyre/weather data are not available from the free source."
            ),
        },
        "sessions_by_status": {str(k): int(v) for k, v in status_counts.items()},
        "tables": table_info,
        "coverage_file": str(coverage_path.relative_to(config.paths.root)),
        "row_counts": {name: info["rows"] for name, info in table_info.items()},
    }
    atomic_write_json(config.paths.processed / "_meta" / "manifest.json", manifest)
    LOG.info("Manifest written: %s", config.paths.processed / "_meta" / "manifest.json")
    return manifest


def _fastf1_version() -> str:
    try:
        import fastf1

        return fastf1.__version__
    except Exception:  # pragma: no cover
        return "unknown"


def read_processed(config: Config, table_name: str) -> pd.DataFrame:
    path = config.paths.processed / f"{table_name}.parquet"
    if not path.exists():
        return schema.table(table_name).empty_frame()
    return schema.table(table_name).read_parquet(path)
