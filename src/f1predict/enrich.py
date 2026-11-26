"""Optional OpenF1 enrichment: practice laps, sectors, tyres, weather, RC.

This module never runs as part of ``ingest``/``build`` unless explicitly
requested. It writes per-round ``openf1_*.parquet`` files that ``build``
merges into the main star schema.

Design guardrails:
- Jolpica stays the authority for race/qualifying classification and race lap
  times; OpenF1 only fills/extends columns.
- Every OpenF1 row is tagged ``source='openf1'`` (or combined), so a later
  audit can separate it.
- If OpenF1 returns 401 (live session), abort cleanly and leave the core data
  untouched.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import schema
from .config import Config
from .ingest import load_interim_context
from .sources.openf1 import OpenF1Client, OpenF1Unavailable, map_openf1_sessions
from .utils import atomic_write_bytes, atomic_write_json, read_json, utcnow, utcnow_iso

LOG = logging.getLogger("f1predict")

OPENF1_TABLES = {
    "openf1_laps": [
        "session_id", "event_id", "season", "round", "session_type",
        "driver_id", "team_id", "lap_number", "lap_time_s", "lap_start_utc",
        "sector1_s", "sector2_s", "sector3_s", "speed_trap_kph",
        "compound", "tyre_life_laps", "stint_number",
        "is_pit_in_lap", "is_pit_out_lap",
        "source", "ingested_at_utc",
    ],
    "openf1_stints": [
        "session_id", "event_id", "season", "round", "driver_id", "team_id",
        "stint_number", "compound", "start_lap", "end_lap",
        "tyre_age_at_start", "laps_count", "source", "ingested_at_utc",
    ],
    "openf1_weather": [
        "session_id", "event_id", "season", "round", "sample_time_utc",
        "air_temp_c", "track_temp_c", "humidity_pct", "pressure_mbar",
        "wind_speed_ms", "wind_direction_deg", "rainfall", "source",
        "ingested_at_utc",
    ],
    "openf1_race_control": [
        "session_id", "event_id", "season", "round", "message_seq",
        "message_time_utc", "lap_number", "category", "flag", "scope",
        "message", "driver_id", "source", "ingested_at_utc",
    ],
}

COMPOUND_MAP = {
    "SOFT": "SOFT",
    "MEDIUM": "MEDIUM",
    "HARD": "HARD",
    "INTERMEDIATE": "INTER",
    "INTER": "INTER",
    "WET": "WET",
}


def _write_frame(df: pd.DataFrame, path) -> None:
    if df.empty:
        df = pd.DataFrame({c: pd.Series(dtype="object") for c in df.columns})
    table = pa.Table.from_pandas(df, preserve_index=False)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    atomic_write_bytes(path, sink.getvalue().to_pybytes())


def _empty(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in columns})


def _driver_number_map(dim_driver: pd.DataFrame) -> tuple[dict[int, str], dict[str, str], dict[str, str]]:
    by_number: dict[int, str] = {}
    by_code: dict[str, str] = {}
    by_name: dict[str, str] = {}
    for _, row in dim_driver.iterrows():
        did = row.get("driver_id")
        if not isinstance(did, str):
            continue
        number = row.get("number")
        if pd.notna(number):
            by_number[int(number)] = did
        code = row.get("code")
        if isinstance(code, str) and code:
            by_code[code.upper()] = did
        name = row.get("full_name")
        if isinstance(name, str) and name:
            by_name[name.casefold()] = did
    return by_number, by_code, by_name


def _extend_driver_map(
    client: OpenF1Client, session_key: int, numbers: set[int],
    by_number: dict[int, str], by_code: dict[str, str], by_name: dict[str, str],
) -> set[int]:
    unknown = {n for n in numbers if n not in by_number}
    if not unknown:
        return set()
    try:
        drivers = client.drivers(session_key)
    except Exception as exc:
        LOG.warning("OpenF1 drivers for session %s failed: %s", session_key, exc)
        return unknown
    for d in drivers:
        number = d.get("driver_number")
        if number is None:
            continue
        number = int(number)
        if number in by_number:
            continue
        code = str(d.get("name_acronym") or "").upper()
        name = str(d.get("full_name") or "").casefold()
        driver_id = by_code.get(code) or by_name.get(name)
        if driver_id:
            by_number[number] = driver_id
    return {n for n in numbers if n not in by_number}


def _session_context(session_row: pd.Series) -> dict[str, Any]:
    return {
        "session_id": str(session_row["session_id"]),
        "event_id": str(session_row["event_id"]),
        "season": int(session_row["season"]),
        "round": int(session_row["round"]),
        "session_type": str(session_row["session_type"]),
    }


def _normalize_laps(rows: list[dict], ctx: dict[str, Any], number_map: dict[int, str],
                    pit_laps: set[tuple[str, int]], now: datetime) -> pd.DataFrame:
    out = []
    for r in rows:
        number = r.get("driver_number")
        if number is None:
            continue
        did = number_map.get(int(number))
        if did is None:
            continue
        lap = r.get("lap_number")
        if lap is None:
            continue
        lap_s = r.get("lap_duration")
        out.append(
            {
                **ctx,
                "driver_id": did,
                "team_id": None,
                "lap_number": int(lap),
                "lap_time_s": lap_s,
                "lap_start_utc": r.get("date_start"),
                "sector1_s": r.get("duration_sector_1"),
                "sector2_s": r.get("duration_sector_2"),
                "sector3_s": r.get("duration_sector_3"),
                "speed_trap_kph": r.get("st_speed"),
                "compound": None,
                "tyre_life_laps": None,
                "stint_number": None,
                "is_pit_in_lap": (did, int(lap)) in pit_laps if pit_laps else None,
                "is_pit_out_lap": r.get("is_pit_out_lap"),
                "source": "openf1",
                "ingested_at_utc": now,
            }
        )
    df = pd.DataFrame(out, columns=OPENF1_TABLES["openf1_laps"])
    if not df.empty:
        df = df.drop_duplicates(
            subset=["session_id", "driver_id", "lap_number"], keep="first"
        )
    return df


def _normalize_stints(rows: list[dict], ctx: dict[str, Any], number_map: dict[int, str],
                      now: datetime) -> pd.DataFrame:
    out = []
    for r in rows:
        number = r.get("driver_number")
        did = number_map.get(int(number)) if number is not None else None
        if did is None:
            continue
        start = r.get("lap_start")
        end = r.get("lap_end")
        if start is None or end is None:
            continue
        out.append(
            {
                **ctx,
                "driver_id": did,
                "team_id": None,
                "stint_number": int(r.get("stint_number") or 1),
                "compound": COMPOUND_MAP.get(str(r.get("compound", "")).upper()),
                "start_lap": int(start),
                "end_lap": int(end),
                "tyre_age_at_start": r.get("tyre_age_at_start"),
                "laps_count": int(end) - int(start) + 1,
                "source": "openf1",
                "ingested_at_utc": now,
            }
        )
    df = pd.DataFrame(out, columns=OPENF1_TABLES["openf1_stints"])
    if not df.empty:
        df = df.drop_duplicates(
            subset=["session_id", "driver_id", "stint_number"], keep="first"
        )
    return df


def _normalize_weather(rows: list[dict], ctx: dict[str, Any], now: datetime) -> pd.DataFrame:
    out = []
    for r in rows:
        out.append(
            {
                **ctx,
                "sample_time_utc": r.get("date"),
                "air_temp_c": r.get("air_temperature"),
                "track_temp_c": r.get("track_temperature"),
                "humidity_pct": r.get("humidity"),
                "pressure_mbar": r.get("pressure"),
                "wind_speed_ms": r.get("wind_speed"),
                "wind_direction_deg": r.get("wind_direction"),
                "rainfall": bool(r.get("rainfall")) if r.get("rainfall") is not None else None,
                "source": "openf1",
                "ingested_at_utc": now,
            }
        )
    df = pd.DataFrame(out, columns=OPENF1_TABLES["openf1_weather"])
    if not df.empty:
        df = df.dropna(subset=["sample_time_utc"]).drop_duplicates(
            subset=["session_id", "sample_time_utc"], keep="first"
        )
    return df


def _normalize_race_control(
    rows: list[dict], ctx: dict[str, Any], number_map: dict[int, str], now: datetime
) -> pd.DataFrame:
    out = []
    for seq, r in enumerate(rows):
        number = r.get("driver_number")
        did = number_map.get(int(number)) if number is not None else None
        out.append(
            {
                **ctx,
                "message_seq": seq,
                "message_time_utc": r.get("date"),
                "lap_number": r.get("lap_number"),
                "category": r.get("category"),
                "flag": r.get("flag"),
                "scope": r.get("scope"),
                "message": r.get("message"),
                "driver_id": did,
                "source": "openf1",
                "ingested_at_utc": now,
            }
        )
    return pd.DataFrame(out, columns=OPENF1_TABLES["openf1_race_control"])


def _state_path(config: Config):
    return config.paths.state / f"openf1_state_{config.season}.json"


def enrich_openf1(config: Config, rounds: list[int] | None = None) -> dict[str, Any]:
    """Fetch OpenF1 data for selected rounds and write per-round staging files."""
    config.paths.ensure()
    context = load_interim_context(config)
    if context.sessions.empty:
        raise RuntimeError("Run `f1predict ingest` before OpenF1 enrichment.")

    client = OpenF1Client(
        config.openf1.base_url,
        timeout=config.timeout_s,
        retries=config.openf1.retries,
        request_interval_s=config.openf1.request_interval_s,
        backoff_base_s=config.openf1.backoff_base_s,
        backoff_max_s=config.openf1.backoff_max_s,
        cache_dir=config.paths.raw / "openf1_cache",
        cache=config.openf1.cache,
    )
    try:
        raw_sessions = client.sessions(config.season)
    except OpenF1Unavailable as exc:
        LOG.error("OpenF1 unavailable: %s", exc)
        atomic_write_json(
            _state_path(config),
            {
                "season": config.season,
                "status": "unavailable",
                "detail": str(exc),
                "checked_at_utc": utcnow_iso(),
            },
        )
        raise

    mapping = map_openf1_sessions(raw_sessions, context.sessions)
    if mapping.empty:
        LOG.warning("OpenF1 returned no sessions that match the calendar")
        return {"status": "no_match", "sessions": 0}

    dim_driver = context.drivers
    by_number, by_code, by_name = _driver_number_map(dim_driver)
    dim_team = context.constructors
    team_by_name = {
        str(row["team_name"]).casefold(): str(row["team_id"])
        for _, row in dim_team.iterrows()
        if pd.notna(row.get("team_name"))
    }

    def match_team(name: str | None) -> str | None:
        if not name:
            return None
        key = name.casefold()
        if key in team_by_name:
            return team_by_name[key]
        for candidate, team_id in team_by_name.items():
            if key in candidate or candidate in key:
                return team_id
        return None

    # Driver -> team fallback from any interim race/sprint results.
    result_frames = []
    for path in sorted(config.paths.interim.glob(f"season={config.season}/round=*/fact_session_results.parquet")):
        try:
            result_frames.append(schema.table("fact_session_results").read_parquet(path))
        except Exception:
            continue
    if result_frames:
        rr = pd.concat(result_frames, ignore_index=True)
        rr = rr[rr["session_type"].isin(["R", "S"])].dropna(subset=["team_id"])
        rr = rr.sort_values(["round"])
        team_by_driver = rr.groupby("driver_id")["team_id"].last().to_dict()
    else:
        team_by_driver = {}

    selected = set(rounds or [int(r) for r in context.events["round"].unique() if int(r) > 0])
    mapping = mapping.merge(
        context.sessions[["session_id", "round", "event_id", "season", "session_type"]],
        on="session_id", how="left",
    )
    mapping = mapping[mapping["round"].isin(selected)]

    state: dict[str, Any] = {
        "season": config.season,
        "status": "ok",
        "started_at_utc": utcnow_iso(),
        "sessions_total": len(mapping),
        "sessions": {},
    }
    session_rows = context.sessions.set_index("session_id", drop=False)
    total = len(mapping)
    done = 0

    def flush_round(round_no: int, bucket: dict[str, list[pd.DataFrame]]) -> None:
        if not any(bucket.values()):
            # Do not overwrite previously successful OpenF1 files with empties.
            LOG.info("OpenF1 round %02d: no rows; nothing written", round_no)
            return
        round_dir = config.round_dir(round_no)
        round_dir.mkdir(parents=True, exist_ok=True)
        for name, frames in bucket.items():
            df = pd.concat(frames, ignore_index=True) if frames else _empty(OPENF1_TABLES[name])
            _write_frame(df, round_dir / f"{name}.parquet")
        LOG.info("OpenF1 round %02d written", round_no)

    # Process one round at a time and flush immediately: a 401/429 halfway
    # through the season must not throw away the rounds already fetched.
    for rnd, group in mapping.sort_values(["round", "date_start"]).groupby("round", sort=True):
        bucket: dict[str, list[pd.DataFrame]] = {
            "openf1_laps": [], "openf1_stints": [], "openf1_weather": [],
            "openf1_race_control": [],
        }
        try:
            for _, m in group.iterrows():
                sid = str(m["session_id"])
                done += 1
                if sid not in session_rows.index:
                    continue
                session_row = session_rows.loc[sid]
                ctx = _session_context(session_row)
                key = int(m["session_key"])
                LOG.info("OpenF1 %d/%d: %s (%s)", done, total, sid, m.get("session_name"))
                try:
                    laps_raw = client.laps(key)
                    stints_raw = client.stints(key)
                    weather_raw = client.weather(key)
                    try:
                        race_control_raw = client.race_control(key)
                    except OpenF1Unavailable:
                        raise
                    except Exception:
                        race_control_raw = []
                    pit_raw = client.pit(key) if ctx["session_type"] in ("R", "S") else []
                except OpenF1Unavailable:
                    flush_round(int(rnd), bucket)
                    raise
                except Exception as exc:
                    LOG.warning("OpenF1 session %s failed: %s", sid, exc)
                    state["sessions"][sid] = {"status": "error", "error": str(exc)}
                    continue

                numbers = {
                    int(r["driver_number"]) for r in laps_raw
                    if r.get("driver_number") is not None
                }
                unknown = _extend_driver_map(client, key, numbers, by_number, by_code, by_name)
                if unknown:
                    LOG.warning("OpenF1 %s: unmapped driver numbers %s", sid, sorted(unknown))

                pit_laps = set()
                for r in pit_raw:
                    number = r.get("driver_number")
                    lap_no = r.get("lap_number")
                    if number is None or lap_no is None:
                        continue
                    did = by_number.get(int(number))
                    if did is not None:
                        pit_laps.add((did, int(lap_no)))
                now = utcnow()
                laps = _normalize_laps(laps_raw, ctx, by_number, pit_laps, now)
                stints = _normalize_stints(stints_raw, ctx, by_number, now)
                weather = _normalize_weather(weather_raw, ctx, now)
                rc = _normalize_race_control(race_control_raw, ctx, by_number, now)

                # Attach stints to laps (compound / tyre life / stint number).
                if not stints.empty and not laps.empty:
                    stints_small = stints[
                        ["driver_id", "stint_number", "compound", "start_lap",
                         "end_lap", "tyre_age_at_start"]
                    ]
                    for _, s in stints_small.iterrows():
                        mask = (
                            laps["driver_id"].eq(s["driver_id"])
                            & laps["lap_number"].between(s["start_lap"], s["end_lap"])
                        )
                        laps.loc[mask, "compound"] = s["compound"]
                        laps.loc[mask, "stint_number"] = s["stint_number"]
                        age0 = 0 if pd.isna(s["tyre_age_at_start"]) else int(s["tyre_age_at_start"])
                        laps.loc[mask, "tyre_life_laps"] = (
                            laps.loc[mask, "lap_number"] - int(s["start_lap"]) + age0
                        )

                # Team: race/sprint results first, then OpenF1 team name.
                if not laps.empty:
                    laps["team_id"] = laps["driver_id"].map(team_by_driver)
                    if laps["team_id"].isna().any():
                        try:
                            drivers = client.drivers(key)
                            for d in drivers:
                                number = d.get("driver_number")
                                team_name = str(d.get("team_name") or "").casefold()
                                if number is None or not team_name:
                                    continue
                                did = by_number.get(int(number))
                                team_id = match_team(team_name)
                                if did and team_id:
                                    laps.loc[
                                        (laps["driver_id"] == did) & laps["team_id"].isna(),
                                        "team_id",
                                    ] = team_id
                        except Exception:
                            pass
                if not stints.empty:
                    stints["team_id"] = stints["driver_id"].map(team_by_driver)

                for name, df in (
                    ("openf1_laps", laps), ("openf1_stints", stints),
                    ("openf1_weather", weather), ("openf1_race_control", rc),
                ):
                    if not df.empty:
                        bucket[name].append(df)
                state["sessions"][sid] = {
                    "status": "ok",
                    "session_key": key,
                    "laps": len(laps),
                    "stints": len(stints),
                    "weather": len(weather),
                    "race_control": len(rc),
                }
        finally:
            flush_round(int(rnd), bucket)

    state["finished_at_utc"] = utcnow_iso()
    atomic_write_json(_state_path(config), state)
    return state


def read_openf1_state(config: Config) -> dict[str, Any]:
    return read_json(_state_path(config), default={}) or {}
