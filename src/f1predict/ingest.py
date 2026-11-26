"""Ingest 2026 (or any season) results/laps/pit stops into per-round interim files.

The unit of work is a round. Each round is fetched and normalized in memory,
then written atomically, so a failed round never corrupts previously good
data. ``data/state/ingest_state_<season>.json`` records what happened.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from . import SCHEMA_VERSION, schema
from .config import Config
from .sources import FastF1ErgastSource
from .transforms import (
    derive_sprint_qualifying,
    normalize_circuits,
    normalize_constructors,
    normalize_drivers,
    normalize_laps,
    normalize_pit_stops,
    normalize_qualifying_results,
    normalize_race_results,
    parse_schedule,
)
from .utils import atomic_write_json, read_json, utcnow, utcnow_iso

LOG = logging.getLogger("f1predict")

SUPPORTED_FACT_SESSIONS = {"R", "Q", "S", "SQ"}


@dataclass
class SeasonContext:
    season: int
    events: pd.DataFrame
    sessions: pd.DataFrame
    drivers: pd.DataFrame
    constructors: pd.DataFrame
    circuits: pd.DataFrame
    source: FastF1ErgastSource | None = None


@dataclass
class RoundOutcome:
    round_no: int
    status: str
    event_id: str = ""
    event_name: str = ""
    results_rows: int = 0
    lap_rows: int = 0
    pit_rows: int = 0
    sessions_done: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    error: str | None = None
    fetched_at_utc: str = ""


def _write_dim(path: Path, table_name: str, df: pd.DataFrame) -> None:
    tbl = schema.table(table_name)
    tbl.write_parquet(tbl.cast(df), path)


def _read_interim_dim(ctx: Config, name: str) -> pd.DataFrame:
    path = ctx.paths.interim / f"season={ctx.season}" / f"{name}.parquet"
    if not path.exists():
        return pd.DataFrame()
    return schema.table(name).read_parquet(path)


def prepare_dimensions(config: Config, source: FastF1ErgastSource | None = None) -> SeasonContext:
    """Fetch calendar + driver/team/circuit dimensions and persist interim copies."""
    source = source or FastF1ErgastSource(config)
    season = config.season
    LOG.info("Fetching %d calendar and dimensions", season)
    raw_schedule = source.schedule(season)
    ergast_schedule = source.race_schedule(season)
    circuit_by_round: dict[int, str] = {}
    if not ergast_schedule.empty and {"round", "circuitId"}.issubset(ergast_schedule.columns):
        for _, row in ergast_schedule.iterrows():
            circuit_by_round[int(row["round"])] = str(row["circuitId"])

    events, sessions = parse_schedule(
        raw_schedule,
        season=season,
        include_testing=config.include_testing,
        circuit_by_round=circuit_by_round,
    )
    drivers = normalize_drivers(source.drivers(season))
    constructors = normalize_constructors(source.constructors(season), season=season)
    circuits = normalize_circuits(source.circuits(season))

    season_dir = config.paths.interim / f"season={season}"
    _write_dim(season_dir / "dim_event.parquet", "dim_event", events)
    _write_dim(season_dir / "dim_session.parquet", "dim_session", sessions)
    _write_dim(season_dir / "dim_driver.parquet", "dim_driver", drivers)
    _write_dim(season_dir / "dim_team.parquet", "dim_team", constructors)
    _write_dim(season_dir / "dim_circuit.parquet", "dim_circuit", circuits)

    LOG.info(
        "Calendar: %d events, %d sessions; %d drivers, %d teams, %d circuits",
        len(events), len(sessions), len(drivers), len(constructors), len(circuits),
    )
    return SeasonContext(
        season=season,
        events=events,
        sessions=sessions,
        drivers=drivers,
        constructors=constructors,
        circuits=circuits,
        source=source,
    )


def _session_due(sessions: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    starts = pd.to_datetime(sessions["start_utc"], utc=True)
    return sessions.loc[starts <= now + timedelta(minutes=30)]


def _state_path(config: Config) -> Path:
    return config.paths.state / f"ingest_state_{config.season}.json"


def _build_state(config: Config, outcomes: dict[int, RoundOutcome]) -> dict[str, Any]:
    previous = read_json(_state_path(config), default={}) or {}
    rounds = previous.get("rounds", {})
    for rnd, out in outcomes.items():
        if out.status == "error" and rnd in rounds:
            # Keep the last successful snapshot metadata, but surface the error.
            rounds[rnd] = {**rounds[rnd], "last_error": out.error, "last_attempt_utc": out.fetched_at_utc}
            continue
        rounds[str(rnd)] = {
            "status": out.status,
            "event_id": out.event_id,
            "event_name": out.event_name,
            "results_rows": out.results_rows,
            "lap_rows": out.lap_rows,
            "pit_rows": out.pit_rows,
            "sessions": out.sessions_done,
            "missing": out.missing,
            "fetched_at_utc": out.fetched_at_utc,
            "error": out.error,
        }
    state = {
        "season": config.season,
        "source": "fastf1_ergast",
        "updated_at_utc": utcnow_iso(),
        "config_hash": config.hash(),
        "data_hash": config.data_hash(),
        "schema_version": SCHEMA_VERSION,
        "rounds": rounds,
    }
    atomic_write_json(_state_path(config), state)
    return state


def ingest_round(
    config: Config,
    context: SeasonContext,
    round_no: int,
    *,
    now: pd.Timestamp | None = None,
) -> RoundOutcome:
    """Fetch and persist one round. Never raises for data-level failures."""
    now = now or pd.Timestamp(utcnow())
    season = context.season
    ev = context.events[context.events["round"].astype(int) == round_no]
    if ev.empty:
        return RoundOutcome(round_no=round_no, status="error", error="round not in calendar")
    event = ev.iloc[0]
    event_id = str(event["event_id"])
    is_sprint = bool(event["is_sprint"])
    round_sessions = context.sessions[
        context.sessions["event_id"].astype(str).eq(event_id)
    ].copy()
    due = _session_due(round_sessions, now)
    due_types = set(due["session_type"].astype(str))

    outcome = RoundOutcome(
        round_no=round_no,
        status="not_due",
        event_id=event_id,
        event_name=str(event["event_name"]),
        fetched_at_utc=utcnow_iso(),
    )
    if not due_types:
        LOG.info("R%02d %s: no session started yet; skipped", round_no, outcome.event_name)
        return outcome

    expected = [s for s in ("R", "Q", "S", "SQ") if s in due_types or
                (s == "SQ" and is_sprint and "S" in due_types)]
    # Only count sessions the free source can actually produce.
    expected = [s for s in expected if s in SUPPORTED_FACT_SESSIONS]

    try:
        raw_race = pd.DataFrame()
        raw_quali = pd.DataFrame()
        raw_sprint = pd.DataFrame()
        if context.source is None:
            raise RuntimeError("ingest_round requires a live source")
        if "R" in due_types:
            raw_race = context.source.race_results(season, round_no)
        if "Q" in due_types:
            raw_quali = context.source.qualifying_results(season, round_no)
        if is_sprint and "S" in due_types:
            raw_sprint = context.source.sprint_results(season, round_no)

        race_norm = normalize_race_results(
            raw_race, season=season, round_no=round_no, event_id=event_id,
            session_id=f"{event_id}-R", session_type="R", ingested_at=utcnow(),
        )
        quali_norm = normalize_qualifying_results(
            raw_quali, season=season, round_no=round_no, event_id=event_id,
            session_id=f"{event_id}-Q", ingested_at=utcnow(),
        )
        sprint_norm = normalize_race_results(
            raw_sprint, season=season, round_no=round_no, event_id=event_id,
            session_id=f"{event_id}-S", session_type="S", ingested_at=utcnow(),
        )
        sq_norm = pd.DataFrame()
        if config.derive_sprint_qualifying and len(sprint_norm):
            sq_norm = derive_sprint_qualifying(
                sprint_norm, season=season, round_no=round_no, event_id=event_id,
                session_id=f"{event_id}-SQ", ingested_at=utcnow(),
            )

        results = [df for df in (race_norm, quali_norm, sprint_norm, sq_norm) if len(df)]
        results_df = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
        if len(results_df):
            results_df = results_df.drop_duplicates(
                subset=["session_id", "driver_id"], keep="first"
            ).sort_values(["session_type", "position"])

        team_map: dict[str, str] = {}
        for raw in (raw_sprint, raw_quali, raw_race):
            if not raw.empty and {"driverId", "constructorId"}.issubset(raw.columns):
                team_map.update(
                    dict(zip(raw["driverId"].astype(str), raw["constructorId"].astype(str)))
                )

        lap_raw = pd.DataFrame()
        pit_raw = pd.DataFrame()
        if len(race_norm):
            lap_raw = context.source.lap_times(season, round_no)
            pit_raw = context.source.pit_stops(season, round_no)
        lap_norm = normalize_laps(
            lap_raw, season=season, round_no=round_no, event_id=event_id,
            session_id=f"{event_id}-R", session_type="R",
            team_map=team_map, ingested_at=utcnow(),
        )
        pit_norm = normalize_pit_stops(
            pit_raw, season=season, round_no=round_no, event_id=event_id,
            session_id=f"{event_id}-R", team_map=team_map, ingested_at=utcnow(),
        )

        round_dir = config.round_dir(round_no)
        round_dir.mkdir(parents=True, exist_ok=True)
        schema.table("fact_session_results").write_parquet(results_df, round_dir / "fact_session_results.parquet")
        schema.table("fact_laps").write_parquet(lap_norm, round_dir / "fact_laps.parquet")
        schema.table("fact_pit_stops").write_parquet(pit_norm, round_dir / "fact_pit_stops.parquet")

        done = sorted(results_df["session_type"].dropna().unique().tolist()) if len(results_df) else []
        outcome.sessions_done = done
        outcome.results_rows = len(results_df)
        outcome.lap_rows = len(lap_norm)
        outcome.pit_rows = len(pit_norm)
        outcome.missing = [s for s in expected if s not in done]
        if len(results_df) == 0:
            outcome.status = "partial" if len(due) else "not_due"
        elif outcome.missing:
            outcome.status = "partial"
        else:
            outcome.status = "ok"
        if "R" in done and len(lap_norm) == 0:
            outcome.missing.append("R:laps")
            outcome.status = "partial"

        meta = {
            "season": season,
            "round": round_no,
            "event_id": event_id,
            "event_name": outcome.event_name,
            "event_format": str(event["event_format"]),
            "source": "fastf1_ergast",
            "fetched_at_utc": outcome.fetched_at_utc,
            "raw_rows": {
                "race_results": len(raw_race),
                "qualifying_results": len(raw_quali),
                "sprint_results": len(raw_sprint),
                "laps": len(lap_raw),
                "pit_stops": len(pit_raw),
            },
            "normalized_rows": {
                "results": len(results_df),
                "laps": len(lap_norm),
                "pit_stops": len(pit_norm),
            },
            "sessions": done,
            "status": outcome.status,
            "missing": outcome.missing,
        }
        atomic_write_json(round_dir / "meta.json", meta)
        LOG.info(
            "R%02d %-28s %-8s results=%4d laps=%4d pits=%3d%s",
            round_no, outcome.event_name[:28], outcome.status,
            len(results_df), len(lap_norm), len(pit_norm),
            f" missing={outcome.missing}" if outcome.missing else "",
        )
    except Exception as exc:  # keep the loop alive; state records the failure
        outcome.status = "error"
        outcome.error = f"{type(exc).__name__}: {exc}"
        LOG.exception("R%02d failed: %s", round_no, exc)
    return outcome


def ingest(config: Config, *, force: bool = False) -> dict[str, Any]:
    """Ingest all selected rounds and return the persisted state document."""
    config.paths.ensure()
    started = utcnow()
    source = FastF1ErgastSource(config)
    context = prepare_dimensions(config, source)

    all_rounds = sorted(int(r) for r in context.events["round"].unique() if int(r) > 0)
    selected = config.rounds or all_rounds
    selected = [r for r in selected if r in all_rounds]
    if not selected:
        LOG.warning("No rounds selected (calendar has %s)", all_rounds)
        return _build_state(config, {})

    previous = read_state(config)
    previous_rounds = previous.get("rounds", {}) or {}
    same_data = (
        previous.get("data_hash") in (None, config.data_hash())
        and previous.get("schema_version") in (None, SCHEMA_VERSION)
    )

    LOG.info("Ingesting %d round(s) for %d: %s", len(selected), config.season, selected)
    outcomes: dict[int, RoundOutcome] = {}
    skipped = 0
    for rnd in selected:
        info = previous_rounds.get(str(rnd), {})
        round_dir = config.round_dir(rnd)
        files_ok = all(
            (round_dir / f"{name}.parquet").exists()
            for name in ("fact_session_results", "fact_laps", "fact_pit_stops")
        )
        if (
            not force
            and config.skip_existing
            and same_data
            and info.get("status") == "ok"
            and files_ok
        ):
            skipped += 1
            LOG.info("R%02d %s: already ok; skipped (use --force to refresh)",
                     rnd, info.get("event_name", ""))
            continue
        outcomes[rnd] = ingest_round(config, context, rnd)

    state = _build_state(config, outcomes)
    ok = sum(1 for o in outcomes.values() if o.status == "ok")
    partial = sum(1 for o in outcomes.values() if o.status == "partial")
    errors = sum(1 for o in outcomes.values() if o.status == "error")
    LOG.info(
        "Ingest done in %.1fs: ok=%d partial=%d error=%d not_due=%d skipped=%d",
        (utcnow() - started).total_seconds(), ok, partial, errors,
        sum(1 for o in outcomes.values() if o.status == "not_due"), skipped,
    )
    return state


def load_interim_context(config: Config) -> SeasonContext:
    """Load previously ingested dimensions without touching the network."""
    season_dir = config.paths.interim / f"season={config.season}"
    events = _read_interim_dim(config, "dim_event")
    sessions = _read_interim_dim(config, "dim_session")
    drivers = _read_interim_dim(config, "dim_driver")
    constructors = _read_interim_dim(config, "dim_team")
    circuits = _read_interim_dim(config, "dim_circuit")
    return SeasonContext(
        season=config.season, events=events, sessions=sessions, drivers=drivers,
        constructors=constructors, circuits=circuits,
        source=None,
    )


def read_state(config: Config) -> dict[str, Any]:
    return read_json(_state_path(config), default={}) or {}


def state_summary(config: Config) -> pd.DataFrame:
    state = read_state(config)
    rows = []
    for rnd, info in sorted(state.get("rounds", {}).items(), key=lambda kv: int(kv[0])):
        rows.append({"round": int(rnd), **info})
    return pd.DataFrame(rows)
