"""Fetch OpenF1 driver lists for practice sessions (and missing race sessions).

Only the ``/drivers`` endpoint is used here: it tells us who was entered in a
session, which is exactly what the driver-identity layer needs. Laps/tyres/
weather stay in the optional ``enrich`` stage.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import schema
from .config import Config
from .ingest import load_interim_context
from .sources.openf1 import OpenF1Client, OpenF1Unavailable, map_openf1_sessions
from .utils import (
    atomic_write_bytes,
    atomic_write_json,
    read_json,
    utcnow,
    utcnow_iso,
)

LOG = logging.getLogger("f1predict")

ENTRY_COLUMNS = [
    "season", "round", "event_id", "session_id", "session_type",
    "driver_number", "code", "full_name", "team_name", "team_color",
    "source", "fetched_at_utc",
]
PRACTICE_TYPES = {"FP1", "FP2", "FP3"}


def raw_path(config: Config, session_id: str) -> Path:
    return config.paths.raw / "openf1_drivers" / f"{session_id}.json"


def state_path(config: Config) -> Path:
    return config.paths.state / f"openf1_entries_state_{config.season}.json"


def _write_frame(df: pd.DataFrame, path: Path) -> None:
    table = pa.Table.from_pandas(df, preserve_index=False)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    atomic_write_bytes(path, sink.getvalue().to_pybytes())


def _results_sessions(config: Config) -> set[str]:
    paths = sorted(config.paths.interim.glob(f"season={config.season}/round=*/fact_session_results.parquet"))
    ids: set[str] = set()
    for path in paths:
        try:
            df = schema.table("fact_session_results").read_parquet(path)
            ids.update(df["session_id"].dropna().astype(str))
        except Exception:
            continue
    return ids


def _normalize(raw: list[dict], ctx: dict[str, Any], fetched_at: str) -> pd.DataFrame:
    rows = []
    for d in raw:
        number = d.get("driver_number")
        if number is None:
            continue
        rows.append(
            {
                **ctx,
                "driver_number": int(number),
                "code": d.get("name_acronym"),
                "full_name": d.get("full_name"),
                "team_name": d.get("team_name"),
                "team_color": d.get("team_colour"),
                "source": "openf1_drivers",
                "fetched_at_utc": fetched_at,
            }
        )
    return pd.DataFrame(rows, columns=ENTRY_COLUMNS)


def fetch_openf1_entries(config: Config, *, force: bool = False) -> dict[str, Any]:
    """Fetch driver lists for practice sessions and races without results.

    Existing raw JSON files are reused unless ``force`` is set; the function is
    safe to run repeatedly and never touches the core result/lap tables.
    """
    config.paths.ensure()
    context = load_interim_context(config)
    if context.sessions.empty:
        raise RuntimeError("Run `f1predict ingest` before fetching entries.")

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
            state_path(config),
            {"season": config.season, "status": "unavailable", "detail": str(exc),
             "checked_at_utc": utcnow_iso()},
        )
        raise

    mapping = map_openf1_sessions(raw_sessions, context.sessions)
    if mapping.empty:
        return {"status": "no_match", "sessions": 0}
    mapping = mapping.merge(
        context.sessions[["session_id", "round", "event_id", "session_type"]],
        on="session_id", how="left",
    )
    now = utcnow()
    results_sessions = _results_sessions(config)
    now_ts = pd.Timestamp(now)

    selected = []
    for _, m in mapping.iterrows():
        stype = str(m["session_type"])
        start = pd.to_datetime(m["date_start"], utc=True)
        if start > now_ts + pd.Timedelta(minutes=5):
            continue
        if stype in PRACTICE_TYPES:
            selected.append(m)
        elif stype == "R" and str(m["session_id"]) not in results_sessions:
            # e.g. R18: OpenF1 has the race, Jolpica has no result yet.
            selected.append(m)
    selected = sorted(selected, key=lambda x: x["date_start"])
    LOG.info("OpenF1 entries: %d session(s) selected", len(selected))

    state: dict[str, Any] = {
        "season": config.season,
        "status": "ok",
        "started_at_utc": utcnow_iso(),
        "sessions": {},
    }
    by_round: dict[int, list[pd.DataFrame]] = {}
    network_calls = 0
    for i, m in enumerate(selected, start=1):
        sid = str(m["session_id"])
        rnd = int(m["round"])
        ctx = {
            "season": int(m.get("season", config.season)),
            "round": rnd,
            "event_id": str(m["event_id"]),
            "session_id": sid,
            "session_type": str(m["session_type"]),
        }
        path = raw_path(config, sid)
        raw: list[dict] | None = None
        if path.exists() and not force:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                raw = None
        if raw is None:
            calls = 0
            while True:
                try:
                    raw = client.drivers(int(m["session_key"]))
                    break
                except OpenF1Unavailable:
                    raise
                except Exception as exc:
                    calls += 1
                    if calls > 5:
                        LOG.error("OpenF1 drivers %s failed: %s", sid, exc)
                        state["sessions"][sid] = {"status": "error", "error": str(exc)}
                        raw = None
                        break
                    LOG.warning("OpenF1 drivers %s failed (%s); retry in 5s", sid, exc)
                    time.sleep(5)
            if raw is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(raw, indent=1), encoding="utf-8")
                network_calls += 1
                time.sleep(2.1)  # OpenF1 historical limit: 30 requests/minute
        if raw is None:
            continue
        df = _normalize(raw, ctx, utcnow_iso())
        if df.empty:
            continue
        by_round.setdefault(rnd, []).append(df)
        state["sessions"][sid] = {"status": "ok", "rows": len(df),
                                  "session_key": int(m["session_key"])}
        if i % 10 == 0:
            LOG.info("OpenF1 entries %d/%d", i, len(selected))

    for rnd, frames in by_round.items():
        df = pd.concat(frames, ignore_index=True).drop_duplicates(
            subset=["session_id", "driver_number"], keep="first"
        ).sort_values(["session_id", "driver_number"])
        round_dir = config.round_dir(rnd)
        round_dir.mkdir(parents=True, exist_ok=True)
        _write_frame(df, round_dir / "openf1_drivers.parquet")
        LOG.info("OpenF1 entries round %02d: %d rows", rnd, len(df))

    state["finished_at_utc"] = utcnow_iso()
    state["network_calls"] = network_calls
    atomic_write_json(state_path(config), state)
    return state


def read_openf1_entries(config: Config) -> pd.DataFrame:
    paths = sorted(config.paths.interim.glob(f"season={config.season}/round=*/openf1_drivers.parquet"))
    frames = [pd.read_parquet(p) for p in paths]
    if not frames:
        return pd.DataFrame(columns=ENTRY_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def read_state(config: Config) -> dict[str, Any]:
    return read_json(state_path(config), default={}) or {}
