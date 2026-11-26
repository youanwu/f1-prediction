"""Pure normalization functions: raw FastF1/Ergast frames -> schema-shaped frames.

Everything here is deterministic and network-free so it can be unit-tested
with small fixtures. No function mutates its input.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from .utils import format_seconds, slugify, td_seconds

# FastF1 event schedule session names -> canonical codes.
SESSION_NAME_MAP = {
    "Practice 1": "FP1",
    "Practice 2": "FP2",
    "Practice 3": "FP3",
    "Sprint Qualifying": "SQ",
    "Sprint Shootout": "SQ",
    "Sprint": "S",
    "Qualifying": "Q",
    "Race": "R",
}

EXPECTED_DURATION_MIN = {
    "FP1": 60,
    "FP2": 60,
    "FP3": 60,
    "SQ": 30,
    "S": 60,
    "Q": 60,
    "R": 120,
}

DNS_STATUSES = {
    "did not start",
    "withdrawn",
    "did not arrive",
    "did not qualify",
    "did not prequalify",
}
DSQ_STATUSES = {"disqualified", "excluded"}


def _col(df: pd.DataFrame, name: str, default: Any = pd.NA) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series(default, index=df.index)


def _as_str(series: pd.Series) -> pd.Series:
    return series.astype("string")


def _status_code(status: str | None) -> str:
    if status is None or pd.isna(status):
        return "unknown"
    text = str(status).strip().lower()
    if text == "finished":
        return "finished"
    if text == "lapped" or re.fullmatch(r"\+\d+\s*laps?", text):
        return "lapped"
    if text in DNS_STATUSES:
        return "dnq" if "qualify" in text else "dns"
    if text in DSQ_STATUSES:
        return "dsq"
    if text == "not classified":
        return "not_classified"
    if text == "retired":
        return "retired"
    return "retired"


def _bool_or_false(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype("boolean")


def _result_common(
    raw: pd.DataFrame,
    *,
    season: int,
    round_no: int,
    event_id: str,
    session_id: str,
    session_type: str,
    ingested_at: datetime,
) -> dict[str, pd.Series]:
    """Identity columns shared by race/sprint/qualifying result normalizers."""
    n = len(raw)
    return {
        "session_id": pd.Series([session_id] * n, dtype="string"),
        "event_id": pd.Series([event_id] * n, dtype="string"),
        "season": pd.Series([season] * n, dtype="int16"),
        "round": pd.Series([round_no] * n, dtype="int16"),
        "session_type": pd.Series([session_type] * n, dtype="string"),
        "driver_id": _as_str(_col(raw, "driverId")),
        "team_id": _as_str(_col(raw, "constructorId")),
        "ingested_at_utc": pd.Series([ingested_at] * n, dtype="datetime64[ns, UTC]"),
    }


def normalize_race_results(
    raw: pd.DataFrame,
    *,
    season: int,
    round_no: int,
    event_id: str,
    session_id: str,
    session_type: str = "R",
    ingested_at: datetime,
) -> pd.DataFrame:
    """Normalize a FastF1 Ergast race/sprint result frame into fact columns.

    Design choices encoded here:
    - ``grid == 0`` is a pit-lane start, preserved as 0 with a flag.
    - ``race_time_s`` is the official total race time for cars on the lead lap.
    - ``gap_to_winner_s`` is the total-time difference to the winner, not the
      total time itself. It is only populated for cars on the lead lap; lapped
      cars have no comparable official total time.
    - DNF excludes DNS and DSQ; both get their own flags.
    """
    if raw is None or len(raw) == 0:
        return pd.DataFrame()

    n = len(raw)
    position = pd.to_numeric(_col(raw, "position"), errors="coerce")
    position_text = _as_str(_col(raw, "positionText"))
    status = _as_str(_col(raw, "status"))
    status_code = pd.Series(
        [_status_code(v) for v in status], index=raw.index, dtype="string"
    )
    grid = pd.to_numeric(_col(raw, "grid"), errors="coerce")

    lower = status.fillna("").str.lower()
    is_dns = lower.isin(DNS_STATUSES) | position_text.fillna("").str.upper().isin(["W"])
    is_dsq = lower.isin(DSQ_STATUSES) | position_text.fillna("").str.upper().isin(
        ["DSQ", "EX"]
    )
    is_lapped = status_code.eq("lapped")
    is_finished = status_code.eq("finished")
    is_dnf = ~(is_finished | is_lapped | is_dns | is_dsq)

    # Classified = official numeric position text (retired drivers get "R").
    is_classified = position_text.fillna("").str.fullmatch(r"\d+").fillna(False)
    is_classified = is_classified & ~is_dns & ~is_dsq

    millis = pd.to_numeric(_col(raw, "totalRaceTimeMillis"), errors="coerce")
    is_winner = position.eq(1)
    # FastF1's Ergast frame stores the *total* race time in millis for every
    # car on the lead lap. The old implementation treated that value as the
    # gap to the winner, which made ``gap_to_winner_s`` equal to the total
    # time for P2/P3 and broke any race-time feature.
    on_lead_lap = is_finished | is_winner
    race_time = np.where(on_lead_lap & millis.notna(), millis / 1000.0, np.nan)
    winner_s = (
        float(millis[is_winner].iloc[0]) / 1000.0
        if is_winner.any() and pd.notna(millis[is_winner].iloc[0])
        else np.nan
    )
    gap = np.where(
        is_winner & pd.notna(race_time),
        0.0,
        np.where(
            on_lead_lap & ~is_lapped & millis.notna() & pd.notna(winner_s),
            race_time - winner_s,
            np.nan,
        ),
    )
    time_str: list[str | None] = []
    for i in range(n):
        pos = position.iloc[i]
        if pd.notna(pos) and pos == 1 and pd.notna(race_time[i]):
            time_str.append(format_seconds(float(race_time[i])))
        elif status_code.iloc[i] == "lapped":
            time_str.append("+1 Lap")
        elif pd.notna(gap[i]):
            time_str.append(format_seconds(float(gap[i]), signed=True))
        else:
            time_str.append(None)

    fastest_s = _col(raw, "fastestLapTime").map(td_seconds)
    fastest_rank = pd.to_numeric(_col(raw, "fastestLapRank"), errors="coerce")
    fastest_lap_no = pd.to_numeric(_col(raw, "fastestLapNumber"), errors="coerce")
    points = pd.to_numeric(_col(raw, "points"), errors="coerce")
    laps = pd.to_numeric(_col(raw, "laps"), errors="coerce")

    data = _result_common(
        raw,
        season=season,
        round_no=round_no,
        event_id=event_id,
        session_id=session_id,
        session_type=session_type,
        ingested_at=ingested_at,
    )
    data.update(
        {
            "position": position,
            "position_text": position_text,
            "grid_position": grid,
            "is_pit_lane_start": _bool_or_false(grid.eq(0)),
            "points": points,
            "status": status,
            "status_code": status_code,
            "laps_completed": laps,
            "race_time_s": race_time,
            "gap_to_winner_s": gap,
            "time_str": pd.Series(time_str, index=raw.index, dtype="string"),
            "fastest_lap_rank": fastest_rank,
            "fastest_lap_number": fastest_lap_no,
            "fastest_lap_s": fastest_s,
            "fastest_lap_speed_kph": pd.Series(np.nan, index=raw.index),
            "q1_s": pd.Series(np.nan, index=raw.index),
            "q2_s": pd.Series(np.nan, index=raw.index),
            "q3_s": pd.Series(np.nan, index=raw.index),
            "is_classified": is_classified.astype("boolean"),
            "is_dnf": is_dnf.astype("boolean"),
            "is_dns": is_dns.astype("boolean"),
            "is_dsq": is_dsq.astype("boolean"),
            "is_derived": pd.Series(False, index=raw.index, dtype="boolean"),
            "data_quality": pd.Series("official", index=raw.index, dtype="string"),
            "source": pd.Series("fastf1_ergast", index=raw.index, dtype="string"),
        }
    )
    return pd.DataFrame(data)


def normalize_qualifying_results(
    raw: pd.DataFrame,
    *,
    season: int,
    round_no: int,
    event_id: str,
    session_id: str,
    ingested_at: datetime,
) -> pd.DataFrame:
    """Normalize qualifying classification (Q1/Q2/Q3) into fact columns."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame()

    position = pd.to_numeric(_col(raw, "position"), errors="coerce")
    position_text = _as_str(_col(raw, "position"))
    q1 = _col(raw, "Q1").map(td_seconds)
    q2 = _col(raw, "Q2").map(td_seconds)
    q3 = _col(raw, "Q3").map(td_seconds)

    # Best segment is the most representative single lap for display/EDA.
    best = pd.concat([q3, q2, q1], axis=1).min(axis=1, skipna=True)
    time_str = best.map(format_seconds)

    data = _result_common(
        raw,
        season=season,
        round_no=round_no,
        event_id=event_id,
        session_id=session_id,
        session_type="Q",
        ingested_at=ingested_at,
    )
    n = len(raw)
    data.update(
        {
            "position": position,
            "position_text": position_text,
            "grid_position": pd.Series(np.nan, index=raw.index),
            "is_pit_lane_start": pd.Series(pd.NA, index=raw.index, dtype="boolean"),
            "points": pd.Series(np.nan, index=raw.index),
            "status": pd.Series(
                np.where(position.notna(), "Qualified", "No time"),
                index=raw.index,
                dtype="string",
            ),
            "status_code": pd.Series(
                np.where(position.notna(), "qualified", "no_time"),
                index=raw.index,
                dtype="string",
            ),
            "laps_completed": pd.Series(np.nan, index=raw.index),
            "race_time_s": pd.Series(np.nan, index=raw.index),
            "gap_to_winner_s": pd.Series(np.nan, index=raw.index),
            "time_str": time_str.astype("string"),
            "fastest_lap_rank": pd.Series(np.nan, index=raw.index),
            "fastest_lap_number": pd.Series(np.nan, index=raw.index),
            "fastest_lap_s": best.astype("float64"),
            "fastest_lap_speed_kph": pd.Series(np.nan, index=raw.index),
            "q1_s": q1,
            "q2_s": q2,
            "q3_s": q3,
            "is_classified": position.notna().astype("boolean"),
            "is_dnf": pd.Series(False, index=raw.index, dtype="boolean"),
            "is_dns": pd.Series(False, index=raw.index, dtype="boolean"),
            "is_dsq": pd.Series(False, index=raw.index, dtype="boolean"),
            "is_derived": pd.Series(False, index=raw.index, dtype="boolean"),
            "data_quality": pd.Series("official", index=raw.index, dtype="string"),
            "source": pd.Series("fastf1_ergast", index=raw.index, dtype="string"),
        }
    )
    return pd.DataFrame(data)


def derive_sprint_qualifying(
    sprint_results: pd.DataFrame,
    *,
    season: int,
    round_no: int,
    event_id: str,
    session_id: str,
    ingested_at: datetime,
) -> pd.DataFrame:
    """Build an SQ classification from the Sprint grid.

    Free sources do not publish Sprint Qualifying timings. The Sprint grid is
    nevertheless the official SQ result, so we keep it as an explicitly
    derived, no-time record instead of dropping the session.
    """
    if sprint_results is None or len(sprint_results) == 0:
        return pd.DataFrame()
    src = sprint_results.copy()
    grid = pd.to_numeric(src["grid_position"], errors="coerce")
    keep = grid.notna()
    src = src.loc[keep].copy()
    grid = grid.loc[keep]
    n = len(src)
    data = {
        "session_id": pd.Series([session_id] * n, dtype="string"),
        "event_id": pd.Series([event_id] * n, dtype="string"),
        "season": pd.Series([season] * n, dtype="int16"),
        "round": pd.Series([round_no] * n, dtype="int16"),
        "session_type": pd.Series(["SQ"] * n, dtype="string"),
        "driver_id": src["driver_id"].reset_index(drop=True),
        "team_id": src["team_id"].reset_index(drop=True),
        "position": grid.reset_index(drop=True),
        "position_text": grid.map(lambda x: str(int(x))).reset_index(drop=True),
        "grid_position": pd.Series(np.nan, index=range(n)),
        "is_pit_lane_start": grid.eq(0).reset_index(drop=True).astype("boolean"),
        "points": pd.Series(np.nan, index=range(n)),
        "status": pd.Series("Derived from sprint grid", index=range(n), dtype="string"),
        "status_code": pd.Series("derived", index=range(n), dtype="string"),
        "laps_completed": pd.Series(np.nan, index=range(n)),
        "race_time_s": pd.Series(np.nan, index=range(n)),
        "gap_to_winner_s": pd.Series(np.nan, index=range(n)),
        "time_str": pd.Series(pd.NA, index=range(n), dtype="string"),
        "fastest_lap_rank": pd.Series(np.nan, index=range(n)),
        "fastest_lap_number": pd.Series(np.nan, index=range(n)),
        "fastest_lap_s": pd.Series(np.nan, index=range(n)),
        "fastest_lap_speed_kph": pd.Series(np.nan, index=range(n)),
        "q1_s": pd.Series(np.nan, index=range(n)),
        "q2_s": pd.Series(np.nan, index=range(n)),
        "q3_s": pd.Series(np.nan, index=range(n)),
        "is_classified": grid.gt(0).reset_index(drop=True).astype("boolean"),
        "is_dnf": pd.Series(False, index=range(n), dtype="boolean"),
        "is_dns": pd.Series(False, index=range(n), dtype="boolean"),
        "is_dsq": pd.Series(False, index=range(n), dtype="boolean"),
        "is_derived": pd.Series(True, index=range(n), dtype="boolean"),
        "data_quality": pd.Series("derived", index=range(n), dtype="string"),
        "source": pd.Series("derived:fastf1_ergast:sprint_grid", index=range(n), dtype="string"),
        "ingested_at_utc": pd.Series([ingested_at] * n, dtype="datetime64[ns, UTC]"),
    }
    return pd.DataFrame(data)


def normalize_laps(
    raw: pd.DataFrame,
    *,
    season: int,
    round_no: int,
    event_id: str,
    session_id: str,
    session_type: str,
    team_map: dict[str, str] | None,
    ingested_at: datetime,
) -> pd.DataFrame:
    """Normalize race lap timings (Jolpica ``Laps`` endpoint)."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    n = len(raw)
    driver_id = _as_str(_col(raw, "driverId"))
    lap_number = pd.to_numeric(_col(raw, "number"), errors="coerce")
    lap_s = _col(raw, "time").map(td_seconds)
    team_map = team_map or {}
    team_id = driver_id.map(team_map)
    data = {
        "session_id": pd.Series([session_id] * n, dtype="string"),
        "event_id": pd.Series([event_id] * n, dtype="string"),
        "season": pd.Series([season] * n, dtype="int16"),
        "round": pd.Series([round_no] * n, dtype="int16"),
        "session_type": pd.Series([session_type] * n, dtype="string"),
        "driver_id": driver_id,
        "team_id": team_id.astype("string"),
        "lap_number": lap_number,
        "position": pd.to_numeric(_col(raw, "position"), errors="coerce"),
        "lap_time_s": lap_s.astype("float64"),
        "lap_time_str": pd.Series([format_seconds(v) for v in lap_s], index=raw.index, dtype="string"),
        "lap_start_utc": pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns, UTC]"),
        "sector1_s": pd.Series(np.nan, index=raw.index),
        "sector2_s": pd.Series(np.nan, index=raw.index),
        "sector3_s": pd.Series(np.nan, index=raw.index),
        "speed_trap_kph": pd.Series(np.nan, index=raw.index),
        "compound": pd.Series(pd.NA, index=raw.index, dtype="string"),
        "tyre_life_laps": pd.Series(np.nan, index=raw.index),
        "stint_number": pd.Series(np.nan, index=raw.index),
        "is_pit_in_lap": pd.Series(pd.NA, index=raw.index, dtype="boolean"),
        "is_pit_out_lap": pd.Series(pd.NA, index=raw.index, dtype="boolean"),
        "is_accurate": pd.Series(pd.NA, index=raw.index, dtype="boolean"),
        "is_deleted": pd.Series(pd.NA, index=raw.index, dtype="boolean"),
        "track_status": pd.Series(pd.NA, index=raw.index, dtype="string"),
        "source": pd.Series("fastf1_ergast", index=raw.index, dtype="string"),
        "ingested_at_utc": pd.Series([ingested_at] * n, dtype="datetime64[ns, UTC]"),
    }
    out = pd.DataFrame(data)
    out = out.dropna(subset=["driver_id", "lap_number"])
    out = out.drop_duplicates(subset=["driver_id", "lap_number"], keep="first")
    return out.sort_values(["driver_id", "lap_number"]).reset_index(drop=True)


def normalize_pit_stops(
    raw: pd.DataFrame,
    *,
    season: int,
    round_no: int,
    event_id: str,
    session_id: str,
    team_map: dict[str, str] | None,
    ingested_at: datetime,
) -> pd.DataFrame:
    """Normalize pit-stop records (Jolpica ``PitStops`` endpoint)."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    n = len(raw)
    driver_id = _as_str(_col(raw, "driverId"))
    team_map = team_map or {}
    duration_s = _col(raw, "duration").map(td_seconds)
    data = {
        "session_id": pd.Series([session_id] * n, dtype="string"),
        "event_id": pd.Series([event_id] * n, dtype="string"),
        "season": pd.Series([season] * n, dtype="int16"),
        "round": pd.Series([round_no] * n, dtype="int16"),
        "driver_id": driver_id,
        "team_id": driver_id.map(team_map).astype("string"),
        "stop_number": pd.to_numeric(_col(raw, "stop"), errors="coerce"),
        "lap_number": pd.to_numeric(_col(raw, "lap"), errors="coerce"),
        "duration_s": duration_s.astype("float64"),
        "duration_str": pd.Series(
            [format_seconds(v) for v in duration_s], index=raw.index, dtype="string"
        ),
        "local_time_str": _as_str(_col(raw, "time")),
        "source": pd.Series("fastf1_ergast", index=raw.index, dtype="string"),
        "ingested_at_utc": pd.Series([ingested_at] * n, dtype="datetime64[ns, UTC]"),
    }
    out = pd.DataFrame(data)
    out = out.dropna(subset=["driver_id", "stop_number"])
    out = out.drop_duplicates(subset=["driver_id", "stop_number"], keep="first")
    return out.sort_values(["driver_id", "stop_number"]).reset_index(drop=True)


def parse_schedule(
    raw: pd.DataFrame,
    *,
    season: int,
    include_testing: bool,
    circuit_by_round: dict[int, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn FastF1's event-schedule frame into event and session dimensions.

    FastF1's schedule does not carry ``circuitId``; callers pass a
    round -> circuitId map from the Ergast schedule endpoint so the event
    dimension has a valid foreign key.
    """
    rows = raw.copy()
    if not include_testing:
        rows = rows[rows["EventFormat"].astype(str) != "testing"]
    events: list[dict[str, Any]] = []
    sessions: list[dict[str, Any]] = []
    testing_index = 0

    for _, row in rows.iterrows():
        fmt = str(row["EventFormat"])
        is_testing = fmt == "testing"
        if is_testing:
            testing_index += 1
            round_no = 0
            event_id = f"{season}-test-{testing_index:02d}"
            event_name = f"Pre-Season Testing {testing_index}"
            event_slug = f"{event_id}-pre-season-testing"
        else:
            round_no = int(row["RoundNumber"])
            event_id = f"{season}-{round_no:02d}"
            event_name = str(row["EventName"])
            event_slug = f"{event_id}-{slugify(event_name)}"

        event_date = pd.to_datetime(row["EventDate"], errors="coerce")
        session_rows = []
        for idx in range(1, 6):
            name = row.get(f"Session{idx}")
            start = row.get(f"Session{idx}DateUtc")
            if not isinstance(name, str) or pd.isna(start):
                continue
            code = SESSION_NAME_MAP.get(name.strip())
            if code is None:
                continue
            start_ts = pd.to_datetime(start, utc=True)
            session_id = f"{event_id}-{code}"
            session_rows.append(
                {
                    "session_id": session_id,
                    "event_id": event_id,
                    "season": season,
                    "round": round_no,
                    "session_type": code,
                    "session_name": name.strip(),
                    "session_order": idx,
                    "is_sprint_weekend": fmt == "sprint_qualifying",
                    "start_utc": start_ts,
                    "expected_duration_min": EXPECTED_DURATION_MIN.get(code, 60),
                }
            )
        if not session_rows:
            continue
        sess_df = pd.DataFrame(session_rows)
        first = sess_df["start_utc"].min()
        last = sess_df["start_utc"].max()
        events.append(
            {
                "event_id": event_id,
                "season": season,
                "round": round_no,
                "event_slug": event_slug,
                "event_name": event_name,
                "official_name": str(row.get("OfficialEventName", event_name)),
                "circuit_id": (circuit_by_round or {}).get(round_no, ""),
                "country": str(row.get("Country", "")),
                "location": str(row.get("Location", "")),
                "event_date": event_date.date() if pd.notna(event_date) else None,
                "event_format": fmt,
                "is_sprint": fmt == "sprint_qualifying",
                "first_session_utc": first,
                "last_session_utc": last,
            }
        )
        sessions.extend(session_rows)

    events_df = pd.DataFrame(events)
    sessions_df = pd.DataFrame(sessions)
    if not events_df.empty:
        events_df = events_df.sort_values(["season", "round", "event_date"])
    if not sessions_df.empty:
        sessions_df = sessions_df.sort_values(["season", "round", "start_utc", "session_order"])
    return events_df.reset_index(drop=True), sessions_df.reset_index(drop=True)


def normalize_circuits(raw: pd.DataFrame, *, altitude: bool = False) -> pd.DataFrame:
    """Normalize FastF1 Ergast circuit info."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    out = pd.DataFrame(
        {
            "circuit_id": _as_str(_col(raw, "circuitId")),
            "circuit_name": _as_str(_col(raw, "circuitName")),
            "locality": _as_str(_col(raw, "locality")),
            "country": _as_str(_col(raw, "country")),
            "lat": pd.to_numeric(_col(raw, "lat"), errors="coerce"),
            "lon": pd.to_numeric(_col(raw, "long"), errors="coerce"),
            "altitude_m": pd.Series(np.nan, index=raw.index),
            "url": _as_str(_col(raw, "circuitUrl")),
        }
    )
    return out.drop_duplicates(subset=["circuit_id"], keep="first")


def normalize_drivers(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize FastF1 Ergast driver info."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    first = _as_str(_col(raw, "givenName"))
    last = _as_str(_col(raw, "familyName"))
    full = (first.fillna("") + " " + last.fillna("")).str.strip()
    out = pd.DataFrame(
        {
            "driver_id": _as_str(_col(raw, "driverId")),
            "code": _as_str(_col(raw, "driverCode")),
            "number": pd.to_numeric(_col(raw, "driverNumber"), errors="coerce"),
            "first_name": first,
            "last_name": last,
            "full_name": full,
            "nationality": _as_str(_col(raw, "driverNationality")),
            "date_of_birth": pd.to_datetime(_col(raw, "dateOfBirth"), errors="coerce").dt.date,
            "url": _as_str(_col(raw, "driverUrl")),
        }
    )
    return out.drop_duplicates(subset=["driver_id"], keep="first")


def normalize_constructors(raw: pd.DataFrame, *, season: int) -> pd.DataFrame:
    """Normalize FastF1 Ergast constructor info into the season-scoped team dim."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    out = pd.DataFrame(
        {
            "season": pd.Series([season] * len(raw), dtype="int16"),
            "team_id": _as_str(_col(raw, "constructorId")),
            "team_name": _as_str(_col(raw, "constructorName")),
            "nationality": _as_str(_col(raw, "constructorNationality")),
            "url": _as_str(_col(raw, "constructorUrl")),
        }
    )
    return out.drop_duplicates(subset=["team_id"], keep="first")
