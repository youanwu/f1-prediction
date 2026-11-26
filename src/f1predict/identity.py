"""Driver/team/seat identity and replacement classification.

This module turns a curated 2026 market baseline plus observed entries into:

- dim_seat                  baseline seat -> regular driver
- dim_driver_contract      race/reserve/test/practice affiliations
- fact_driver_entry        who actually drove each session, with role labels
- fact_driver_absence      regular seat occupant missing for a session/weekend
- fact_driver_substitution classified replacements (race + practice, with cascade)

Observed race entries come from Jolpica results (preferred) or OpenF1 driver
lists when Jolpica has no result yet (e.g. R18). Practice entries come from
OpenF1 ``/drivers`` only.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import pandas as pd
import yaml

from . import schema
from .config import Config
from .entries import read_openf1_entries
from .utils import utcnow

LOG = logging.getLogger("f1predict")

RACE_TYPES = {"R", "Q", "S", "SQ"}
PRACTICE_TYPES = {"FP1", "FP2", "FP3"}

TEAM_ALIASES = {
    "red bull racing": "red_bull",
    "red bull": "red_bull",
    "racing bulls": "rb",
    "rb f1 team": "rb",
    "rb": "rb",
    "mercedes": "mercedes",
    "ferrari": "ferrari",
    "mclaren": "mclaren",
    "aston martin": "aston_martin",
    "alpine": "alpine",
    "alpine f1 team": "alpine",
    "williams": "williams",
    "haas f1 team": "haas",
    "haas": "haas",
    "audi": "audi",
    "cadillac": "cadillac",
    "cadillac f1 team": "cadillac",
}


def _norm(value: Any) -> str:
    return str(value or "").strip().casefold()


def load_market(config: Config) -> dict[str, Any]:
    path = config.paths.root / "configs" / f"{config.season}_driver_market.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Missing driver market file: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


def _team_map(teams: pd.DataFrame) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for _, row in teams.iterrows():
        tid = str(row["team_id"])
        mapping[_norm(tid)] = tid
        mapping[_norm(row.get("team_name"))] = tid
    mapping.update(TEAM_ALIASES)
    return mapping


def _map_team(name: Any, mapping: dict[str, str]) -> str | None:
    key = _norm(name)
    if key in mapping:
        return mapping[key]
    for candidate, tid in mapping.items():
        if candidate and (candidate in key or key in candidate):
            return tid
    return None


def _driver_maps(drivers: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    by_code: dict[str, str] = {}
    by_name: dict[str, str] = {}
    for _, row in drivers.iterrows():
        did = row.get("driver_id")
        if not isinstance(did, str):
            continue
        code = row.get("code")
        if isinstance(code, str) and code:
            by_code[code.upper()] = did
        name = row.get("full_name")
        if isinstance(name, str) and name:
            by_name[_norm(name)] = did
    return by_code, by_name


def _map_openf1(entries: pd.DataFrame, drivers: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    if entries.empty:
        return pd.DataFrame(columns=["session_id", "driver_id", "team_id", "driver_number", "session_type"])
    by_code, by_name = _driver_maps(drivers)
    team_lookup = _team_map(teams)
    rows = []
    for _, row in entries.iterrows():
        code = str(row.get("code") or "").upper()
        name = _norm(row.get("full_name"))
        did = by_code.get(code) or by_name.get(name)
        tid = _map_team(row.get("team_name"), team_lookup)
        if not did or not tid:
            LOG.debug("Unmapped OpenF1 entry: %s %s (%s)", row.get("code"), row.get("full_name"), row.get("team_name"))
            continue
        rows.append(
            {
                "session_id": str(row["session_id"]),
                "driver_id": did,
                "team_id": tid,
                "driver_number": row.get("driver_number"),
                "session_type": str(row["session_type"]),
                "code": row.get("code"),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["session_id", "driver_id", "team_id", "driver_number", "session_type", "code"])
    return pd.DataFrame(rows).drop_duplicates(subset=["session_id", "driver_id"], keep="first")


def _race_entry_sets(
    results: pd.DataFrame, openf1: pd.DataFrame, event_ids: set[str]
) -> dict[str, pd.DataFrame]:
    """event_id -> observed race entrants (driver_id, team_id)."""
    out: dict[str, pd.DataFrame] = {}
    for event_id in event_ids:
        # Prefer the actual race result.
        r = results[(results["event_id"].astype(str) == event_id) & (results["session_type"] == "R")]
        if not r.empty:
            out[event_id] = r[["driver_id", "team_id"]].dropna().drop_duplicates()
            continue
        # OpenF1 may already have the race (R18).
        r = openf1[(openf1["session_id"].astype(str) == f"{event_id}-R")]
        if not r.empty:
            out[event_id] = r[["driver_id", "team_id"]].drop_duplicates()
            continue
        # Fall back to Q/S/SQ as an entry proxy.
        q = results[results["event_id"].astype(str) == event_id]
        out[event_id] = q[["driver_id", "team_id"]].dropna().drop_duplicates()
    return out


def _seat_lookup(market: dict[str, Any]) -> tuple[
    dict[tuple[str, str], str], dict[str, list[dict]]
]:
    by_team_driver: dict[tuple[str, str], str] = {}
    by_team: dict[str, list[dict]] = {}
    for seat in market["seats"]:
        seat_id = seat["seat_id"]
        team_id = seat["team_id"]
        driver_id = seat["driver_id"]
        by_team_driver[(team_id, driver_id)] = seat_id
        by_team.setdefault(team_id, []).append(seat)
    return by_team_driver, by_team


def _active_sub(
    subs: list[dict[str, Any]], round_no: int, team_id: str, driver_id: str
) -> dict[str, Any] | None:
    for sub in subs:
        if (
            sub["team_id"] == team_id
            and sub["substitute_driver_id"] == driver_id
            and int(sub["start_round"]) <= round_no <= int(sub["end_round"])
        ):
            return sub
    return None


def build_identity(
    config: Config,
    context,
    results: pd.DataFrame,
    *,
    ingested_at: datetime | None = None,
) -> dict[str, pd.DataFrame]:
    now = ingested_at or utcnow()
    market = load_market(config)
    drivers = context.drivers
    teams = context.constructors
    sessions = context.sessions.copy()
    sessions["session_type"] = sessions["session_type"].astype(str)
    results = results.copy()
    practice_entries = _map_openf1(read_openf1_entries(config), drivers, teams)

    # Fill missing three-letter codes from OpenF1 (reserve/test drivers have no
    # code in the Jolpica dimension). Do NOT fill numbers: in this dataset the
    # same reserve can use different numbers for different teams.
    drivers = drivers.copy()
    if not practice_entries.empty:
        code_map = (
            practice_entries.dropna(subset=["code"])
            .groupby("driver_id")["code"]
            .last()
            .to_dict()
        )
        missing_code = drivers["code"].isna() | (drivers["code"].astype(str) == "")
        for idx in drivers[missing_code].index:
            did = drivers.at[idx, "driver_id"]
            if did in code_map:
                drivers.at[idx, "code"] = code_map[did]

    by_team_driver, by_team = _seat_lookup(market)
    market_subs = market.get("race_substitutions", []) or []
    contracts = market.get("driver_contracts", []) or []
    practice_classes = market.get("practice_drivers", {}) or {}

    # ------------------------------------------------------------------
    # dim_seat
    # ------------------------------------------------------------------
    seat_rows = []
    for seat in market["seats"]:
        seat_rows.append(
            {
                "season": config.season,
                "seat_id": seat["seat_id"],
                "team_id": seat["team_id"],
                "seat_label": seat.get("label", seat["seat_id"]),
                "regular_driver_id": seat["driver_id"],
                "start_round": 1,
                "end_round": 23,
                "source": "curated",
                "notes": "",
            }
        )
    dim_seat = schema.table("dim_seat").cast(pd.DataFrame(seat_rows))

    # ------------------------------------------------------------------
    # dim_driver_contract
    # ------------------------------------------------------------------
    contract_rows = []
    for seat in market["seats"]:
        contract_rows.append(
            {
                "season": config.season,
                "driver_id": seat["driver_id"],
                "team_id": seat["team_id"],
                "role": "race",
                "start_round": 1,
                "end_round": 23,
                "is_primary": True,
                "source": "curated_seat",
                "notes": seat.get("label", ""),
            }
        )
    for c in contracts:
        contract_rows.append(
            {
                "season": config.season,
                "driver_id": c["driver_id"],
                "team_id": c["team_id"],
                "role": c.get("role", "reserve"),
                "start_round": int(c.get("start_round", 1)),
                "end_round": int(c.get("end_round", 23)),
                "is_primary": False,
                "source": "curated_contract",
                "notes": c.get("notes", ""),
            }
        )
    dim_contract = schema.table("dim_driver_contract").cast(pd.DataFrame(contract_rows)).drop_duplicates(
        subset=["season", "driver_id", "team_id", "role"], keep="first"
    )

    # ------------------------------------------------------------------
    # Race substitution table (curated)
    # ------------------------------------------------------------------
    sub_rows: list[dict[str, Any]] = []
    for sub in market_subs:
        sub_rows.append(
            {
                "season": config.season,
                "substitution_id": sub["substitution_id"],
                "scope": sub.get("scope", "race_weekend"),
                "team_id": sub["team_id"],
                "seat_id": sub["seat_id"],
                "absent_driver_id": sub["absent_driver_id"],
                "substitute_driver_id": sub["substitute_driver_id"],
                "start_round": int(sub["start_round"]),
                "end_round": int(sub["end_round"]),
                "session_type": sub.get("session_type", "ALL"),
                "substitution_kind": sub.get("substitution_kind", "unclassified"),
                "mechanism": sub.get("mechanism", "unknown"),
                "reason_code": sub.get("reason_code", "unclassified"),
                "reason_text": sub.get("reason_text", ""),
                "cascade_depth": int(sub.get("cascade_depth", 0)),
                "parent_substitution_id": sub.get("parent_substitution_id"),
                "absence_root": sub.get("absence_root"),
                "home_team_id": sub.get("home_team_id"),
                "is_cross_team": bool(sub.get("is_cross_team", False)),
                "source": "curated",
                "notes": sub.get("notes", ""),
                "ingested_at_utc": now,
            }
        )

    # ------------------------------------------------------------------
    # Observed race entry sets and seat assignment
    # ------------------------------------------------------------------
    event_ids = set(sessions["event_id"].astype(str))
    race_sets = _race_entry_sets(results, practice_entries, event_ids)
    race_driver_teams: dict[str, set[tuple[str, str]]] = {
        eid: set(map(tuple, df[["driver_id", "team_id"]].values.tolist()))
        for eid, df in race_sets.items()
    }

    def assign_seat(event_id: str, round_no: int, team_id: str, driver_id: str) -> tuple[str | None, str]:
        if (team_id, driver_id) in by_team_driver:
            return by_team_driver[(team_id, driver_id)], "regular"
        sub = _active_sub(market_subs, round_no, team_id, driver_id)
        if sub:
            return sub["seat_id"], "substitute"
        team_entries = {d for d, t in race_driver_teams.get(event_id, set()) if t == team_id}
        missing = [s for s in by_team.get(team_id, []) if s["driver_id"] not in team_entries]
        if len(missing) == 1:
            return missing[0]["seat_id"], "inferred"
        return None, "unknown"

    def race_label(event_id: str, round_no: int, team_id: str, driver_id: str) -> dict[str, Any]:
        seat_id, how = assign_seat(event_id, round_no, team_id, driver_id)
        sub = _active_sub(market_subs, round_no, team_id, driver_id)
        if sub:
            return {
                "seat_id": seat_id,
                "entry_role": "race_substitute",
                "is_regular": False,
                "is_race_substitute": True,
                "is_practice_only": False,
                "is_practice_substitute": False,
                "replacement_for": sub["absent_driver_id"],
                "absence_root": sub.get("absence_root") or sub["absent_driver_id"],
                "cascade_depth": int(sub.get("cascade_depth", 1)),
                "is_cross_team": bool(sub.get("is_cross_team", False)),
                "home_team_id": sub.get("home_team_id"),
                "substitution_id": sub["substitution_id"],
                "reason_code": sub.get("reason_code", "unclassified"),
                "reason_text": sub.get("reason_text", ""),
            }
        regular = by_team_driver.get((team_id, driver_id))
        if regular:
            return {
                "seat_id": seat_id,
                "entry_role": "race_regular",
                "is_regular": True,
                "is_race_substitute": False,
                "is_practice_only": False,
                "is_practice_substitute": False,
                "replacement_for": None,
                "absence_root": None,
                "cascade_depth": 0,
                "is_cross_team": False,
                "home_team_id": team_id,
                "substitution_id": None,
                "reason_code": "regular",
                "reason_text": "",
            }
        return {
            "seat_id": seat_id,
            "entry_role": "unknown",
            "is_regular": False,
            "is_race_substitute": False,
            "is_practice_only": False,
            "is_practice_substitute": False,
            "replacement_for": None,
            "absence_root": None,
            "cascade_depth": 0,
            "is_cross_team": False,
            "home_team_id": None,
            "substitution_id": None,
            "reason_code": "unclassified",
            "reason_text": f"entry could not be matched to a seat ({how})",
        }

    def number_for(driver_id: str, session_id: str | None = None) -> int | None:
        if session_id is not None and not practice_entries.empty:
            hit = practice_entries[
                (practice_entries["session_id"] == session_id)
                & (practice_entries["driver_id"] == driver_id)
            ]
            if not hit.empty and pd.notna(hit.iloc[0]["driver_number"]):
                return int(hit.iloc[0]["driver_number"])
        row = drivers[drivers["driver_id"] == driver_id]
        if not row.empty and pd.notna(row.iloc[0].get("number")):
            return int(row.iloc[0]["number"])
        return None

    entry_rows: list[dict[str, Any]] = []
    session_info = sessions.set_index("session_id")

    # --- observed race sessions (results preferred, OpenF1 for R18 R) ---
    result_session_ids = set(results["session_id"].dropna().astype(str))
    for sid in sorted(result_session_ids):
        if sid not in session_info.index:
            continue
        sinfo = session_info.loc[sid]
        if str(sinfo["session_type"]) not in RACE_TYPES:
            continue
        block = results[results["session_id"] == sid]
        for _, row in block.iterrows():
            did = row["driver_id"]
            tid = row["team_id"]
            if pd.isna(did) or pd.isna(tid):
                continue
            label = race_label(str(sinfo["event_id"]), int(sinfo["round"]), str(tid), str(did))
            entry_rows.append(
                {
                    "season": config.season,
                    "round": int(sinfo["round"]),
                    "event_id": str(sinfo["event_id"]),
                    "session_id": sid,
                    "session_type": str(sinfo["session_type"]),
                    "driver_id": str(did),
                    "team_id": str(tid),
                    "seat_id": label["seat_id"],
                    "driver_number": number_for(str(did), sid),
                    **{k: label[k] for k in (
                        "entry_role", "is_regular", "is_race_substitute",
                        "is_practice_only", "is_practice_substitute",
                        "replacement_for", "absence_root", "cascade_depth",
                        "is_cross_team", "home_team_id", "substitution_id",
                        "reason_code", "reason_text")},
                    "source": "jolpica_results",
                    "ingested_at_utc": now,
                }
            )

    # R18 R / other races without Jolpica results: use OpenF1 drivers.
    for sid, block in practice_entries.groupby("session_id"):
        if sid in result_session_ids or sid not in session_info.index:
            continue
        sinfo = session_info.loc[sid]
        if str(sinfo["session_type"]) not in RACE_TYPES:
            continue
        for _, row in block.iterrows():
            did, tid = str(row["driver_id"]), str(row["team_id"])
            label = race_label(str(sinfo["event_id"]), int(sinfo["round"]), tid, did)
            entry_rows.append(
                {
                    "season": config.season,
                    "round": int(sinfo["round"]),
                    "event_id": str(sinfo["event_id"]),
                    "session_id": sid,
                    "session_type": str(sinfo["session_type"]),
                    "driver_id": did,
                    "team_id": tid,
                    "seat_id": label["seat_id"],
                    "driver_number": int(row["driver_number"]) if pd.notna(row["driver_number"]) else None,
                    **{k: label[k] for k in (
                        "entry_role", "is_regular", "is_race_substitute",
                        "is_practice_only", "is_practice_substitute",
                        "replacement_for", "absence_root", "cascade_depth",
                        "is_cross_team", "home_team_id", "substitution_id",
                        "reason_code", "reason_text")},
                    "source": "openf1_drivers",
                    "ingested_at_utc": now,
                }
            )

    # --- practice sessions ---
    practice_subs: list[dict[str, Any]] = []
    for sid, block in practice_entries.groupby("session_id"):
        if sid not in session_info.index:
            continue
        sinfo = session_info.loc[sid]
        if str(sinfo["session_type"]) not in PRACTICE_TYPES:
            continue
        event_id = str(sinfo["event_id"])
        rnd = int(sinfo["round"])
        race_team_drivers: dict[str, set[str]] = {}
        for did, tid in race_driver_teams.get(event_id, set()):
            race_team_drivers.setdefault(tid, set()).add(did)
        fp_team_drivers: dict[str, set[str]] = {}
        for _, row in block.iterrows():
            fp_team_drivers.setdefault(str(row["team_id"]), set()).add(str(row["driver_id"]))

        # Extra entrants first, matched to missing regulars by team.
        for _, row in block.iterrows():
            did, tid = str(row["driver_id"]), str(row["team_id"])
            if did in race_team_drivers.get(tid, set()):
                label = race_label(event_id, rnd, tid, did)
                entry_rows.append(
                    {
                        "season": config.season,
                        "round": rnd,
                        "event_id": event_id,
                        "session_id": sid,
                        "session_type": str(sinfo["session_type"]),
                        "driver_id": did,
                        "team_id": tid,
                        "seat_id": label["seat_id"],
                        "driver_number": int(row["driver_number"]) if pd.notna(row["driver_number"]) else None,
                        **{k: label[k] for k in (
                            "entry_role", "is_regular", "is_race_substitute",
                            "is_practice_only", "is_practice_substitute",
                            "replacement_for", "absence_root", "cascade_depth",
                            "is_cross_team", "home_team_id", "substitution_id",
                            "reason_code", "reason_text")},
                        "source": "openf1_drivers",
                        "ingested_at_utc": now,
                    }
                )
                continue

            missing = sorted(race_team_drivers.get(tid, set()) - fp_team_drivers.get(tid, set()))
            replaced = missing[0] if missing else None
            seat_id = by_team_driver.get((tid, replaced)) if replaced else None
            pc = practice_classes.get(did, {})
            pclass = pc.get("class", "reserve") if isinstance(pc, dict) else "reserve"
            reason_code = "rookie_practice" if pclass == "young" else "reserve_practice"
            reason_text = (
                "练习赛新手/青训出场，未参加该周末正赛。"
                if reason_code == "rookie_practice"
                else "练习赛储备/测试车手出场，未参加该周末正赛。"
            )
            contract_team = None
            for c in contracts:
                if c["driver_id"] == did:
                    contract_team = c["team_id"]
                    break
            sub_id = f"S{config.season}-R{rnd:02d}-{sinfo['session_type']}-{seat_id or did}"
            if replaced and seat_id:
                practice_subs.append(
                    {
                        "season": config.season,
                        "substitution_id": sub_id,
                        "scope": "practice",
                        "team_id": tid,
                        "seat_id": seat_id,
                        "absent_driver_id": replaced,
                        "substitute_driver_id": did,
                        "start_round": rnd,
                        "end_round": rnd,
                        "session_type": str(sinfo["session_type"]),
                        "substitution_kind": reason_code,
                        "mechanism": "practice_loan",
                        "reason_code": reason_code,
                        "reason_text": reason_text,
                        "cascade_depth": 1,
                        "parent_substitution_id": None,
                        "absence_root": replaced,
                        "home_team_id": contract_team,
                        "is_cross_team": bool(contract_team and contract_team != tid),
                        "source": "derived_practice",
                        "notes": f"FP-only entry; no race entry this weekend ({sinfo['session_type']}).",
                        "ingested_at_utc": now,
                    }
                )
            entry_rows.append(
                {
                    "season": config.season,
                    "round": rnd,
                    "event_id": event_id,
                    "session_id": sid,
                    "session_type": str(sinfo["session_type"]),
                    "driver_id": did,
                    "team_id": tid,
                    "seat_id": seat_id,
                    "driver_number": int(row["driver_number"]) if pd.notna(row["driver_number"]) else None,
                    "entry_role": "practice_only",
                    "is_regular": False,
                    "is_race_substitute": False,
                    "is_practice_only": True,
                    "is_practice_substitute": bool(replaced),
                    "replacement_for": replaced,
                    "absence_root": replaced,
                    "cascade_depth": 1 if replaced else 0,
                    "is_cross_team": bool(contract_team and contract_team != tid),
                    "home_team_id": contract_team,
                    "substitution_id": sub_id if replaced else None,
                    "reason_code": reason_code,
                    "reason_text": reason_text,
                    "source": "openf1_drivers",
                    "ingested_at_utc": now,
                }
            )

    # ------------------------------------------------------------------
    # Absences
    # ------------------------------------------------------------------
    absence_rows: list[dict[str, Any]] = []
    for sub in market_subs:
        for rnd in range(int(sub["start_round"]), int(sub["end_round"]) + 1):
            absence_rows.append(
                {
                    "season": config.season,
                    "round": rnd,
                    "session_type": "ALL",
                    "team_id": sub["team_id"],
                    "seat_id": sub["seat_id"],
                    "driver_id": sub["absent_driver_id"],
                    "reason_code": sub.get("absent_reason_code", "injury"),
                    "reason_text": sub.get("absent_reason_text", sub.get("reason_text", "")),
                    "replacement_driver_id": sub["substitute_driver_id"],
                    "substitution_id": sub["substitution_id"],
                    "source": "curated",
                    "ingested_at_utc": now,
                }
            )

    # A regular missing without a curated explanation: keep it visible as an
    # unclassified absence instead of silently dropping the seat.
    round_by_event = {
        str(row["event_id"]): int(row["round"]) for _, row in sessions.iterrows()
    }
    covered_seats = {
        (int(sub["start_round"]), sub["seat_id"])
        for sub in market_subs
        for _ in range(int(sub["start_round"]), int(sub["end_round"]) + 1)
    }
    for event_id, pairs in race_driver_teams.items():
        if not pairs:
            continue
        rnd = round_by_event.get(event_id)
        if rnd is None:
            continue
        present_drivers = {d for d, _ in pairs}
        for seat in market["seats"]:
            if seat["team_id"] not in {t for _, t in pairs}:
                continue
            if seat["driver_id"] in present_drivers:
                continue
            if (rnd, seat["seat_id"]) in covered_seats:
                continue
            absence_rows.append(
                {
                    "season": config.season,
                    "round": rnd,
                    "session_type": "ALL",
                    "team_id": seat["team_id"],
                    "seat_id": seat["seat_id"],
                    "driver_id": seat["driver_id"],
                    "reason_code": "unclassified",
                    "reason_text": "常规车手不在该站参赛名单中，且没有人工代打记录。",
                    "replacement_driver_id": None,
                    "substitution_id": None,
                    "source": "derived",
                    "ingested_at_utc": now,
                }
            )

    # Practice absences: regulars missing from an FP session.
    for sid, block in practice_entries.groupby("session_id"):
        if sid not in session_info.index:
            continue
        sinfo = session_info.loc[sid]
        if str(sinfo["session_type"]) not in PRACTICE_TYPES:
            continue
        event_id = str(sinfo["event_id"])
        rnd = int(sinfo["round"])
        race_team_drivers: dict[str, set[str]] = {}
        for did, tid in race_driver_teams.get(event_id, set()):
            race_team_drivers.setdefault(tid, set()).add(did)
        fp_drivers = {str(d) for d in block["driver_id"]}
        practice_sub_by_pair = {
            (s["team_id"], s["absent_driver_id"]): s for s in practice_subs
            if s["session_type"] == str(sinfo["session_type"]) and s["start_round"] == rnd
        }
        for tid, driver_set in race_team_drivers.items():
            for did in sorted(driver_set - fp_drivers):
                sub = practice_sub_by_pair.get((tid, did))
                seat_id = by_team_driver.get((tid, did))
                absence_rows.append(
                    {
                        "season": config.season,
                        "round": rnd,
                        "session_type": str(sinfo["session_type"]),
                        "team_id": tid,
                        "seat_id": seat_id,
                        "driver_id": did,
                        "reason_code": "practice_rest",
                        "reason_text": "常规车手未参加该练习赛（让位给练习赛/储备车手）。",
                        "replacement_driver_id": sub["substitute_driver_id"] if sub else None,
                        "substitution_id": sub["substitution_id"] if sub else None,
                        "source": "derived_practice",
                        "ingested_at_utc": now,
                    }
                )

    entry_df = schema.table("fact_driver_entry").cast(pd.DataFrame(entry_rows))
    entry_df = entry_df.drop_duplicates(subset=["session_id", "driver_id"], keep="first")
    sub_df = schema.table("fact_driver_substitution").cast(pd.DataFrame(sub_rows + practice_subs))
    sub_df = sub_df.drop_duplicates(subset=["substitution_id"], keep="first").sort_values(
        ["start_round", "scope", "substitution_id"]
    )
    absence_df = schema.table("fact_driver_absence").cast(pd.DataFrame(absence_rows))
    absence_df = absence_df.drop_duplicates(
        subset=["season", "round", "session_type", "driver_id"], keep="first"
    ).sort_values(["round", "session_type", "driver_id"])

    return {
        "dim_driver": schema.table("dim_driver").cast(drivers),
        "dim_seat": dim_seat,
        "dim_driver_contract": dim_contract,
        "fact_driver_entry": entry_df,
        "fact_driver_absence": absence_df,
        "fact_driver_substitution": sub_df,
    }
