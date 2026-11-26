"""Build the race-model feature matrix from the star schema.

Rows are driver-races. Features are either same-week (qualifying/grid/FP) or
lagged historical features built only from earlier rounds.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import yaml

from ..catalog import connect
from ..config import Config
from ..targets.race import _load_pace, _load_pits, _load_results
from .catalog import feature_catalog, feature_table
from .history import add_history_features
from .same_week import load_practice_pace, load_qualifying

LOG = logging.getLogger("f1predict.features")

DEFAULT_CONFIG = Path("configs/features.yaml")


def _load_params(path: Path | str | None) -> dict[str, dict[str, Any]]:
    if path and Path(path).exists():
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    else:
        raw = {}
    out = {}
    for spec in feature_catalog().values():
        p = dict(spec.default_params)
        p.update(raw.get(spec.name, {}) or {})
        out[spec.name] = p
    return out


def _race_history(con: duckdb.DuckDBPyConnection, season: int, rounds: list[int]) -> pd.DataFrame:
    rows = []
    for r in rounds:
        t = _load_results(con, r).copy()
        pits, detail = _load_pits(con, r)
        t = t.merge(pits, on="driver_id", how="left")
        t["podium"] = (t["finish_position"] <= 3).astype(int)
        t["dnf"] = t["is_dnf"].astype(int)
        t["race_pace_green"] = np.nan

        # Full race-pace cleaning needs lap_start_utc/flags. In the current
        # snapshot that is available for R1 only; do not fake it for the rest.
        has_timing = con.execute(
            "SELECT COUNT(lap_start_utc) FROM fact_laps WHERE round = ? AND session_type = 'R'",
            [r],
        ).fetchone()[0]
        if has_timing:
            try:
                _, pace = _load_pace(con, r)
                t = t.merge(
                    pace[["driver_id", "median_lap_s", "median_gap_l"]],
                    on="driver_id", how="left",
                )
                t["race_pace_green"] = t["median_lap_s"]
                t["race_pace_gap_pct"] = 100.0 * t["median_gap_l"]
            except RuntimeError:
                pass

        if not detail.empty:
            detail = detail.merge(t[["driver_id", "team_id"]], on="driver_id", how="left")
            team_pit = (
                detail.groupby(["round", "team_id"], as_index=False)
                .agg(
                    pit_stops_round=("stop_number", "size"),
                    valid_stops_round=("valid", "sum"),
                    pit_outliers_round=("outlier", "sum"),
                    pit_crew_median_round=(
                        "duration_s",
                        lambda s: float(s[detail.loc[s.index, "valid"]].median())
                        if detail.loc[s.index, "valid"].any() else np.nan,
                    ),
                )
            )
        else:
            team_pit = pd.DataFrame(columns=["round", "team_id", "pit_stops_round",
                                             "valid_stops_round", "pit_outliers_round",
                                             "pit_crew_median_round"])
        team_meta = (
            t.groupby(["round", "team_id"], as_index=False)
            .agg(team_entries=("driver_id", "size"), team_dnf=("dnf", "sum"),
                 team_avg_stops_round=("valid_pit_stops", "mean"))
        )
        team_meta = team_meta.merge(team_pit, on=["round", "team_id"], how="left")
        t = t.merge(team_meta, on=["round", "team_id"], how="left")
        rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def build_feature_frame(
    config: Config,
    *,
    rounds: list[int] | None = None,
    params_path: str | Path | None = DEFAULT_CONFIG,
    out_dir: Path | None = None,
) -> pd.DataFrame:
    params = _load_params(params_path)
    con = connect(config)
    try:
        if rounds is None:
            max_round = con.execute(
                "SELECT MAX(round) FROM fact_laps WHERE season = ? AND session_type = 'R'",
                [config.season],
            ).fetchone()[0]
            rounds = list(range(1, int(max_round) + 1))
        history = _race_history(con, config.season, rounds)
        if history.empty:
            raise RuntimeError("No race history; run ingest/enrich first.")
        q = load_qualifying(con, config.season, rounds)
        fp = load_practice_pace(
            con, config.season, rounds,
            params={**params["fp_longrun_pace"], "metric_type": "practice_all"},
        )
    finally:
        con.close()

    frame = history.copy()
    if not q.empty:
        frame = frame.merge(
            q[["round", "driver_id", "quali_rank", "quali_pace", "quali_gap_pct", "teammate_quali_gap"]],
            on=["round", "driver_id"], how="left",
        )
    else:
        frame["quali_rank"] = np.nan
        frame["quali_pace"] = np.nan
        frame["quali_gap_pct"] = np.nan
        frame["teammate_quali_gap"] = np.nan
    if not fp.empty:
        frame = frame.merge(fp, on=["round", "driver_id"], how="left")
    else:
        frame["fp_longrun_pace"] = np.nan
        frame["fp_clean_laps"] = np.nan

    frame = add_history_features(frame, history, params=params)

    # Keep column order readable.
    front = ["season", "round", "event_id", "driver_id", "code", "team_id", "team_name",
             "grid_position", "quali_rank", "quali_pace", "quali_gap_pct", "teammate_quali_gap",
             "fp_longrun_pace", "fp_clean_laps",
             "pit_crew_median", "pit_outlier_rate", "finish_grid_delta",
             "dnf_rate", "team_avg_stops", "teammate_race_pace_gap", "driver_form",
             "finish_position", "race_pace_green", "race_pace_gap_pct", "positions_gained",
             "podium", "dnf",
             "is_classified"]
    front = [c for c in front if c in frame.columns]
    rest = [c for c in frame.columns if c not in front]
    frame = frame[front + rest]

    out_dir = out_dir or (config.paths.root / "data" / "features")
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_dir / "race_model_frame.parquet", index=False)
    frame.to_csv(out_dir / "race_model_frame.csv", index=False)
    feature_table().to_csv(out_dir / "feature_catalog.csv", index=False)
    manifest = {
        "season": config.season,
        "rounds": rounds,
        "rows": int(len(frame)),
        "features_implemented": sorted([s.name for s in feature_catalog().values() if s.status == "implemented"]),
        "features_planned": sorted([s.name for s in feature_catalog().values() if s.status == "planned"]),
        "params": params,
        "params_hash": hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest(),
    }
    (out_dir / "feature_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    LOG.info("Feature frame: %s rows=%d cols=%d", out_dir, len(frame), len(frame.columns))
    return frame
