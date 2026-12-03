"""Build the model inputs from saved lap summaries, results, and pit stops."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml

from ..config import Config
from ..targets.race import derive_finish_columns
from .catalog import feature_catalog, feature_table
from .history import add_history

ENTRY = ["round", "driver_id"]
TEAM = ["round", "team_id"]
INPUTS = [
    "grid_position", "quali_rank", "quali_pace", "quali_gap_pct", "teammate_quali_gap",
    "fp_longrun_pace", "fp_clean_laps", "pit_crew_median", "pit_outlier_rate",
    "finish_grid_delta", "dnf_rate", "team_avg_stops", "teammate_race_pace_gap", "driver_form",
    "practice_race_gap",
]


def practice_pace(stints, settings):
    """Combine pre-race practice stint summaries into one pace gap and lap count per driver."""
    stints = stints.copy()
    # A very short stint that is far off the session median is usually an
    # out-lap, a test run, or a wet/dry transition. Drop it before weighting.
    short_slow = stints["clean_laps"].le(2) & stints["median_gap"].gt(0.10)
    stints = stints[~short_slow].copy()
    if stints.empty:
        return pd.DataFrame(columns=["fp_longrun_pace", "fp_clean_laps"])
    laps = stints["clean_laps"]
    # Short stints count less and their pace estimates stay closer to the session median.
    weight = laps / (laps + settings["k"])
    stints["weight"] = weight * stints["session_type"].map(settings["session_weights"])
    stints["weighted_gap"] = stints["weight"] * weight * stints["median_gap"]
    totals = stints.groupby(ENTRY)[["clean_laps", "weight", "weighted_gap"]].sum()
    totals["fp_longrun_pace"] = 100 * totals["weighted_gap"] / totals["weight"]
    return totals.rename(columns={"clean_laps": "fp_clean_laps"})[["fp_longrun_pace", "fp_clean_laps"]]


def qualifying(results):
    """Return each driver's pre-race rank, lap time, field gap, and teammate gap from qualifying results."""
    q = results[results["session_type"].eq("Q")].dropna(subset=["fastest_lap_s"]).copy()
    q = q.rename(columns={"fastest_lap_s": "quali_pace", "position": "quali_rank"})
    median = q.groupby("round")["quali_pace"].transform("median")
    q["quali_gap_pct"] = 100 * (q["quali_pace"] / median - 1)
    mates = q.merge(q[TEAM + ["driver_id", "quali_pace"]], on=TEAM, suffixes=("", "_mate"))
    mates = mates[mates["driver_id"] != mates["driver_id_mate"]]
    fastest_mate = mates.groupby(ENTRY)["quali_pace_mate"].min()
    q = q.set_index(ENTRY)
    q["teammate_quali_gap"] = q["quali_pace"] - fastest_mate
    return q[["quali_rank", "quali_pace", "quali_gap_pct", "teammate_quali_gap"]]


def add_pit_stops(frame, stops):
    """Add post-race pit-stop totals to each entry for use as history at later races."""
    stops = stops[stops["session_id"].str.endswith("-R")].copy()
    stops["valid"] = stops["duration_s"].between(1, 120)
    stops["long_or_short"] = stops["duration_s"].notna() & ~stops["valid"]
    stops["valid_time"] = stops["duration_s"].where(stops["valid"])
    drivers = stops.groupby(ENTRY).agg(
        pit_stops=("stop_number", "size"), valid_pit_stops=("valid", "sum"),
        pit_stationary_s=("valid_time", "sum"), pit_stop_median_s=("valid_time", "median"),
        pit_stop_max_s=("valid_time", "max"), pit_outlier_stops=("long_or_short", "sum"),
    )
    teams = stops.groupby(TEAM).agg(
        pit_stops_round=("stop_number", "size"), valid_stops_round=("valid", "sum"),
        pit_outliers_round=("long_or_short", "sum"), pit_crew_median_round=("valid_time", "median"),
    )
    frame = frame.join(drivers, on=ENTRY)
    entries = frame.groupby(TEAM).agg(
        team_entries=("driver_id", "size"), team_dnf=("dnf", "sum"),
        team_avg_stops_round=("valid_pit_stops", "mean"),
    )
    return frame.join(entries, on=TEAM).join(teams, on=TEAM)


def build_feature_frame(config):
    """Read the single-season CSVs and write pre-race inputs alongside clearly named post-race results."""
    tables = config.paths.csv / "tables"
    overrides = yaml.safe_load((config.paths.root / "configs/features.yaml").read_text()) or {}
    catalog = feature_catalog()
    settings = {name: {**spec.default_params, **overrides.get(name, {})} for name, spec in catalog.items()}

    def season_table(name, folder=tables):
        table = pd.read_csv(folder / f"{name}.csv", float_precision="round_trip")
        return table[table["season"] == config.season]

    results = season_table("fact_session_results")
    columns = [
        "season", "round", "driver_id", "team_id", "position", "grid_position", "is_pit_lane_start",
        "status", "status_code", "laps_completed", "points", "race_time_s", "gap_to_winner_s", "time_str",
        "is_classified", "is_dnf", "is_dns", "is_dsq",
    ]
    frame = results.loc[results["session_type"].eq("R"), columns].sort_values(["round", "position"])
    if frame.empty:
        raise ValueError(f"No race results for {config.season} in {tables}")
    frame = frame.astype({"grid_position": "Int64", "laps_completed": "Int64"})
    frame = derive_finish_columns(frame)
    frame["podium"] = frame["finish_position"].le(3).astype(int)
    frame["dnf"] = frame["is_dnf"].astype(int)
    drivers = pd.read_csv(tables / "dim_driver.csv", usecols=["driver_id", "code"])
    teams = season_table("dim_team")[["team_id", "team_name"]]
    frame = frame.merge(drivers, on="driver_id", how="left", validate="many_to_one")
    frame = frame.merge(teams, on="team_id", how="left", validate="many_to_one")
    frame = add_pit_stops(frame, season_table("fact_pit_stops"))

    summaries = config.paths.csv / "lap_summaries"
    stints = season_table("practice_stints", summaries)
    pace = season_table("race_pace", summaries).set_index(ENTRY)[["median_lap_s", "median_gap_l"]]
    frame = frame.join(pace, on=ENTRY)
    frame["race_pace_green"] = frame["median_lap_s"]
    frame["race_pace_gap_pct"] = 100 * frame["median_gap_l"]
    frame = frame.join(qualifying(results), on=ENTRY)
    frame = frame.join(practice_pace(stints, settings["fp_longrun_pace"]), on=ENTRY)
    frame = add_history(frame, settings)
    first = ["season", "round", "driver_id", "code", "team_id", "team_name", *INPUTS,
             "finish_position", "race_pace_green", "race_pace_gap_pct", "positions_gained",
             "podium", "dnf", "is_classified"]
    last = ["median_lap_s", "median_gap_l", "team_entries", "team_dnf", "team_avg_stops_round",
            "pit_stops_round", "valid_stops_round", "pit_outliers_round", "pit_crew_median_round"]
    frame = frame[first + [col for col in frame if col not in first + last] + last]
    manifest = {
        "season": config.season, "rounds": sorted(frame["round"].unique().tolist()), "rows": len(frame),
        "features_implemented": sorted(name for name, spec in catalog.items() if spec.status == "implemented"),
        "features_planned": sorted(name for name, spec in catalog.items() if spec.status == "planned"),
        "params": settings, "params_hash": hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(),
    }
    output = config.paths.root / "data/features"
    output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output) as temporary:
        folder = Path(temporary)
        frame.to_csv(folder / "race_model_frame.csv", index=False)
        feature_table().to_csv(folder / "feature_catalog.csv", index=False)
        (folder / "feature_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for path in folder.iterdir():
            path.replace(output / path.name)
    return frame


if __name__ == "__main__":
    frame = build_feature_frame(Config.load())
    print(f"Wrote {len(frame)} driver entries to data/features/race_model_frame.csv")
