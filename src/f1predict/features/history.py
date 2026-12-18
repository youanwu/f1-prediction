"""Build pre-race inputs from earlier races in the same season."""

import numpy as np
import pandas as pd


def earlier_average(frame, history, keys, value, settings, denominator=None):
    """Return one pre-race average or rate per entry, using only earlier rounds in history."""
    result = pd.Series(np.nan, index=frame.index)
    window = settings["window_races"]
    if settings["mode"] not in ("uniform", "decay") or settings["half_life_races"] <= 0:
        raise ValueError("Choose uniform or decay weights and a positive half-life in features.yaml.")
    histories = {identity: races for identity, races in history.groupby(keys)}
    for identity, entries in frame.groupby(keys):
        if identity not in histories:
            continue
        past = histories[identity]
        past = past.dropna(subset=[value])
        if denominator:
            past = past[past[denominator].gt(0)]
        for index, race in entries["round"].items():
            sample = past[past["round"].between(race - window, race - 1)]
            if len(sample) < settings["min_periods"]:
                continue
            ages = race - sample["round"]
            if settings["mode"] == "uniform":
                weights = np.ones(len(sample))
            else:
                weights = 0.5 ** (ages / settings["half_life_races"])
            total = (weights * sample[value]).sum()
            count = (weights * sample[denominator]).sum() if denominator else weights.sum()
            result.at[index] = total / count
    return result


def add_practice_history(frame, settings):
    """Add each driver's post-race change and the team's pre-race average from prior rounds."""
    frame = frame.copy()
    frame["practice_race_gap_round"] = frame["fp_longrun_pace"] - frame["race_pace_gap_pct"]
    team_gap = (
        frame.dropna(subset=["practice_race_gap_round"])
        .groupby(["round", "team_id"], as_index=False)["practice_race_gap_round"]
        .median()
    )
    frame["practice_race_gap"] = earlier_average(
        frame, team_gap, ["team_id"], "practice_race_gap_round", settings
    )
    return frame


def add_history(frame, settings):
    """Add pre-race averages to single-season driver results, using each driver's or team's past races."""
    frame = frame.copy()
    teams = frame.drop_duplicates(["round", "team_id"])
    for output, value, denominator in [
        ("pit_crew_median", "pit_crew_median_round", None),
        ("pit_outlier_rate", "pit_outliers_round", "pit_stops_round"),
        ("dnf_rate", "team_dnf", "team_entries"),
        ("team_avg_stops", "team_avg_stops_round", None),
    ]:
        frame[output] = earlier_average(frame, teams, ["team_id"], value, settings[output], denominator)
    for output, value in [("finish_grid_delta", "positions_gained"), ("driver_form", "finish_position")]:
        frame[output] = earlier_average(frame, frame, ["driver_id"], value, settings[output])

    frame = add_practice_history(frame, settings["practice_race_gap"])

    # The race gap becomes an input at the next race where the driver is with the same team.
    pace = frame["race_pace_green"]
    teammates = frame.groupby(["round", "team_id"])["race_pace_green"]
    others = teammates.transform("count") - pace.notna().astype(int)
    mate_pace = (teammates.transform("sum") - pace) / others.where(others.gt(0))
    history = frame.assign(gap_to_teammate=pace - mate_pace)
    frame["teammate_race_pace_gap"] = earlier_average(
        frame, history, ["driver_id", "team_id"], "gap_to_teammate", settings["teammate_race_pace_gap"]
    )
    return frame
