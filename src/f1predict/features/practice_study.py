"""Compare practice and race pace, then lag the comparisons for pre-race use."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .build import ENTRY, practice_pace
from .history import add_practice_history, earlier_average

LONG_RUN_MINIMUM = 5


def team_weekends(entries, *, in_seconds=False):
    """Return post-race team medians and rank gains for drivers timed in both sessions."""
    practice, race = ("practice_s", "race_pace_green") if in_seconds else ("fp_longrun_pace", "race_pace_gap_pct")
    unit = "s" if in_seconds else "pct"
    paired = entries.dropna(subset=[practice, race])
    teams = paired.groupby(["round", "team_name"]).agg(
        drivers=("driver_id", "size"), practice=(practice, "median"), race=(race, "median"),
    ).rename(columns={"practice": f"practice_{unit}", "race": f"race_{unit}"})
    teams["change_s" if in_seconds else "change_pp"] = teams[f"practice_{unit}"] - teams[f"race_{unit}"]
    for session in ("practice", "race"):
        teams[f"{session}_rank"] = teams.groupby(level="round")[f"{session}_{unit}"].rank()
    teams["rank_gain"] = teams["practice_rank"] - teams["race_rank"]
    return teams


def add_long_run_history(entries, teams, settings):
    """Add pre-race averages of a team's earlier gains in seconds and places to driver entries."""
    entries = entries.copy()
    history = teams.reset_index()
    for column, measure in [("practice_rank_gain", "rank_gain"), ("practice_seconds_gain", "change_s")]:
        entries[column] = earlier_average(entries, history, ["team_name"], measure, settings)
    return entries


def _clear_laps(session, messages):
    """Mark pre-race practice laps outside caution intervals and starting before the flag."""
    starts = session["start"]
    ends = starts + pd.to_timedelta(session["lap_time_s"], unit="s")
    keep = starts.notna() & ends.notna()
    warnings = messages["flag"].isin(["YELLOW", "DOUBLE YELLOW", "RED"]) | messages["message"].str.contains(
        "SC DEPLOYED|SAFETY CAR DEPLOYED", na=False
    )
    clears = messages[messages["flag"].isin(["CLEAR", "GREEN"])]
    for warning in messages[warnings].itertuples():
        valid_clear = clears["scope"].eq("Track")
        if warning.scope == "Sector":
            valid_clear |= clears["sector"].eq(warning.sector)
        until = clears.loc[valid_clear & clears["time"].gt(warning.time), "time"].min()
        keep &= ends.le(warning.time) | starts.ge(until)
    flag = messages.loc[messages["flag"].eq("CHEQUERED"), "time"].min()
    return keep & starts.lt(flag) if pd.notna(flag) else keep


def long_run_seconds(laps, messages, minimum=LONG_RUN_MINIMUM):
    """Return each driver's pre-race median seconds from practice stints with enough clean laps."""
    practice = laps[laps["session_type"].isin(["FP1", "FP2", "FP3"])].sort_values(
        ["session_id", "driver_id", "lap_number"]
    ).copy()
    next_out = practice.groupby(["session_id", "driver_id"])["is_pit_out_lap"].shift(-1)
    pit = practice["is_pit_in_lap"].eq(True) | next_out.eq(True) | practice["is_pit_out_lap"].eq(True)
    practice = practice[~pit & practice["lap_number"].gt(1) & practice["lap_time_s"].gt(0)].copy()
    practice["start"] = pd.to_datetime(practice["lap_start_utc"], utc=True, format="ISO8601")
    signals = messages.dropna(subset=["message_time_utc"]).copy()
    signals["time"] = pd.to_datetime(signals["message_time_utc"], utc=True, format="ISO8601")
    signals["sector"] = signals["message"].str.extract(r"TRACK SECTOR (\d+)", expand=False)
    keep = pd.Series(False, index=practice.index)
    for session_id, session in practice.groupby("session_id"):
        keep.loc[session.index] = _clear_laps(session, signals[signals["session_id"].eq(session_id)])
    clean = practice[keep]
    stint = ["session_id", "driver_id", "stint_number"]
    best = clean.groupby(stint)["lap_time_s"].transform("min")
    clean = clean[clean["lap_time_s"].le(1.07 * best)]
    size = clean.groupby(stint)["lap_time_s"].transform("size")
    return clean[size.ge(minimum)].groupby(ENTRY)["lap_time_s"].median().rename("practice_s")


def after_flag_runs(laps, messages):
    """Identify pre-race runs whose timed, non-pit laps all started after the session ended."""
    flags = messages.loc[messages["flag"].eq("CHEQUERED"), ["session_id", "message_time_utc"]].copy()
    flags["end"] = pd.to_datetime(flags["message_time_utc"], utc=True, format="ISO8601")
    ends = flags.groupby("session_id")["end"].min()
    timed = laps.loc[
        laps["session_type"].isin(["FP1", "FP2", "FP3"]) & laps["lap_number"].gt(1)
        & laps["lap_time_s"].notna() & ~laps["is_pit_out_lap"].eq(True) & ~laps["is_pit_in_lap"].eq(True)
    ].join(ends, on="session_id")
    starts = pd.to_datetime(timed["lap_start_utc"], utc=True, format="ISO8601")
    timed["late"] = starts.ge(timed["end"])
    runs = timed.groupby([*ENTRY, "session_type", "stint_number"])["late"].all()
    return runs[runs].index


def plot_team_changes(teams, path):
    """Plot post-race gains in long-run pace rank, distinguishing missing weekends from ties."""
    gains = teams["rank_gain"].unstack("round")
    gains = gains.loc[gains.gt(0).sum(axis=1).sort_values(ascending=False, kind="stable").index]
    colors = ["#08756d", "#516477", "#b74d22"]
    ink = "#182f43"
    fig, (chart, counts) = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True,
                                      gridspec_kw={"width_ratios": [5, 1]})
    fig.subplots_adjust(left=0.134, right=0.986, top=0.76, bottom=0.1, wspace=0.035)
    fig.text(0.025, 0.915, "Who gained places from practice to the race?", size=18, weight="bold", color=ink)
    fig.text(0.025, 0.85, f"Each column is a round. I kept practice runs with at least {LONG_RUN_MINIMUM} clean laps.",
             color="#44586a", size=12)
    chart.set_yticks(range(len(gains)), [name.removesuffix(" F1 Team") for name in gains.index])
    chart.set_xticks(range(len(gains.columns)), gains.columns)
    chart.set_xlim(-0.5, len(gains.columns) - 0.5)
    chart.set_ylim(len(gains) - 0.5, -0.5)
    counts.set_xlim(-0.5, 2.5)
    counts.set_xticks(range(3), ["Up", "Same", "Down"])
    for label, color in zip(counts.get_xticklabels(), colors):
        label.set_color(color)
        label.set_weight("bold")
    for axis in (chart, counts):
        axis.xaxis.tick_top()
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=6, labelsize=10)
    for row, moves in enumerate(gains.to_numpy()):
        counts.axhspan(row - 0.48, row + 0.48, facecolor="#f0f4f6" if row % 2 == 0 else "white")
        for column, gain in enumerate(moves):
            if np.isnan(gain):
                chart.text(column, row, "—", ha="center", va="center", color="#73899a")
                continue
            color = colors[0] if gain > 0 else colors[2] if gain < 0 else colors[1]
            chart.add_patch(plt.Rectangle((column - 0.48, row - 0.47), 0.96, 0.94,
                                          facecolor=color, alpha=min(0.9, 0.08 + 0.16 * abs(gain))))
            chart.text(column, row, f"{gain:+g}" if gain else "0", ha="center", va="center",
                       color="white" if abs(gain) >= 4 else ink, size=9.5)
        for column, mask in enumerate([moves > 0, moves == 0, moves < 0]):
            counts.text(column, row, str(mask.sum()), color=colors[column], ha="center", va="center", weight="bold")
    fig.text(0.025, 0.025, "+ places gained in pace rank      − places lost      0 no change      — no matched times",
             color=ink, size=11)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def write_practice_study(config, frame, output):
    """Write matched post-race rankings and return pre-race inputs using all available practice sessions."""
    features = config.paths.root / "data/features"
    settings = json.loads((features / "feature_manifest.json").read_text())["params"]

    def season_data(path, columns=None):
        table = pd.read_csv(path, usecols=columns, low_memory=False)
        return table.loc[table["season"].eq(config.season)]

    teams = team_weekends(frame)
    stints = season_data(config.paths.csv / "lap_summaries/practice_stints.csv")
    tables = config.paths.csv / "tables"
    laps = season_data(tables / "fact_laps.csv", [
        "season", *ENTRY, "session_id", "session_type", "stint_number", "lap_number", "lap_time_s",
        "is_pit_in_lap", "is_pit_out_lap", "lap_start_utc",
    ])
    messages = season_data(tables / "fact_race_control.csv", [
        "season", "session_id", "flag", "message_time_utc", "message", "scope",
    ])
    late = after_flag_runs(laps, messages)
    on_time = stints.loc[~pd.MultiIndex.from_frame(stints[late.names]).isin(late)]
    base = frame.drop(columns=["fp_longrun_pace", "fp_clean_laps"])
    rechecked = base.join(practice_pace(on_time, settings["fp_longrun_pace"]), on=ENTRY)
    rechecked = add_practice_history(rechecked, settings["practice_race_gap"])
    timed = rechecked.join(long_run_seconds(laps, messages), on=ENTRY)
    long_runs = team_weekends(timed, in_seconds=True)
    teams = teams.join(team_weekends(rechecked).add_prefix("without_late_runs_"), how="outer")
    teams = teams.join(long_runs.add_prefix("long_run_"), how="outer")
    teams.round(6).to_csv(output / "team_weekends.csv")
    plot_team_changes(long_runs, output / "team_pace.png")
    return add_long_run_history(rechecked, long_runs, settings["practice_race_gap"])
