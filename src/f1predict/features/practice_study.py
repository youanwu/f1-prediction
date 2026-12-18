"""Post-race checks of the practice gap used in the README."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .build import ENTRY, practice_pace
from .history import add_practice_history


def team_weekends(entries):
    """Return post-race team gaps and ranks using the same drivers in both sessions."""
    paired = entries.dropna(subset=["fp_longrun_pace", "race_pace_gap_pct"]).copy()
    paired["change_pp"] = paired["fp_longrun_pace"] - paired["race_pace_gap_pct"]
    teams = paired.groupby(["round", "team_name"]).agg(
        drivers=("driver_id", "size"), practice_pct=("fp_longrun_pace", "median"),
        race_pct=("race_pace_gap_pct", "median"), change_pp=("change_pp", "median"),
    )
    for session in ("practice", "race"):
        teams[f"{session}_rank"] = teams.groupby(level="round")[f"{session}_pct"].rank()
    return teams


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
    """Plot post-race changes for each team and count moves in the pace order."""
    medians = teams.groupby(level="team_name")["change_pp"].median().sort_values(ascending=False)
    colors = ["#126d69", "#516477", "#ac5027"]
    ink = "#182f43"
    fig, (gaps, counts) = plt.subplots(1, 2, figsize=(10, 5.4), sharey=True,
                                     gridspec_kw={"width_ratios": [3.3, 1.5]})
    fig.subplots_adjust(left=0.15, right=0.985, top=0.81, bottom=0.11, wspace=0.17)
    fig.text(0.024, 0.93, "Who moved up on race pace?", size=17, weight="bold", color=ink)
    fig.text(0.024, 0.875, "Each dot is one weekend. The diamond marks the team's median.",
             color="#44586a", size=11)
    gaps.set_title("Practice gap − race gap (percentage points)", loc="left", size=11, color=ink)
    gaps.axvline(0, color="#6a7e8c", lw=1, zorder=1)
    gaps.set_axisbelow(True)
    gaps.grid(axis="x", color="#e2e8ec", lw=0.7)
    gaps.set_yticks(range(len(medians)), [name.removesuffix(" F1 Team") for name in medians.index])
    gaps.set_ylim(len(medians) - 0.5, -0.5)
    counts.set_xlim(-0.7, 3.5)
    counts.set_xticks(range(4), ["Median", "Up", "Same", "Down"])
    counts.xaxis.tick_top()
    for label, color in zip(counts.get_xticklabels(), [ink, *colors]):
        label.set_color(color)
        label.set_weight("bold")
    for axis in (gaps, counts):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=6, labelsize=10)
    for row, (team, median) in enumerate(medians.items()):
        sample = teams.xs(team, level="team_name")
        if row % 2 == 0:
            for axis in (gaps, counts):
                axis.axhspan(row - 0.5, row + 0.5, facecolor="#f1f5f7", zorder=0)
        gaps.scatter(sample["change_pp"], np.full(len(sample), row), s=28, color="#5086ad",
                     alpha=0.55, edgecolors="none", zorder=2)
        gaps.scatter(median, row, s=62, marker="D", color=ink, edgecolor="white", zorder=3)
        counts.text(0, row, f"{median:+.2f}", color=ink, ha="center", va="center", weight="bold")
        moves = sample["practice_rank"] - sample["race_rank"]
        for column, (mask, color) in enumerate(zip([moves.gt(0), moves.eq(0), moves.lt(0)], colors), 1):
            counts.text(column, row, str(mask.sum()), color=color, ha="center", va="center", size=11)
    gaps.text(0, -0.11, "← Quicker in practice", transform=gaps.transAxes, color=ink)
    gaps.text(1, -0.11, "Quicker in the race →", transform=gaps.transAxes, ha="right", color=ink)
    counts.text(0.5, -0.11, "Weekends by change in pace rank", transform=counts.transAxes,
                ha="center", color=ink)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def write_practice_study(config, frame, output):
    """Write post-race rankings and return the season with pre-race practice inputs rebuilt without late runs."""
    features = config.paths.root / "data/features"
    settings = json.loads((features / "feature_manifest.json").read_text())["params"]

    def season_data(path, columns=None):
        table = pd.read_csv(path, usecols=columns, low_memory=False)
        return table.loc[table["season"].eq(config.season)]

    teams = team_weekends(frame)
    stints = season_data(config.paths.csv / "lap_summaries/practice_stints.csv")
    tables = config.paths.csv / "tables"
    events = season_data(tables / "dim_event.csv")
    sundays = events.loc[pd.to_datetime(events["event_date"]).dt.dayofweek.eq(6), "round"]
    friday = stints[stints["round"].isin(sundays) & stints["session_type"].isin(["FP1", "FP2"])]
    laps = season_data(tables / "fact_laps.csv", [
        "season", *ENTRY, "session_id", "session_type", "stint_number", "lap_number", "lap_time_s",
        "is_pit_in_lap", "is_pit_out_lap", "lap_start_utc",
    ])
    messages = season_data(tables / "fact_race_control.csv", ["season", "session_id", "flag", "message_time_utc"])
    late = after_flag_runs(laps, messages)
    on_time = stints.loc[~pd.MultiIndex.from_frame(stints[late.names]).isin(late)]
    base = frame.drop(columns=["fp_longrun_pace", "fp_clean_laps"])
    friday_only = base.join(practice_pace(friday, settings["fp_longrun_pace"]), on=ENTRY)
    rechecked = base.join(practice_pace(on_time, settings["fp_longrun_pace"]), on=ENTRY)
    for label, data in [("friday", friday_only), ("without_late_runs", rechecked)]:
        check = team_weekends(data)[["change_pp", "practice_rank", "race_rank"]]
        teams = teams.join(check.add_prefix(f"{label}_"))
    teams.round(6).to_csv(output / "team_weekends.csv")
    plot_team_changes(teams, output / "team_pace.png")
    return add_practice_history(rechecked, settings["practice_race_gap"])
