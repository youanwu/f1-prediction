"""Figures for the pace study, separate from finish predictions."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INK = "#182f43"
BLUE = "#28648c"
TEAL = "#08756d"
ORANGE = "#b74d22"
TRACKS = {8: "Austria", 6: "Monaco", 13: "Monza", 10: "Spa"}
INPUT_LABELS = {
    "fp_longrun_pace": "Practice gap (%)",
    "quali_gap_pct": "Qualifying gap (%)",
    "teammate_race_pace_gap": "Gap to teammate (seconds per lap)",
    "driver_form": "Recent average finish (places)",
}


def plot_normalization(entries, path):
    """Show the same post-race driver medians in seconds and relative to each race's reference."""
    measured = entries.dropna(subset=["race_pace_green", "race_pace_gap_pct"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    fig.subplots_adjust(top=0.75, bottom=0.16, left=0.115, right=0.975, wspace=0.11)
    fig.text(0.025, 0.91, "Race pace at four tracks", weight="bold", color=INK, size=17)
    fig.text(0.025, 0.84, "Each dot is a driver. The orange diamond is Antonelli. Each box covers the middle half of the field.",
             color="#44586a", size=11)
    for axis, measure, title, label, color in [
        (axes[0], "race_pace_green", "Median race lap", "Lap time (seconds)", BLUE),
        (axes[1], "race_pace_gap_pct", "Compared with the field", "Gap to the race reference (%)", TEAL),
    ]:
        axis.set_title(title, loc="left", weight="bold", color=color, size=12, pad=8)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=6, labelcolor=INK)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e0e8ec", linewidth=0.7)
        if measure == "race_pace_gap_pct":
            axis.axvline(0, color="#607586", linestyle="--", linewidth=1)
        for row, number in enumerate(TRACKS):
            race = measured.loc[measured["round"].eq(number)].sort_values(measure)
            values = race[measure].to_numpy()
            axis.boxplot(values, positions=[row], orientation="horizontal", widths=0.34, whis=(0, 100),
                         patch_artist=True, manage_ticks=False, boxprops={"facecolor": color, "alpha": 0.25},
                         whiskerprops={"color": color}, capprops={"color": color},
                         medianprops={"color": INK, "linewidth": 2.3})
            heights = row + 0.31 + (np.arange(len(values)) % 3 - 1) * 0.07
            highlight = race["code"].eq("ANT").to_numpy()
            axis.scatter(values[~highlight], heights[~highlight], s=17, color=color, alpha=0.85, edgecolors="none")
            axis.scatter(values[highlight], heights[highlight], s=43, marker="D", color=ORANGE,
                         edgecolors="white", linewidths=0.8, zorder=3)
        axis.set_yticks(range(len(TRACKS)), TRACKS.values())
        axis.set_ylim(len(TRACKS) - 0.38, -0.46)
        axis.set_xlabel(label, color=INK, labelpad=7)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_fitted_inputs(entries, path):
    """Plot the retrospective four-input fit against each observed input, excluding imputed x values."""
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.3), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.975, top=0.81, bottom=0.08, wspace=0.095, hspace=0.35)
    fig.text(0.025, 0.94, "How does the fitted pace change with each input?", color=INK, weight="bold", size=17)
    fig.text(0.025, 0.89, "Each dot is a driver at one race. I left out dots where I had to fill in that input.",
             color="#44586a", size=11)
    fig.supylabel("Fitted race pace gap (%)", x=0.018, color=INK, size=11, y=0.45)
    for axis, (name, label) in zip(axes.flat, INPUT_LABELS.items()):
        subset = entries.dropna(subset=[name])
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(color="#e2e8ec", lw=0.7)
        axis.axhline(0, color="#788d9a", linewidth=1)
        axis.tick_params(length=0, pad=6, labelcolor=INK, labelsize=9)
        axis.set_title(label, loc="left", color=INK, weight="bold", size=11, pad=9)
        axis.set_title(f"n = {len(subset)}", loc="right", color="#516477", size=10, pad=9)
        axis.scatter(subset[name], subset["fitted_gap"], color=BLUE, alpha=0.46, s=19, edgecolors="none")
        if name == "quali_gap_pct":
            for entry in subset[subset[name].gt(10)].itertuples():
                point = (entry.quali_gap_pct, entry.fitted_gap)
                axis.scatter(*point, color=ORANGE, s=27, zorder=3)
                axis.annotate(f"{entry.code} · R{entry.round}", point, xytext=(-8, 0), textcoords="offset points",
                              ha="right", va="center", color=ORANGE, size=9, weight="bold")
    fig.savefig(path, dpi=160)
    plt.close(fig)
