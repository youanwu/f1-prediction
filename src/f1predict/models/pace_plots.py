"""Figures for the pace study, separate from finish predictions."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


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


def plot_measured_inputs(entries, path):
    """Compare each observed pre-race input with measured post-race pace, before imputation."""
    target = "race_pace_gap_pct"
    examples = {
        "fp_longrun_pace": [(11, "COL", (13, 17))],
        "quali_gap_pct": [(20, "BOR", (-10, 10)), (21, "BEA", (-10, -20))],
        "teammate_race_pace_gap": [(10, "ALO", (-28, 11)), (10, "NOR", (40, -32))],
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.3), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.975, top=0.81, bottom=0.07, wspace=0.11, hspace=0.34)
    fig.text(0.025, 0.94, "Actual race pace compared with each pre-race input", color=INK, weight="bold", size=17)
    fig.text(0.025, 0.89, "Each blue dot comes from one driver's race laps. Orange diamonds mark the medians of five groups per graph.",
             color="#44586a", size=11)
    fig.supylabel("Actual race pace gap (%)", x=0.018, color=INK, weight="bold", size=12, y=0.45)
    for axis, (name, label) in zip(axes.flat, INPUT_LABELS.items()):
        subset = entries.dropna(subset=[name, target]).sort_values(name)
        correlation = subset[name].corr(subset[target], method="spearman")
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(color="#e2e8ec", lw=0.7)
        axis.axhline(0, color="#788d9a", linewidth=1)
        axis.tick_params(length=0, pad=6, labelcolor=INK, labelsize=9)
        axis.set_title(label, loc="left", color=INK, weight="bold", size=11, pad=9)
        axis.set_title(f"n = {len(subset)}     ρ = {correlation:.2f}", loc="right", color="#516477", size=10, pad=9)
        axis.scatter(subset[name], subset[target], color=BLUE, alpha=0.38, s=18, edgecolors="none")
        groups = np.array_split(subset[[name, target]].to_numpy(), 5)
        centers = np.array([np.median(group, axis=0) for group in groups if len(group)])
        if len(centers):
            axis.scatter(*centers.T, color=ORANGE, marker="D", s=56, edgecolor="white", zorder=3)
        for number, code, offset in examples.get(name, []):
            match = subset["round"].eq(number) & subset["code"].eq(code)
            if not match.any():
                continue
            point = subset.loc[match, [name, target]].iloc[0].to_numpy()
            axis.scatter(*point, color=INK, edgecolor="white", s=34, zorder=3)
            gap = f"{point[1]:+.2f}%".replace("-", "−")
            axis.annotate(f"{code} · R{number}   {gap}", point, xytext=offset, textcoords="offset points",
                          ha="right" if offset[0] < 0 else "left", va="center", color=INK, size=9, weight="bold",
                          arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.8, "shrinkB": 4},
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.4, "alpha": 0.9})
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_coefficients(history, path):
    """Show pre-race weights and separate post-race fits, with their sample sizes by round."""
    fig, axes = plt.subplots(3, 2, figsize=(11.2, 8.5), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.81, bottom=0.085, wspace=0.19, hspace=0.55)
    fig.text(0.025, 0.94, "How did the weights change from race to race?", color=INK, weight="bold", size=17)
    panels = {
        "fp_longrun_pace": "Weight for practice", "quali_gap_pct": "Weight for qualifying",
        "teammate_race_pace_gap": "Weight for the gap to a teammate", "driver_form": "Weight for recent finishes",
        "intercept": "Constant term", "entries": "Driver records in each fit",
    }
    first, last = history["round"].min(), history["round"].max()
    series = [
        ("forecast", BLUE, "-", "o", "Forecast · all earlier rounds starting with round 1"),
        ("retrospective", ORANGE, "--", "s", f"After the race · round {first} through the round shown"),
    ]
    for axis, (name, title) in zip(axes.flat, panels.items()):
        axis.set_title(title, loc="left", color=INK, weight="bold", size=11, pad=8)
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dde5ea", lw=0.8)
        axis.tick_params(length=0, pad=5, labelcolor=INK, labelsize=9, labelbottom=True)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
        for stage, color, style, marker, label in series:
            sample = history.loc[history["fit"].eq(stage)]
            axis.plot(sample["round"], sample[name], color=color, linestyle=style, marker=marker, lw=2,
                      ms=5.4, markeredgecolor="white", markeredgewidth=0.7, label=label)
            if name == "entries":
                for count in sample.loc[sample["round"].eq(10), name]:
                    axis.annotate(str(count), (10, count), xytext=(0, 12 if stage == "forecast" else -12),
                                  textcoords="offset points", ha="center", va="center", color=color, weight="bold")
        axis.margins(y=0.12)
        if history[name].min() >= 0:
            axis.set_ylim(bottom=0)
        else:
            axis.axhline(0, color="#788d9a", lw=0.9, zorder=1)
    axes[0, 0].set_xticks([*range(first, last, 2), last])
    axes[0, 0].set_xlim(first - 0.35, last + 0.35)
    fig.supxlabel("Round", y=0.018, size=11, color=INK)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.019, 0.918),
               ncol=2, frameon=False, fontsize=10.5, labelcolor=INK, handlelength=2.7, columnspacing=2)
    fig.savefig(path, dpi=160)
    plt.close(fig)
