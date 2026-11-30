"""EDA for R1 race targets: tables, figures and a Markdown report."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from .race import TargetBundle

LOG = logging.getLogger("f1predict.targets")

COMPOUND_COLORS = {
    "SOFT": "#e10600",
    "MEDIUM": "#ffd400",
    "HARD": "#c9c9c9",
    "INTER": "#2ecc71",
    "WET": "#3498db",
}
TEAM_COLORS = {
    "mercedes": "#00d2be",
    "ferrari": "#dc0000",
    "mclaren": "#ff8700",
    "red_bull": "#1e41ff",
    "williams": "#005aff",
    "aston_martin": "#006f62",
    "alpine": "#0090ff",
    "haas": "#b6babd",
    "rb": "#6692ff",
    "audi": "#00e701",
    "cadillac": "#b58b5a",
}


def _team_color(team_id: str) -> str:
    return TEAM_COLORS.get(str(team_id), "#777777")


def _md_table(df: pd.DataFrame, cols: list[str], *, float_fmt: str = "{:.3f}") -> str:
    if df.empty:
        return "_No rows._\n"
    header = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [header, sep]
    for _, row in df[cols].iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if pd.isna(v):
                vals.append("")
            elif isinstance(v, (float, np.floating)):
                vals.append(float_fmt.format(float(v)))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    LOG.info("EDA figure: %s", path)


def plot_pace_strip(clean, path: Path, title: str | None = None) -> None:
    df = clean.clean_laps.copy()
    order = df.groupby("code")["lap_time_s"].median().sort_values().index.tolist()
    order = [c for c in order if isinstance(c, str)]
    xpos = {c: i for i, c in enumerate(order)}
    rng = np.random.default_rng(20260308)
    x = df["code"].map(xpos) + rng.uniform(-0.12, 0.12, len(df))
    fig, ax = plt.subplots(figsize=(14, 5.4))
    for compound, group in df.assign(_x=x).groupby(df["compound"].fillna("UNKNOWN")):
        color = COMPOUND_COLORS.get(str(compound).upper(), "#999999")
        ax.scatter(group["_x"], group["lap_time_s"], s=12, alpha=0.55, color=color,
                   edgecolors="none", label=str(compound))
    for code, value in df.groupby("code")["lap_time_s"].median().items():
        ax.plot([xpos[code] - 0.27, xpos[code] + 0.27], [value, value],
                color="#111111", lw=1.1, alpha=0.9)
    ax.set_xticks(range(len(order)), order, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("Race lap time (s)")
    ax.set_xlabel("Driver")
    ax.grid(axis="y", alpha=0.2)
    ax.set_title(title or "Race green-flag pace: clean laps only (pit/SC/red excluded)")
    ax.legend(title="Compound", frameon=False, fontsize=8, loc="upper right")
    _save(fig, path)


def plot_pace_vs_finish(targets: pd.DataFrame, path: Path, rho: float | None,
                        title: str | None = None) -> None:
    df = targets.dropna(subset=["pace_rank", "finish_position"]).copy()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(df["pace_rank"], df["finish_position"], s=55,
               color=[_team_color(t) for t in df["team_id"]], edgecolor="#222222", zorder=3)
    for _, r in df.iterrows():
        ax.annotate(r["code"], (r["pace_rank"], r["finish_position"]),
                    xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Race clean-pace rank (1 = fastest)")
    ax.set_ylabel("Finish position (1 = winner)")
    ax.invert_yaxis()
    ax.grid(alpha=0.2)
    ax.set_title(title or "Race clean pace rank vs finish position")
    if rho is not None:
        ax.text(0.02, 0.02, f"Spearman ρ = {rho:.3f}", transform=ax.transAxes, fontsize=9)
    _save(fig, path)


def plot_grid_finish(targets: pd.DataFrame, path: Path, title: str | None = None) -> None:
    df = targets.dropna(subset=["start_position", "finish_position", "positions_gained"]).copy()
    df = df.sort_values("positions_gained", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, r in df.iterrows():
        color = "#1a9850" if r["positions_gained"] > 0 else ("#d73027" if r["positions_gained"] < 0 else "#777777")
        ax.plot([r["start_position"], r["finish_position"]], [i, i], color=color, lw=2, alpha=0.75)
        ax.scatter(r["start_position"], i, color="#222222", s=28, zorder=3)
        ax.scatter(r["finish_position"], i, color=color, s=38, zorder=4)
        ax.text(max(r["start_position"], r["finish_position"]) + 0.25, i,
                f"{r['positions_gained']:+.0f}", va="center", fontsize=8, color=color)
    ax.set_yticks(range(len(df)), df["code"], fontsize=8)
    ax.set_xlabel("Position (1 = front)")
    ax.set_title(title or "Grid → finish: positions gained (green) / lost (red)")
    ax.invert_xaxis()
    ax.grid(axis="x", alpha=0.2)
    ax.invert_yaxis()
    _save(fig, path)


def plot_pit_strategy(targets: pd.DataFrame, path: Path, title: str | None = None) -> None:
    df = targets.copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rng = np.random.default_rng(7)
    jitter = rng.uniform(-0.12, 0.12, len(df))

    if title:
        fig.suptitle(title, fontsize=10)

    ax = axes[0]
    sub = df.dropna(subset=["valid_pit_stops", "pace_gap_pct"])
    ax.scatter(sub["valid_pit_stops"] + jitter[:len(sub)], sub["pace_gap_pct"],
               s=55, c=[_team_color(t) for t in sub["team_id"]], edgecolor="#222")
    for _, r in sub.iterrows():
        ax.annotate(r["code"], (r["valid_pit_stops"], r["pace_gap_pct"]),
                    xytext=(4, 3), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Valid pit stops")
    ax.set_ylabel("Clean-pace gap to race median (%)")
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    ax.set_title("More stops vs green pace")
    ax.grid(alpha=0.2)

    ax = axes[1]
    sub = df.dropna(subset=["valid_pit_stops", "finish_position"])
    ax.scatter(sub["valid_pit_stops"] + jitter[:len(sub)], sub["finish_position"],
               s=55, c=[_team_color(t) for t in sub["team_id"]], edgecolor="#222")
    for _, r in sub.iterrows():
        ax.annotate(r["code"], (r["valid_pit_stops"], r["finish_position"]),
                    xytext=(4, 3), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Valid pit stops")
    ax.set_ylabel("Finish position")
    ax.invert_yaxis()
    ax.set_title("More stops vs finish")
    ax.grid(alpha=0.2)
    _save(fig, path)


def plot_correlations(targets: pd.DataFrame, corr: pd.DataFrame, path: Path,
                      title: str | None = None) -> None:
    cols = ["grid_position", "finish_position", "positions_gained",
            "pace_gap_pct", "non_sc_mean_lap_s", "race_time_s", "valid_pit_stops"]
    present = [c for c in cols if c in targets.columns]
    matrix = targets[present].corr(method="spearman")
    nmat = pd.DataFrame(index=present, columns=present, dtype=int)
    for a in present:
        for b in present:
            nmat.loc[a, b] = int(targets[[a, b]].dropna().shape[0])
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    im = ax.imshow(matrix.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(present)), present, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(present)), present, fontsize=8)
    for i in range(len(present)):
        for j in range(len(present)):
            v = matrix.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.2f}\nn={nmat.iat[i, j]}", ha="center", va="center",
                        fontsize=6.8, color="white" if abs(v) > 0.55 else "#111111")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ")
    ax.set_title(title or "Target correlation matrix (pairwise n varies)")
    _save(fig, path)


def _event_label(targets: pd.DataFrame) -> str:
    if targets.empty:
        return "Race"
    season = int(targets["season"].iloc[0])
    round_no = int(targets["round"].iloc[0])
    name = str(targets["event_name"].iloc[0]) if "event_name" in targets else "Race"
    return f"{season} R{round_no} {name}"


def write_eda(bundle: TargetBundle, out_dir: Path) -> dict[str, Any]:
    tables = out_dir / "tables"
    figs = out_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    bundle.targets.to_csv(tables / "race_targets.csv", index=False)
    bundle.pace.to_csv(tables / "race_pace_green.csv", index=False)
    bundle.results.to_csv(tables / "race_results.csv", index=False)
    bundle.pits.to_csv(tables / "pit_summary.csv", index=False)
    bundle.pit_detail.to_csv(tables / "pit_stops_detail.csv", index=False)
    corr = pd.DataFrame(bundle.stats["correlations"])
    corr.to_csv(tables / "correlations.csv", index=False)

    label = _event_label(bundle.targets)
    plot_pace_strip(bundle.clean, figs / "race_pace_strip.png",
                    title=f"{label}: clean race pace (pit/SC/red excluded)")
    pace_rho = next((c["rho"] for c in bundle.stats["correlations"]
                     if c["target_a"] == "pace_gap_pct" and c["target_b"] == "finish_position"), None)
    plot_pace_vs_finish(bundle.targets, figs / "pace_vs_finish.png", pace_rho,
                        title=f"{label}: clean-pace rank vs finish")
    plot_grid_finish(bundle.targets, figs / "grid_finish_delta.png",
                     title=f"{label}: grid → finish (green gained / red lost)")
    plot_pit_strategy(bundle.targets, figs / "pit_strategy.png",
                      title=f"{label}: pit stops vs pace and finish")
    plot_correlations(bundle.targets, corr, figs / "correlation_heatmap.png",
                      title=f"{label}: target correlations (pairwise n varies)")

    stats = bundle.stats
    top_pace = bundle.targets.dropna(subset=["pace_gap_pct"]).sort_values("pace_gap_pct").head(8)
    results_tbl = bundle.targets.sort_values("finish_position")[
        ["code", "team_name", "start_position", "finish_position", "positions_gained",
         "status", "race_time_s", "pace_gap_pct", "non_sc_mean_lap_s", "valid_pit_stops"]
    ]
    dnf = bundle.targets[bundle.targets["is_dnf"]][["code", "start_position", "finish_position", "status"]]
    dns = bundle.targets[bundle.targets["is_dns"]][["code", "start_position", "finish_position", "status"]]
    pit_tbl = bundle.targets.sort_values("valid_pit_stops", ascending=False)[
        ["code", "pit_stops", "valid_pit_stops", "pit_stationary_s", "pit_stop_median_s",
         "pit_outlier_stops"]
    ]

    def _corr(a: str, b: str):
        row = corr[(corr.target_a == a) & (corr.target_b == b)]
        return None if row.empty or pd.isna(row.iloc[0]["rho"]) else float(row.iloc[0]["rho"])

    fast_txt = ", ".join(x["code"] for x in stats["fastest_pace"][:3])
    gain_txt = ", ".join(f"{x['code']} ({x['positions_gained']:+.0f})" for x in stats["biggest_gains"][:3])
    loss_txt = ", ".join(f"{x['code']} ({x['positions_gained']:+.0f})" for x in stats["biggest_losses"][:3])
    grid_finish = _corr("grid_position", "finish_position")
    pace_finish = _corr("pace_gap_pct", "finish_position")
    pace_time = _corr("pace_gap_pct", "race_time_s")
    stops_pace = _corr("valid_pit_stops", "pace_gap_pct")
    stops_finish = _corr("valid_pit_stops", "finish_position")

    def _rho_text(label: str, value: float | None) -> str:
        return f"- {label} = **{value:.3f}**" if value is not None else f"- {label} = n/a"

    lines = [
        f"# Race pace and finishing position at the {label}",
        "",
        f"There were {stats['drivers']} entries and {stats['classified']} classified finishes. "
        f"The pace table includes {stats['with_pace']} drivers and "
        f"{stats['clean_laps']} of the {stats['raw_laps']} recorded race laps.",
        "",
        "## Who set the quickest laps?",
        "",
        "I ranked drivers by their median lap after filtering out the start, pit stops, "
        "laps with caution messages, and unusually slow laps.",
        "",
        _md_table(top_pace, ["code", "team_name", "pace_gap_pct", "median_lap_s",
                             "clean_laps", "pace_rank"]),
        "",
        "![Lap times by driver](figures/race_pace_strip.png)",
        "",
        "## Who gained places?",
        "",
        _md_table(results_tbl, ["code", "team_name", "start_position", "finish_position",
                                "positions_gained", "status", "race_time_s",
                                "pace_gap_pct", "non_sc_mean_lap_s", "valid_pit_stops"]),
        "",
        "![Pace rank and finishing position](figures/pace_vs_finish.png)",
        "",
        "![Changes from the starting grid](figures/grid_finish_delta.png)",
        "",
        f"The three quickest drivers by median lap were {fast_txt}.",
        f"The biggest gains from the grid were {gain_txt}. The biggest losses were {loss_txt}.",
        "",
        "Drivers marked as retired (DNF) were " + (", ".join(dnf["code"]) or "none") + ".",
        "Drivers who did not start (DNS) were " + (", ".join(dns["code"]) or "none") + ".",
        "",
        "## Pit stops",
        "",
        f"I kept {stats['valid_pit_stops']} of {stats['pit_stops']} recorded stops with a duration "
        "between 1 and 120 seconds. The source gives one duration for each stop.",
        "",
        _md_table(pit_tbl, ["code", "pit_stops", "valid_pit_stops", "pit_stationary_s",
                            "pit_stop_median_s", "pit_outlier_stops"]),
        "",
        "![Pit stops, race pace and finish](figures/pit_strategy.png)",
        "",
        "## How closely did the rankings agree?",
        "",
        "Spearman's rank correlation is 1 when two rankings put everyone in the same order. "
        "The n column counts the drivers with both measurements.",
        "",
        _rho_text("Starting position and finish", grid_finish),
        _rho_text("Race pace and finish", pace_finish),
        _rho_text("Race pace and total race time", pace_time),
        _rho_text("Number of stops and race pace", stops_pace),
        _rho_text("Number of stops and finish", stops_finish),
        "",
        "![Correlations for this race](figures/correlation_heatmap.png)",
        "",
        _md_table(corr, ["target_a", "target_b", "n", "rho", "p"]),
        "",
        f"Only {stats['with_official_total_time']} drivers had a full race time on the winner's lap. "
        "Traffic, fuel load, and tyre age can all affect the pace estimates. This comparison covers one race.",
    ]
    report = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    LOG.info("EDA report: %s", out_dir / "report.md")
    return {"report": str(out_dir / "report.md"), "figures": [str(p) for p in figs.glob("*.png")]}
