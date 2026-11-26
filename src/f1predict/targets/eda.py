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
        "# R1 2026 race target EDA",
        "",
        "这是**赛后 target 的 EDA**，不是赛前预测模型。目的是先确认 target 的定义、可用性和彼此关系。",
        "",
        "## 1. 数据与口径",
        "",
        f"- R1 Australian Grand Prix；drivers={stats['drivers']}，classified={stats['classified']}，"
        f"DNF={stats['dnf']}，DNS={stats['dns']}。",
        f"- Clean race laps={stats['clean_laps']} / raw race laps={stats['raw_laps']}；"
        f"有 clean pace 的车手={stats['with_pace']}。",
        f"- non-SC laps={stats['non_sc_laps']}（保留进站圈，仅剔除 SC/VSC/红旗重叠圈）。",
        f"- 有官方 total race time 的车手={stats['with_official_total_time']}（仅 lead-lap；"
        "lapped 车手没有可比的官方总时间）。",
        f"- Pit stops={stats['pit_stops']}，valid={stats['valid_pit_stops']}，"
        f"outliers (>120s)={stats['pit_outliers']}。",
        "",
        "**Target 定义：**",
        "",
        "- `race_pace_green`：排除第 1 圈、pit-in/out、黄旗/SC/VSC/红旗圈、107% 异常圈后的 median race lap time。",
        "- `race_time_total`：官方 total race time，仅 lead-lap 可用；lapped 不伪造总时间。",
        "- `non_sc_mean_lap_s`：只排除 SC/VSC/红旗圈，**保留进站圈**；用于对照项 2，不是 pure pace，也不是官方总时间。",
        "- `race_finish`：官方 finish position；DNF/DNS 单独标记。",
        "- `race_delta = grid - finish`：正数表示赚位置；只对 classified 且 grid>0 计算。",
        "",
        "## 2. 关键统计量",
        "",
        _rho_text("Spearman(grid, finish)", grid_finish),
        _rho_text("Spearman(clean pace, finish)", pace_finish),
        _rho_text("Spearman(clean pace, total time)", pace_time),
        _rho_text("Spearman(non-SC mean lap, finish)", _corr("non_sc_mean_lap_s", "finish_position")),
        _rho_text("Spearman(non-SC mean lap, total time)", _corr("non_sc_mean_lap_s", "race_time_s")),
        _rho_text("Spearman(valid stops, clean pace)", stops_pace),
        _rho_text("Spearman(valid stops, finish)", stops_finish),
        "",
        "## 3. Clean race pace",
        "",
        _md_table(top_pace, ["code", "team_name", "pace_gap_pct", "median_lap_s",
                             "clean_laps", "pace_rank"]),
        "",
        "![Race pace strip](figures/race_pace_strip.png)",
        "",
        "## 4. Finish / grid / delta",
        "",
        _md_table(results_tbl, ["code", "team_name", "start_position", "finish_position",
                                "positions_gained", "status", "race_time_s",
                                "pace_gap_pct", "non_sc_mean_lap_s", "valid_pit_stops"]),
        "",
        "![Pace vs finish](figures/pace_vs_finish.png)",
        "",
        "![Grid to finish](figures/grid_finish_delta.png)",
        "",
        "DNF: " + (", ".join(dnf["code"].tolist()) if not dnf.empty else "none") + "  ",
        "DNS: " + (", ".join(dns["code"].tolist()) if not dns.empty else "none"),
        "",
        "## 5. Pit stops 与 pace",
        "",
        "`duration_s` 目前是停站时长（stationary），**不包含 pit lane transit**；>120s 的停站视为 outlier，"
        "不进入 `pit_stationary_s`。",
        "",
        _md_table(pit_tbl, ["code", "pit_stops", "valid_pit_stops", "pit_stationary_s",
                            "pit_stop_median_s", "pit_outlier_stops"]),
        "",
        "![Pit strategy](figures/pit_strategy.png)",
        "",
        "## 6. 相关性矩阵",
        "",
        "![Correlation heatmap](figures/correlation_heatmap.png)",
        "",
        _md_table(corr, ["target_a", "target_b", "n", "rho", "p"]),
        "",
        "## 7. 初步观察",
        "",
        f"- 最快 clean pace：{fast_txt}。",
        f"- 最大赚位置：{gain_txt}。",
        f"- 最大丢位置：{loss_txt}。",
        f"- grid 与 positions_gained 的 Spearman = **{_corr('grid_position', 'positions_gained'):.3f}**"
        if _corr("grid_position", "positions_gained") is not None else "- grid 与 positions_gained = n/a",
        "- 后排车手有更大的 delta 上限，所以 raw positions_gained 不能直接跨 grid 比较。",
        "- R1 的 clean pace 与 finish 的 Spearman 很高，但两者共享同一场比赛的交通、策略、SC；"
        "这是描述性关系，不是因果或样本外预测证据。",
        "- grid 与 finish 也显著相关：正赛名次不只由 pure pace 决定，发车位置/策略同样重要。",
        "- 更多停站与更差 finish 相关，但停站是策略/交通/车损的结果，不能直接解释为因果。",
        "- `non_sc_mean_lap_s` 保留进站圈，停站多的车手会被系统性拉慢；它是“含进站代价的对照”，不是 pure pace。",
        "- total time 只有 lead-lap 可用，因此任何涉及 total time 的相关性样本都很小，必须谨慎。",
        "- clean pace 仍然混入 traffic、fuel load、tyre age、compound 和 team order；这是 target 本身的限制。",
        "",
        "## 8. 限制",
        "",
        "- 只有 R1 一站，所有相关性都只是描述性，不是泛化证据。",
        "- `duration_s` 只是停站时长，不是完整 pit loss；无法从现有字段精确计算 pit lane transit。",
        "- 没有公开 fuel load；clean pace 未做 fuel correction。",
        "- Lapped 车手没有官方 total time；total time 相关性只覆盖 lead-lap。",
        "- DNF/DNS 不能进入 finish/delta 的连续变量；应单独做分类/生存分析。",
        "- 未剔除 traffic/dirty air；clean pace 仍受车流影响。",
        "",
    ]
    report = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    LOG.info("EDA report: %s", out_dir / "report.md")
    return {"report": str(out_dir / "report.md"), "figures": [str(p) for p in figs.glob("*.png")]}
