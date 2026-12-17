"""Feature-by-feature EDA with outlier case studies and a final correlation matrix.

The report is generated from the feature matrix, so the numbers and case studies
stay in sync with the feature builder. Each feature gets its own chapter; the
feature-to-feature correlation analysis is deliberately last.
"""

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
from scipy.stats import spearmanr  # noqa: E402

from ..config import Config
from .catalog import feature_catalog, feature_table

LOG = logging.getLogger("f1predict.features")

TARGETS = ["finish_position", "race_pace_gap_pct", "positions_gained", "podium", "dnf"]
TARGET_LABELS = {
    "finish_position": "finish position (lower better)",
    "race_pace_gap_pct": "race clean gap to median, % (lower better)",
    "positions_gained": "positions gained (higher better)",
    "podium": "podium (0/1)",
    "dnf": "DNF (0/1)",
}
CASE_HINTS = {
    "grid_position": "Often a penalty, a pit-lane start, or a qualifying problem; check the official grid before treating it as pace.",
    "quali_pace": "Raw seconds mix circuit lengths; use quali_gap_pct or quali_rank for cross-round comparisons. A wet/dry split or red flag can still create a large gap.",
    "quali_gap_pct": "A wet/dry split, red flag, traffic, or a damaged lap can create a large normalized gap; compare the session conditions.",
    "teammate_quali_gap": "A teammate crash, DNQ, or a single wet lap can make this gap huge; it is not necessarily a car-performance gap.",
    "pit_crew_median": "This is a rolling team median; one slow stop can move it. Check the raw stops before calling it a crew problem.",
    "pit_outlier_rate": "One long stop can dominate a small team sample; check whether it was a red-flag stop or a retirement.",
    "finish_grid_delta": "This chapter plots the rolling feature, not this race's raw delta; raw delta is bounded by the grid and is not a driver-skill measure.",
    "dnf_rate": "A single mechanical failure can dominate a small team sample; the feature is a rolling rate, not the cause of this race's result.",
    "team_avg_stops": "A wet race, a puncture, or a safety-car strategy can create extra stops.",
    "fp_longrun_pace": "A sprint weekend with only FP1, short stints, traffic, and different fuel/compound can produce a non-representative practice pace; R5 is such a cluster.",
    "teammate_race_pace_gap": "A retirement, a pit-stop problem, or a small sample can dominate the gap.",
    "driver_form": "A single DNF or a wet race can move the rolling average; check the underlying races.",
    "practice_race_gap": "A team's practice/race gap mixes fuel, tyres, traffic, track evolution and run plans; it also separates stronger and weaker teams, so it is not proof that a team is hiding pace.",
}


def _fmt(v: Any, nd: int = 3) -> str:
    if pd.isna(v):
        return ""
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.{nd}f}"
    return str(v)


def _md_table(df: pd.DataFrame, cols: list[str]) -> str:
    if df.empty:
        return "_No rows._\n"
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def _spearman(a, b) -> float:
    res = spearmanr(a, b).statistic
    arr = np.asarray(res, dtype=float).reshape(-1)
    return float(arr[0]) if arr.size else np.nan


def _robust_z(x: pd.Series) -> pd.Series:
    v = pd.to_numeric(x, errors="coerce")
    med = v.median()
    mad = (v - med).abs().median()
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale == 0:
        q1, q3 = v.quantile(0.25), v.quantile(0.75)
        scale = (q3 - q1) / 1.349
    if not np.isfinite(scale) or scale == 0:
        scale = v.std()
    if not np.isfinite(scale) or scale == 0:
        return pd.Series(np.nan, index=v.index)
    return (v - med) / scale


def _outlier_table(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    z = _robust_z(frame[name])
    rows = []
    for idx in frame.index[z.abs() >= 3.5]:
        r = frame.loc[idx]
        rows.append({
            "feature": name,
            "round": int(r["round"]),
            "code": r.get("code", ""),
            "team": r.get("team_id", ""),
            "value": float(r[name]) if pd.notna(r[name]) else np.nan,
            "robust_z": float(z.loc[idx]),
            "finish": r.get("finish_position", np.nan),
            "race_pace": r.get("race_pace_green", np.nan),
            "grid": r.get("grid_position", np.nan),
            "target_delta": r.get("positions_gained", np.nan),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.reindex(out["robust_z"].abs().sort_values(ascending=False).index).head(12)


def _case_text(r: pd.Series, feature: str, median: float, z: float) -> str:
    parts = [
        f"R{int(r['round'])} {r.get('code', '')} ({r.get('team_id', '')}) has "
        f"`{feature} = {_fmt(r[feature])}` versus a median of `{_fmt(median)}` "
        f"(robust z = {z:.1f})."
    ]
    if pd.notna(r.get("finish_position")):
        parts.append(f" It finished P{int(r['finish_position'])}.")
    if pd.notna(r.get("race_pace_green")):
        parts.append(f" Its clean race pace was {_fmt(r['race_pace_green'], 3)} s.")
    if pd.notna(r.get("grid_position")):
        parts.append(f" Its grid position was {int(r['grid_position'])}.")
    parts.append(f" {CASE_HINTS.get(feature, 'Check the race context before treating this as a performance signal.')}")
    return "".join(parts)


def _binned_median(ax, x: pd.Series, y: pd.Series, *, color: str = "#111111") -> None:
    """Overlay a 5-bin median line to make nonlinear patterns visible."""
    sub = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(sub) < 10:
        return
    try:
        bins = pd.qcut(sub["x"], q=5, duplicates="drop")
    except ValueError:
        return
    med = sub.groupby(bins, observed=True).agg(x=("x", "median"), y=("y", "median")).dropna()
    if len(med) >= 2:
        ax.plot(med["x"], med["y"], color=color, lw=1.5, marker="o", ms=4, label="binned median")


def _plot_feature(frame: pd.DataFrame, name: str, path: Path) -> None:
    """Four panels: distribution, vs finish, vs race pace gap, and DNF boxplot."""
    x = pd.to_numeric(frame[name], errors="coerce")
    valid = x.dropna()
    if valid.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
    ax = axes[0, 0]
    ax.hist(valid, bins=25, color="#4c78a8", edgecolor="white")
    ax.axvline(valid.median(), color="black", ls="--", lw=1, label="median")
    ax.set_title(f"{name}: distribution")
    ax.set_xlabel(name)
    ax.set_ylabel("rows")
    ax.legend(frameon=False, fontsize=8)

    # Target 1: finish position.
    ax = axes[0, 1]
    sub = frame.dropna(subset=[name, "finish_position"])
    if not sub.empty:
        ax.scatter(sub[name], sub["finish_position"], s=16, alpha=0.55, color="#4c78a8")
        _binned_median(ax, sub[name], sub["finish_position"])
        ax.invert_yaxis()
        ax.set_xlabel(name)
        ax.set_ylabel("finish position")
        ax.set_title(f"vs finish (n={len(sub)})")
        rho = _spearman(sub[name], sub["finish_position"])
        ax.text(0.03, 0.05, f"Spearman ρ={rho:.2f}", transform=ax.transAxes, fontsize=8)
    else:
        ax.text(0.1, 0.5, "No finish target rows", transform=ax.transAxes)

    # Target 2: race clean pace gap (continuous, better covered than raw seconds).
    ax = axes[1, 0]
    sub = frame.dropna(subset=[name, "race_pace_gap_pct"])
    if not sub.empty:
        ax.scatter(sub[name], sub["race_pace_gap_pct"], s=16, alpha=0.55, color="#f58518")
        _binned_median(ax, sub[name], sub["race_pace_gap_pct"])
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_xlabel(name)
        ax.set_ylabel("race pace gap to median (%)")
        ax.set_title(f"vs race pace gap (n={len(sub)})")
        rho = _spearman(sub[name], sub["race_pace_gap_pct"])
        ax.text(0.03, 0.05, f"Spearman ρ={rho:.2f}", transform=ax.transAxes, fontsize=8)
    else:
        ax.text(0.1, 0.5, "No race-pace target rows", transform=ax.transAxes)

    # Target 3: DNF is binary, so a boxplot is more appropriate than a scatter.
    ax = axes[1, 1]
    sub = frame.dropna(subset=[name, "dnf"])
    groups = [sub.loc[sub["dnf"] == 0, name].to_numpy(),
              sub.loc[sub["dnf"] == 1, name].to_numpy()]
    if len(groups[0]) and len(groups[1]):
        try:
            ax.boxplot(groups, tick_labels=["finished", "DNF"], widths=0.55)
        except TypeError:
            ax.boxplot(groups, labels=["finished", "DNF"], widths=0.55)
        ax.set_ylabel(name)
        ax.set_title("feature by DNF status")
    else:
        ax.text(0.1, 0.5, "DNF class missing", transform=ax.transAxes)

    for ax in axes.ravel():
        ax.grid(alpha=0.2)
    fig.suptitle(f"{name}: 2026 R1–R21 distribution and targets (n={len(valid)})", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

def _target_corr(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        if target not in frame.columns:
            continue
        sub = frame[[name, target]].dropna()
        if len(sub) < 3:
            rows.append({"feature": name, "target": target, "n": len(sub), "rho": np.nan})
            continue
        rows.append({"feature": name, "target": target, "n": len(sub), "rho": _spearman(sub[name], sub[target])})
    return pd.DataFrame(rows)


def _plot_ferrari_gaps(entries: pd.DataFrame, path: Path) -> None:
    """Plot Ferrari's post-race team medians beside the input known before each race."""
    by_round = entries.groupby("round")[["practice_race_gap_round", "practice_race_gap"]].median()
    fig, ax = plt.subplots(figsize=(7.2, 3.4), layout="constrained")
    ax.axhline(0, color="#666666", linewidth=1, linestyle="--")
    ax.scatter(by_round.index, by_round["practice_race_gap_round"], color="#b43e42",
               label="Measured that weekend", zorder=3)
    ax.plot(by_round.index, by_round["practice_race_gap"], color="#245f83", lw=2,
            label="Average from earlier races")
    ax.set(title="Ferrari's practice-to-race gap", xlabel="Race round",
           ylabel="Practice minus race pace\n(percentage points)", xticks=by_round.index[::2])
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _corr_matrix(frame: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    mat = pd.DataFrame(index=features, columns=features, dtype=float)
    nmat = pd.DataFrame(index=features, columns=features, dtype=int)
    for a in features:
        for b in features:
            sub = frame[[a, b]].dropna()
            nmat.loc[a, b] = len(sub)
            mat.loc[a, b] = _spearman(sub[a], sub[b]) if len(sub) >= 3 else np.nan
    return mat, nmat


def write_feature_eda(config: Config, *, out_dir: Path | None = None,
                      frame_path: Path | None = None) -> dict[str, Any]:
    frame_path = frame_path or (config.paths.root / "data" / "features" / "race_model_frame.csv")
    frame = pd.read_csv(frame_path)
    out_dir = out_dir or (config.paths.reports / "feature_eda")
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    catalog = feature_catalog()
    implemented = [n for n, s in catalog.items() if s.status == "implemented" and n in frame.columns]
    # Only numeric feature columns; target columns are excluded from the matrix.
    features = [n for n in implemented if pd.api.types.is_numeric_dtype(frame[n])]
    summary_rows, corr_rows, outlier_frames, chapters = [], [], [], []
    feature_table().to_csv(out_dir / "tables" / "feature_catalog.csv", index=False)

    # Missingness chart.
    miss = frame[features].isna().mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(miss.index[::-1], (100 * miss.values)[::-1], color="#4c78a8")
    ax.set_xlabel("% missing")
    ax.set_title("Feature missingness: 2026 R1–R21")
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "missingness.png", bbox_inches="tight")
    plt.close(fig)

    # Coverage by feature and by round. Coverage is the share of driver-race
    # rows where the feature is non-missing.
    rounds = sorted(int(r) for r in frame["round"].unique())
    coverage_by_round = pd.DataFrame(index=features, columns=rounds, dtype=float)
    coverage_rows = []
    for name in features:
        x = pd.to_numeric(frame[name], errors="coerce")
        valid = x.dropna()
        by_round = {
            int(r): float(frame.loc[frame["round"] == r, name].notna().mean())
            for r in rounds
        }
        for r, value in by_round.items():
            coverage_by_round.loc[name, r] = value
        present_rounds = [r for r, v in by_round.items() if v > 0]
        coverage_rows.append({
            "feature": name,
            "n": int(valid.size),
            "rows": int(len(frame)),
            "coverage_pct": 100.0 * valid.size / len(frame),
            "missing_pct": 100.0 * (1 - valid.size / len(frame)),
            "rounds_with_data": len(present_rounds),
            "rounds_total": len(rounds),
            "first_round": min(present_rounds) if present_rounds else None,
            "last_round": max(present_rounds) if present_rounds else None,
            "min_round_coverage_pct": 100.0 * min(by_round.values()),
            "max_round_coverage_pct": 100.0 * max(by_round.values()),
        })

    for i, name in enumerate(features, start=1):
        spec = catalog[name]
        x = pd.to_numeric(frame[name], errors="coerce")
        valid = x.dropna()
        cov = next(r for r in coverage_rows if r["feature"] == name)
        summary_rows.append({
            "feature": name,
            "level": spec.level,
            "availability": spec.availability,
            "n": int(valid.size),
            "coverage_pct": cov["coverage_pct"],
            "missing_pct": cov["missing_pct"],
            "rounds_with_data": cov["rounds_with_data"],
            "first_round": cov["first_round"],
            "last_round": cov["last_round"],
            "mean": valid.mean(),
            "median": valid.median(),
            "std": valid.std(),
            "min": valid.min(),
            "p05": valid.quantile(0.05),
            "p95": valid.quantile(0.95),
            "max": valid.max(),
        })
        tc = _target_corr(frame, name)
        corr_rows.append(tc)
        out = _outlier_table(frame, name)
        if not out.empty:
            outlier_frames.append(out)
        _plot_feature(frame, name, out_dir / "figures" / f"{i:02d}_{name}.png")

        med = float(valid.median()) if not valid.empty else np.nan
        cases = []
        for _, r in out.head(3).iterrows():
            cases.append(_case_text(frame.loc[(frame["round"] == r["round"]) & (frame["code"] == r["code"])].iloc[0], name, med, r["robust_z"]))

        chapter = [f"## {i}. `{name}`", ""]
        chapter += [f"**Level:** {spec.level}; **timing:** {spec.availability}; **status:** {spec.status}.", ""]
        chapter += [spec.description, ""]
        if name == "quali_pace":
            chapter += ["**Note:** raw qualifying seconds are not comparable across circuits; the "
                        "`quali_gap_pct` and `quali_rank` chapters are the cross-round measures.", ""]
        if name == "grid_position":
            chapter += ["**Contextual outliers (not global z):** R1 VER started P20 and R1 SAI started P21 "
                        "after penalties; a uniform grid distribution does not make them global z outliers. "
                        "Always inspect the penalty context, not only the robust z score.", ""]
        if name == "fp_longrun_pace":
            chapter += ["**Note:** A sprint weekend with only FP1 can give a less representative "
                        "practice sample. Short, slow stints are downweighted or dropped before scoring.", ""]
        if name == "practice_race_gap":
            chapter += ["A positive gap means the team looked slower relative to the field in practice. "
                        "A negative gap means it looked faster. Only earlier weekends go into the "
                        "average used for a prediction.", ""]
            if {"team_id", "practice_race_gap_round"}.issubset(frame):
                ferrari = frame[frame["team_id"] == "ferrari"]
                if not ferrari.empty:
                    _plot_ferrari_gaps(ferrari, out_dir / "figures/ferrari_practice_race_gap.png")
                    chapter += ["![Ferrari's gap by round](figures/ferrari_practice_race_gap.png)", ""]
        chapter += [
            f"**Coverage:** {cov['n']}/{cov['rows']} rows "
            f"({cov['coverage_pct']:.1f}%), {cov['rounds_with_data']}/{cov['rounds_total']} rounds "
            f"(first R{cov['first_round']}, last R{cov['last_round']}).",
            "",
        ]
        chapter += ["**Distribution summary**", "", _md_table(
            pd.DataFrame([summary_rows[-1]]),
            ["n", "coverage_pct", "missing_pct", "mean", "median", "std", "min", "p05", "p95", "max"],
        ), ""]
        chapter += ["**Relation to targets**", "", _md_table(tc, ["target", "n", "rho"]), ""]
        if out.empty:
            chapter += ["**Outliers:** none at |robust z| >= 3.5.", ""]
        else:
            chapter += ["**Outliers (|robust z| >= 3.5)**", "", _md_table(
                out, ["round", "code", "team", "value", "robust_z", "finish", "race_pace", "grid"]
            ), ""]
            chapter += ["**Case study**", ""]
            for c in cases:
                chapter += [f"- {c}"]
            chapter += [""]
        chapter += [
            "**Plots:** distribution; feature vs finish position; feature vs race pace gap; "
            "feature distribution by DNF status. The binned median line is descriptive, not causal.",
            "",
            f"![{name}](figures/{i:02d}_{name}.png)",
            "",
        ]
        chapters.append("\n".join(chapter))

    summary = pd.DataFrame(summary_rows)
    corr = pd.concat(corr_rows, ignore_index=True) if corr_rows else pd.DataFrame()
    outliers = pd.concat(outlier_frames, ignore_index=True) if outlier_frames else pd.DataFrame()
    summary.to_csv(out_dir / "tables" / "feature_summary.csv", index=False)
    corr.to_csv(out_dir / "tables" / "feature_target_correlations.csv", index=False)
    outliers.to_csv(out_dir / "tables" / "outliers.csv", index=False)

    # Feature-to-feature correlations are deliberately last.
    feat_for_corr = [f for f in features if frame[f].notna().sum() >= 3]
    mat, nmat = _corr_matrix(frame, feat_for_corr)
    mat.to_csv(out_dir / "tables" / "feature_correlations.csv")
    pairs = []
    for a_i, a in enumerate(feat_for_corr):
        for b in feat_for_corr[a_i + 1:]:
            pairs.append({"feature_a": a, "feature_b": b, "n": int(nmat.loc[a, b]), "rho": mat.loc[a, b]})
    pairs = pd.DataFrame(pairs).dropna(subset=["rho"]).sort_values("rho", key=lambda s: s.abs(), ascending=False)
    pairs.to_csv(out_dir / "tables" / "feature_correlation_pairs.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(mat.to_numpy(dtype=float), vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(feat_for_corr)), feat_for_corr, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(feat_for_corr)), feat_for_corr, fontsize=7)
    for i in range(len(feat_for_corr)):
        for j in range(len(feat_for_corr)):
            v = mat.iloc[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.2f}\nn={nmat.iloc[i, j]}", ha="center", va="center",
                        fontsize=5.5, color="white" if abs(v) > 0.55 else "#111111")
    fig.colorbar(im, ax=ax, shrink=0.75, label="Spearman ρ")
    ax.set_title("2026 R1–R21 feature correlations (pairwise n)")
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "feature_correlations.png", bbox_inches="tight")
    plt.close(fig)

    target_coverage = pd.DataFrame([
        {"target": t, "n": int(frame[t].notna().sum()),
         "coverage_pct": 100.0 * frame[t].notna().mean() if t in frame else 0.0}
        for t in TARGETS if t in frame.columns
    ])
    coverage_df = pd.DataFrame(coverage_rows)
    coverage_df.to_csv(out_dir / "tables" / "feature_coverage.csv", index=False)
    coverage_by_round.to_csv(out_dir / "tables" / "feature_coverage_by_round.csv")
    target_coverage.to_csv(out_dir / "tables" / "target_coverage.csv", index=False)

    # Coverage heatmap: feature x round.
    fig, ax = plt.subplots(figsize=(12, max(4, 0.32 * len(features))))
    im = ax.imshow(coverage_by_round.to_numpy(dtype=float), aspect="auto", vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(rounds)), rounds, fontsize=7)
    ax.set_yticks(range(len(features)), features, fontsize=7)
    ax.set_xlabel("Round")
    ax.set_title("2026 R1–R21 feature coverage by round (% non-missing)")
    fig.colorbar(im, ax=ax, shrink=0.7, label="coverage")
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "feature_coverage.png", bbox_inches="tight")
    plt.close(fig)

    header = [
        "# Feature EDA",
        "",
        "This report is generated from `data/features/race_model_frame.csv`. "
        "Each implemented feature has its own chapter; the feature-to-feature correlation "
        "analysis is at the end.",
        "",
        "## Data snapshot",
        "",
        f"- rows: {len(frame)} driver-races",
        f"- rounds: {sorted(frame['round'].unique().tolist())}",
        f"- features included: {', '.join(f'`{f}`' for f in features)}",
        f"- targets: {', '.join(f'`{t}`' for t in TARGETS if t in frame.columns)}",
        "",
        "Outliers use a robust z-score: `|x - median| / (1.4826 * MAD)`, flagged at 3.5. "
        f"With {len(frame)} rows and {frame['round'].nunique()} rounds, a 3.5 cutoff finds only "
        "the most extreme rows, not every unusual race.",
        "",
        "## 0. Data coverage",
        "",
        "Coverage = share of driver-race rows where the feature is non-missing. "
        "Historical rolling features are naturally missing in the first rounds.",
        "",
        _md_table(coverage_df, ["feature", "n", "rows", "coverage_pct", "rounds_with_data",
                                "first_round", "last_round", "min_round_coverage_pct"]),
        "",
        "**Target coverage**",
        "",
        _md_table(target_coverage, ["target", "n", "coverage_pct"]),
        "",
        "![Feature coverage](figures/feature_coverage.png)",
        "",
    ]
    tail = [
        "## Which inputs tell a similar story?",
        "",
        "A value close to 1 means the two inputs usually rank drivers in the same order.",
        "",
        "![Feature correlations](figures/feature_correlations.png)",
        "",
        "### Strongest pairs",
        "",
        _md_table(pairs.head(15), ["feature_a", "feature_b", "n", "rho"]),
        "",
        "Qualifying rank and grid position are closely related because qualifying helps set the grid. "
        "Penalties can change where a driver starts.",
        "",
        "## Reading the tables",
        "",
        "- A driver needs enough earlier races to have a recent average.",
        "- Each correlation uses only entries with both values. The n column gives the count.",
        "- The pit-stop input uses the team's recorded stop durations from earlier races.",
    ]
    report = "\n".join(header + chapters + tail) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "stats.json").write_text(
        json.dumps({
            "rows": int(len(frame)),
            "features": features,
            "summary": summary.to_dict("records"),
            "coverage": coverage_df.to_dict("records"),
            "target_coverage": target_coverage.to_dict("records"),
            "target_correlations": corr.to_dict("records"),
            "n_outliers": int(len(outliers)),
            "top_correlations": pairs.head(15).to_dict("records"),
        }, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    LOG.info("Feature EDA: %s", out_dir / "report.md")
    return {"report": str(out_dir / "report.md"), "outliers": int(len(outliers)),
            "features": len(features), "correlations": len(pairs)}
