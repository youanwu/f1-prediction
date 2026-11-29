"""Race targets loaded from the CSV snapshot.

The public app keeps only CSV files. The analysis reads saved CSV targets directly.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..research.types import CleanResult

LOG = logging.getLogger("f1predict.targets")


@dataclass
class TargetBundle:
    clean: CleanResult
    pace: pd.DataFrame
    results: pd.DataFrame
    pits: pd.DataFrame
    pit_detail: pd.DataFrame
    targets: pd.DataFrame
    stats: dict[str, Any]


def _target_dir(config: Any, round_no: int) -> Path:
    return config.paths.root / "data" / "csv" / "targets" / f"r{round_no:02d}"


def derive_finish_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Pure finish/delta derivation, separated for testing."""
    df = df.copy()
    df["official_position"] = df["position"]
    df["finish_position"] = df["position"].where(df["is_classified"])
    df["start_position"] = df["grid_position"].where(df["grid_position"] > 0)
    df["positions_gained"] = np.where(
        df["is_classified"] & df["start_position"].notna() & df["finish_position"].notna(),
        df["start_position"] - df["finish_position"],
        np.nan,
    )
    df["delta_finish_minus_grid"] = -df["positions_gained"]
    df["time_available"] = df["race_time_s"].notna()
    return df


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV target file: {path}")
    return pd.read_csv(path)


def build_bundle(config: Any, *, season: int, round_no: int) -> TargetBundle:
    """Load precomputed race targets from CSV."""
    folder = _target_dir(config, round_no)
    targets = _read(folder / "race_targets.csv")
    pace = _read(folder / "race_pace_green.csv")
    results = _read(folder / "race_results.csv")
    pits = _read(folder / "pit_summary.csv")
    pit_detail = _read(folder / "pit_stops_detail.csv")
    clean_laps = _read(folder / "clean_laps.csv")
    metadata = json.loads((folder / "clean_metadata.json").read_text(encoding="utf-8"))

    if "event_name" not in targets.columns:
        targets["event_name"] = "Race"
    targets = derive_finish_columns(targets)
    clean = CleanResult(
        clean_laps=clean_laps,
        stint_summary=pd.DataFrame(),
        diagnostics=pd.DataFrame(),
        metadata=metadata,
    )
    stats = compute_stats(targets, clean, pits, pit_detail)
    return TargetBundle(
        clean=clean, pace=pace, results=results, pits=pits,
        pit_detail=pit_detail, targets=targets, stats=stats,
    )


def _spearman(df: pd.DataFrame, a: str, b: str) -> dict[str, Any]:
    from scipy.stats import spearmanr

    sub = df[[a, b]].dropna()
    if len(sub) < 3:
        return {"target_a": a, "target_b": b, "n": int(len(sub)), "rho": None, "p": None}
    res = spearmanr(sub[a], sub[b])
    return {
        "target_a": a,
        "target_b": b,
        "n": int(len(sub)),
        "rho": float(res.statistic),
        "p": float(res.pvalue),
    }


def compute_stats(
    targets: pd.DataFrame,
    clean: CleanResult,
    pits: pd.DataFrame,
    pit_detail: pd.DataFrame,
) -> dict[str, Any]:
    corr_pairs = [
        ("grid_position", "finish_position"),
        ("pace_gap_pct", "finish_position"),
        ("pace_gap_pct", "race_time_s"),
        ("non_sc_mean_lap_s", "finish_position"),
        ("non_sc_mean_lap_s", "race_time_s"),
        ("non_sc_mean_lap_s", "pace_gap_pct"),
        ("valid_pit_stops", "pace_gap_pct"),
        ("valid_pit_stops", "finish_position"),
        ("positions_gained", "pace_gap_pct"),
        ("grid_position", "positions_gained"),
    ]
    corr_pairs = [(a, b) for a, b in corr_pairs if a in targets.columns and b in targets.columns]
    corr = pd.DataFrame([_spearman(targets, a, b) for a, b in corr_pairs])

    pace = targets.dropna(subset=["pace_gap_pct"]).sort_values("pace_gap_pct")
    gains = targets[targets["positions_gained"].gt(0)].sort_values("positions_gained", ascending=False)
    losses = targets[targets["positions_gained"].lt(0)].sort_values("positions_gained")
    return {
        "drivers": int(len(targets)),
        "classified": int(targets["is_classified"].sum()),
        "dnf": int(targets["is_dnf"].sum()),
        "dns": int(targets["is_dns"].sum()),
        "with_pace": int(targets["pace_available"].sum()),
        "with_official_total_time": int(targets["time_available"].sum()),
        "non_sc_laps": int(targets["non_sc_laps"].fillna(0).sum()) if "non_sc_laps" in targets else 0,
        "clean_laps": int(len(clean.clean_laps)),
        "raw_laps": int(clean.metadata.get("raw_laps", 0)),
        "pit_stops": int(len(pit_detail)),
        "valid_pit_stops": int(pit_detail["valid"].sum()) if not pit_detail.empty else 0,
        "pit_outliers": int(pit_detail["outlier"].sum()) if not pit_detail.empty else 0,
        "fastest_pace": pace.head(5)[["code", "pace_gap_pct", "median_lap_s", "clean_laps"]].to_dict("records"),
        "biggest_gains": gains.head(5)[["code", "start_position", "finish_position", "positions_gained"]].to_dict("records"),
        "biggest_losses": losses.head(5)[["code", "start_position", "finish_position", "positions_gained"]].to_dict("records"),
        "correlations": corr.to_dict("records"),
    }
