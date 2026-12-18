#!/usr/bin/env python3
"""Run a walk-forward check: only earlier rounds train each test round."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

from f1predict.config import Config  # noqa: E402
from f1predict.models.walk_forward import run_walk_forward  # noqa: E402


def main() -> None:
    cfg = Config.load(ROOT / "configs" / "data.yaml", season=2026, root=ROOT)
    info = run_walk_forward(cfg, out_dir=ROOT / "results" / "walk_forward", check_practice=True)
    print("Race pace for all drivers with timed laps")
    for name, scores in info["pace_study"].items():
        print(f"  {name}: MAE {scores['mae']:.4f} (n={scores['n']})")
    print("Separate comparison for the finish models")
    for row in info["metrics"]:
        print(f"  {row['model']}: MAE {row['mae']:.3f} (n={row['n']})")


if __name__ == "__main__":
    main()
