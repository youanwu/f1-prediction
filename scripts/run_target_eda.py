#!/usr/bin/env python3
"""Regenerate the R1 race-target EDA figures and tables."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

from f1predict.config import Config  # noqa: E402
from f1predict.targets.pipeline import build_race_targets  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--round", type=int, default=1)
    args = parser.parse_args()
    cfg = Config.load(ROOT / "configs" / "data.yaml", season=args.season, root=ROOT)
    out = ROOT / "results" / "targets" / f"r{args.round:02d}"
    info = build_race_targets(cfg, round_no=args.round, out_dir=out)
    print("Target EDA:", info["output_dir"])


if __name__ == "__main__":
    main()
