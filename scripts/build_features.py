#!/usr/bin/env python3
"""Build the parameterized driver-race feature matrix."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

from f1predict.config import Config  # noqa: E402
from f1predict.features.build import build_feature_frame  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--rounds", default=None)
    args = parser.parse_args()
    cfg = Config.load(ROOT / "configs" / "data.yaml", season=args.season, rounds=args.rounds, root=ROOT)
    frame = build_feature_frame(cfg, rounds=cfg.rounds, params_path=ROOT / "configs" / "features.yaml")
    print(f"Feature matrix: {len(frame)} rows, {len(frame.columns)} columns")


if __name__ == "__main__":
    main()
