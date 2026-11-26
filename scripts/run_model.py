#!/usr/bin/env python3
"""Run the training-only model studies.

  python scripts/run_model.py --study pace
  python scripts/run_model.py --study linear
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

from f1predict.config import Config  # noqa: E402
from f1predict.models.linear_training import run_training_study  # noqa: E402
from f1predict.models.pace_finish import run_pace_finish_study  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--study", choices=["pace", "linear"], default="pace")
    args = parser.parse_args()
    cfg = Config.load(ROOT / "configs" / "data.yaml", season=args.season, root=ROOT)
    if args.study == "pace":
        info = run_pace_finish_study(cfg, out_dir=ROOT / "results" / "pace_finish")
        print("Pace LORO MAE:", round(info["pace_metrics"]["mae"], 3))
        for row in info["finish_models"]:
            print(row["model"], round(row["mae"], 3))
    else:
        info = run_training_study(cfg, out_dir=ROOT / "results" / "linear_training")
        print("Selected:", info["selected_features"])
        print("LORO MAE:", round(info["selected_metrics"]["mae"], 3))


if __name__ == "__main__":
    main()
