#!/usr/bin/env python3
"""Generate the feature-by-feature EDA report and figures."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

from f1predict.config import Config  # noqa: E402
from f1predict.features.eda import write_feature_eda  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cfg = Config.load(ROOT / "configs" / "data.yaml", season=args.season, root=ROOT)
    out = Path(args.out) if args.out else ROOT / "results" / "feature_eda"
    info = write_feature_eda(cfg, out_dir=out)
    print("EDA report:", info["report"])


if __name__ == "__main__":
    main()
