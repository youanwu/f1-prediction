#!/usr/bin/env python3
"""Download/refresh the F1 data snapshot.

Examples:
  python scripts/fetch_data.py --rounds 1-21
  python scripts/fetch_data.py --rounds 1-21 --enrich
  python scripts/fetch_data.py --force

Jolpica/FastF1 supplies results, race/qualifying laps, and pit stops.
OpenF1 enrichment is optional and supplies practice laps, tyres, stints,
weather, and race control. OpenF1 pacing and cache are configured in
configs/data.yaml.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402

from f1predict.build import build  # noqa: E402
from f1predict.catalog import build_catalog  # noqa: E402
from f1predict.config import Config  # noqa: E402
from f1predict.enrich import enrich_openf1  # noqa: E402
from f1predict.ingest import ingest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--rounds", default=None, help='e.g. "1-21"')
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--enrich", action="store_true", help="also fetch OpenF1 practice/tyre/weather data")
    args = parser.parse_args()

    cfg = Config.load(ROOT / "configs" / "data.yaml", season=args.season, rounds=args.rounds, root=ROOT)
    print("Fetching core F1 data ...")
    state = ingest(cfg, force=args.force)
    print("Core rows:", {k: v for k, v in state.get("rounds", {}).items() if v.get("status") != "ok"} or "all ok")
    build(cfg)
    if args.enrich:
        print("Fetching OpenF1 enrichment ...")
        enrich_openf1(cfg, rounds=cfg.rounds)
        build(cfg)
    build_catalog(cfg)
    print("Data ready under:", ROOT / "data")


if __name__ == "__main__":
    main()
