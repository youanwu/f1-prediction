#!/usr/bin/env python3
"""Download raw FastF1 session tables as CSV.

This is a small data-acquisition example for the public app. The processed
CSV snapshot used by the notebooks is already included under data/csv/.

Examples:
  python scripts/fetch_data.py --rounds 1-3
  python scripts/fetch_data.py --rounds 1-21 --sessions R Q
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ROOT  # noqa: E402


def parse_rounds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--rounds", default="1-21")
    parser.add_argument("--sessions", nargs="+", default=["R", "Q"])
    args = parser.parse_args()

    import fastf1

    cache = ROOT / "data" / "raw" / "fastf1_cache"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))

    out_dir = ROOT / "data" / "raw" / "fastf1"
    out_dir.mkdir(parents=True, exist_ok=True)

    for rnd in parse_rounds(args.rounds):
        for kind in args.sessions:
            try:
                session = fastf1.get_session(args.season, rnd, kind)
                session.load(laps=True, telemetry=False, weather=False, messages=False)
                stem = f"{args.season}-r{rnd:02d}-{kind.lower()}"
                session.results.to_csv(out_dir / f"{stem}-results.csv", index=False)
                session.laps.to_csv(out_dir / f"{stem}-laps.csv", index=False)
                print(f"wrote {stem}")
            except Exception as exc:
                print(f"skip R{rnd} {kind}: {exc}")


if __name__ == "__main__":
    main()
