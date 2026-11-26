"""CLI-facing race-target pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

from ..catalog import connect
from ..config import Config
from .eda import write_eda
from .race import build_bundle

LOG = logging.getLogger("f1predict.targets")


def build_race_targets(
    config: Config,
    *,
    round_no: int = 1,
    out_dir: Path | None = None,
) -> dict:
    out_dir = out_dir or (config.paths.reports / "targets" / f"r{round_no:02d}")
    out_dir.mkdir(parents=True, exist_ok=True)
    con = connect(config)
    try:
        bundle = build_bundle(con, season=config.season, round_no=round_no)
    finally:
        con.close()
    info = write_eda(bundle, out_dir)
    LOG.info("Race target output: %s", out_dir)
    return {"output_dir": str(out_dir), "stats": bundle.stats, **info}
