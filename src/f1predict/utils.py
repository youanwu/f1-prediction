"""Small, dependency-light helpers shared by every pipeline stage."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

LOG = logging.getLogger("f1predict")


def utcnow() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def utcnow_iso() -> str:
    """Return the current UTC time as an ISO-8601 string (seconds precision)."""
    return utcnow().replace(microsecond=0).isoformat()


def setup_logging(verbose: bool = False) -> None:
    """Configure the package logger once; never install library-wide handlers."""
    level = logging.DEBUG if verbose else logging.INFO
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
    root = logging.getLogger("f1predict")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    # FastF1 is extremely chatty at INFO; our pipeline logs its own progress.
    logging.getLogger("fastf1").setLevel(logging.ERROR)


def slugify(value: str) -> str:
    """ASCII lowercase slug, e.g. ``São Paulo Grand Prix`` -> ``sao-paulo-grand-prix``."""
    value = unicodedata.normalize("NFKD", str(value))
    value = value.encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return re.sub(r"-{2,}", "-", value)


def parse_rounds(spec: str | int | Iterable[int] | None) -> list[int] | None:
    """Parse ``"1-5,7,10-12"`` or ``[1, 2]`` into a sorted list of round numbers."""
    if spec is None:
        return None
    if isinstance(spec, int):
        return [spec]
    if not isinstance(spec, str):
        return sorted({int(x) for x in spec})
    out: set[int] = set()
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start, end = (int(x) for x in chunk.split("-", 1))
            if end < start:
                raise ValueError(f"Invalid round range: {chunk!r}")
            out.update(range(start, end + 1))
        else:
            out.add(int(chunk))
    return sorted(out)


def td_seconds(value: Any) -> float | None:
    """Convert a timedelta / Timedelta / numeric to seconds; NaT -> None."""
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        if isinstance(value, float) and np.isnan(value):
            return None
        return float(value)
    if isinstance(value, pd.Timedelta):
        return None if pd.isna(value) else value.total_seconds()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, datetime):
        return None
    if pd.isna(value):
        return None
    return None


def format_seconds(seconds: float | None, *, signed: bool = False) -> str | None:
    """Format seconds as ``M:SS.mmm`` (or ``+S.mmm`` when signed)."""
    if seconds is None or (isinstance(seconds, float) and np.isnan(seconds)):
        return None
    if signed:
        return f"+{seconds:.3f}"
    minutes, rem = divmod(float(seconds), 60.0)
    if minutes >= 60:
        hours, minutes = divmod(int(minutes), 60)
        return f"{hours}:{minutes:02d}:{rem:06.3f}"
    return f"{int(minutes)}:{rem:06.3f}"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(obj: Any) -> str:
    """Deterministic JSON used for config hashing and manifests."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_write_json(path: Path, obj: Any, *, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(obj, indent=indent, ensure_ascii=False, default=str) + "\n")


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def today_utc() -> date:
    return utcnow().date()
