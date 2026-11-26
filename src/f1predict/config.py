"""Typed access to ``configs/data.yaml`` and the project's data paths."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .utils import canonical_json

DEFAULT_CONFIG = Path("configs/data.yaml")


@dataclass(frozen=True)
class Paths:
    root: Path
    raw: Path
    interim: Path
    processed: Path
    catalog: Path
    csv: Path
    state: Path
    reports: Path
    logs: Path

    @classmethod
    def from_root(cls, root: Path, spec: dict[str, str]) -> "Paths":
        def resolve(key: str) -> Path:
            value = Path(spec[key])
            return value if value.is_absolute() else (root / value).resolve()

        return cls(
            root=root.resolve(),
            raw=resolve("raw"),
            interim=resolve("interim"),
            processed=resolve("processed"),
            catalog=resolve("catalog"),
            csv=resolve("csv"),
            state=resolve("state"),
            reports=resolve("reports"),
            logs=resolve("logs"),
        )

    def ensure(self) -> None:
        for path in (
            self.raw,
            self.interim,
            self.processed,
            self.catalog,
            self.csv,
            self.state,
            self.reports,
            self.logs,
        ):
            path.mkdir(parents=True, exist_ok=True)
        (self.raw / "fastf1_cache").mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class OpenF1Config:
    enabled: bool = False
    base_url: str = "https://api.openf1.org/v1"
    request_interval_s: float = 2.1
    retries: int = 6
    backoff_base_s: float = 5.0
    backoff_max_s: float = 120.0
    cache: bool = True


@dataclass(frozen=True)
class Config:
    """A resolved, immutable view of the data configuration."""

    raw: dict[str, Any]
    season: int
    seasons: tuple[int, ...]
    rounds: list[int] | None
    session_types: tuple[str, ...]
    include_testing: bool
    derive_sprint_qualifying: bool
    only_due_sessions: bool
    skip_existing: bool
    page_size: int
    request_pause_s: float
    retries: int
    retry_backoff_s: float
    http_cache: bool
    timeout_s: float
    results_source: str
    openf1: OpenF1Config
    quality: dict[str, Any]
    eda: dict[str, Any]
    paths: Paths
    config_path: Path = field(default=DEFAULT_CONFIG)

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        *,
        season: int | None = None,
        rounds: str | int | list[int] | None = None,
        root: Path | None = None,
    ) -> "Config":
        """Load YAML, apply CLI overrides, resolve every path."""
        config_path = Path(path or DEFAULT_CONFIG)
        if not config_path.is_absolute():
            config_path = (root or Path.cwd()) / config_path
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Config {config_path} must contain a mapping")

        project = data.get("project", {})
        ingest = data.get("ingest", {})
        sources = data.get("sources", {})
        default_season = int(project.get("primary_season", 2026))
        chosen_season = int(season if season is not None else default_season)

        seasons = tuple(int(s) for s in ingest.get("seasons", [chosen_season]))
        if season is not None:
            seasons = (chosen_season,)
        if chosen_season not in seasons:
            seasons = tuple(sorted({*seasons, chosen_season}))

        rounds_spec = rounds if rounds is not None else ingest.get("rounds")
        if isinstance(rounds_spec, str):
            from .utils import parse_rounds

            rounds_list = parse_rounds(rounds_spec)
        elif rounds_spec is None:
            rounds_list = None
        else:
            rounds_list = [int(r) for r in rounds_spec]

        project_root = Path(root) if root else Path.cwd()
        paths = Paths.from_root(project_root, data.get("paths", {}))
        openf1_raw = sources.get("openf1", {}) or {}

        return cls(
            raw=data,
            season=chosen_season,
            seasons=seasons,
            rounds=rounds_list,
            session_types=tuple(ingest.get("session_types", ["R", "Q", "S", "SQ"])),
            include_testing=bool(ingest.get("include_testing", False)),
            derive_sprint_qualifying=bool(ingest.get("derive_sprint_qualifying", True)),
            only_due_sessions=bool(ingest.get("only_due_sessions", True)),
            skip_existing=bool(ingest.get("skip_existing", True)),
            page_size=int(ingest.get("page_size", 100)),
            request_pause_s=float(ingest.get("request_pause_s", 0.35)),
            retries=int(ingest.get("retries", 4)),
            retry_backoff_s=float(ingest.get("retry_backoff_s", 2.0)),
            http_cache=bool(ingest.get("http_cache", True)),
            timeout_s=float(ingest.get("timeout_s", 30)),
            results_source=str(sources.get("results", "fastf1_ergast")),
            openf1=OpenF1Config(
                enabled=bool(openf1_raw.get("enabled", False)),
                base_url=str(openf1_raw.get("base_url", "https://api.openf1.org/v1")),
                request_interval_s=float(openf1_raw.get("request_interval_s", 2.1)),
                retries=int(openf1_raw.get("retries", 6)),
                backoff_base_s=float(openf1_raw.get("backoff_base_s", 5.0)),
                backoff_max_s=float(openf1_raw.get("backoff_max_s", 120.0)),
                cache=bool(openf1_raw.get("cache", True)),
            ),
            quality=dict(data.get("quality", {})),
            eda=dict(data.get("eda", {})),
            paths=paths,
            config_path=config_path.resolve(),
        )

    def data_hash(self) -> str:
        """Hash of only the choices that change ingested data.

        Storage paths, skip policy and quality thresholds must not invalidate
        every already-ingested round. This is deliberately narrower than
        ``hash()`` (which is recorded in the build manifest).
        """
        payload = {
            "season": self.season,
            "seasons": self.seasons,
            "session_types": self.session_types,
            "include_testing": self.include_testing,
            "derive_sprint_qualifying": self.derive_sprint_qualifying,
            "only_due_sessions": self.only_due_sessions,
            "page_size": self.page_size,
            "results_source": self.results_source,
            "openf1": {
                "enabled": self.openf1.enabled,
                "base_url": self.openf1.base_url,
            },
        }
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()

    def hash(self) -> str:
        """Stable hash of the effective config (CLI overrides included)."""
        payload = {
            "season": self.season,
            "seasons": self.seasons,
            "rounds": self.rounds,
            "session_types": self.session_types,
            "include_testing": self.include_testing,
            "derive_sprint_qualifying": self.derive_sprint_qualifying,
            "only_due_sessions": self.only_due_sessions,
            "page_size": self.page_size,
            "results_source": self.results_source,
            "openf1": self.openf1.__dict__,
            "quality": self.quality,
            "eda": self.eda,
            "raw": self.raw,
        }
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()

    def season_dir(self, layer: str) -> Path:
        base = {"interim": self.paths.interim, "processed": self.paths.processed}[layer]
        return base / f"season={self.season}"

    def round_dir(self, rnd: int) -> Path:
        return self.paths.interim / f"season={self.season}" / f"round={rnd:02d}"
