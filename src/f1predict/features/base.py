"""Feature metadata and registry types.

Every feature has a level, an availability cutoff, default parameters and a
status. Planned features are deliberately kept in the catalog so that the
research roadmap is not lost when a data source is not available yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

FeatureFn = Callable[..., Any]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    level: str                  # driver | team | track | event
    availability: str           # pre_qualifying | pre_race | post_race
    status: str                 # implemented | planned
    description: str
    default_params: dict[str, Any] = field(default_factory=dict)
    reason: str = ""            # why a planned feature is not implemented
    fn: FeatureFn | None = None


CATALOG: dict[str, FeatureSpec] = {}


def register(spec: FeatureSpec) -> FeatureSpec:
    if spec.name in CATALOG:
        raise ValueError(f"Duplicate feature {spec.name}")
    CATALOG[spec.name] = spec
    return spec
