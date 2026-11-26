from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class CleanResult:
    clean_laps: pd.DataFrame
    stint_summary: pd.DataFrame
    diagnostics: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FeatureResult:
    pace: pd.DataFrame
    pairwise_long: pd.DataFrame
    pairwise_matrix: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationResult:
    metrics: dict[str, Any]
    detail: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)
