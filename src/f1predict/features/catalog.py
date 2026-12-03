"""The feature catalog: implemented and planned features in one place."""

from __future__ import annotations

import pandas as pd

from .base import FeatureSpec, register

# ---------------------------------------------------------------------------
# Implemented features
# ---------------------------------------------------------------------------

register(FeatureSpec(
    "fp_longrun_pace", "driver", "pre_qualifying", "implemented",
    "Practice pace compared with the session median. Short runs get less weight.",
    {"k": 5, "session_weights": {"FP1": 0.5, "FP2": 1.0, "FP3": 0.5}, "metric_type": "practice_all"},
))
register(FeatureSpec(
    "quali_pace", "driver", "pre_race", "implemented",
    "Best qualifying lap (seconds) and rank; available after qualifying.",
    {},
))
register(FeatureSpec(
    "quali_gap_pct", "driver", "pre_race", "implemented",
    "Qualifying lap as a percent gap to the round's qualifying median; comparable across circuits.",
    {},
))
register(FeatureSpec(
    "quali_rank", "driver", "pre_race", "implemented",
    "Qualifying position before penalties.",
    {},
))
register(FeatureSpec(
    "grid_position", "driver", "pre_race", "implemented",
    "Actual grid position after penalties; 0/pit-lane starts flagged separately.",
    {},
))
register(FeatureSpec(
    "teammate_quali_gap", "driver", "pre_race", "implemented",
    "Qualifying pace difference to teammate; controls part of the car effect.",
    {},
))
register(FeatureSpec(
    "pit_crew_median", "team", "pre_race", "implemented",
    "Team's median recorded pit-stop duration in earlier races, averaged over the window.",
    {"window_races": 5, "half_life_races": 2.5, "min_periods": 2, "mode": "decay"},
))
register(FeatureSpec(
    "pit_outlier_rate", "team", "pre_race", "implemented",
    "Rolling share of pit stops over 120 seconds.",
    {"window_races": 5, "half_life_races": 2.5, "min_periods": 2, "mode": "decay"},
))
register(FeatureSpec(
    "finish_grid_delta", "driver", "pre_race", "implemented",
    "Rolling mean of grid-to-finish position change; raw delta is biased by grid.",
    {"window_races": 5, "half_life_races": 3.0, "min_periods": 2, "mode": "decay"},
))
register(FeatureSpec(
    "dnf_rate", "team", "pre_race", "implemented",
    "Rolling team DNF rate (all causes); small-sample event rate.",
    {"window_races": 10, "half_life_races": 6.0, "min_periods": 2, "mode": "decay"},
))
register(FeatureSpec(
    "team_avg_stops", "team", "pre_race", "implemented",
    "Rolling average number of valid pit stops; proxy for strategy aggressiveness.",
    {"window_races": 5, "half_life_races": 3.0, "min_periods": 2, "mode": "decay"},
))
register(FeatureSpec(
    "teammate_race_pace_gap", "driver", "pre_race", "implemented",
    "Average gap in seconds to the driver's teammate, using only earlier races.",
    {"window_races": 5, "half_life_races": 3.0, "min_periods": 2, "mode": "decay"},
))
register(FeatureSpec(
    "driver_form", "driver", "pre_race", "implemented",
    "Rolling classified finish position; a simple recent-form baseline.",
    {"window_races": 5, "half_life_races": 3.0, "min_periods": 2, "mode": "decay"},
))
register(FeatureSpec(
    "practice_race_gap", "team", "pre_race", "implemented",
    "Earlier team gap between practice and race long-run pace; positive means practice looked slower.",
    {"window_races": 5, "half_life_races": 3.0, "min_periods": 2, "mode": "decay"},
))

# ---------------------------------------------------------------------------
# Planned features: kept deliberately, not silently dropped
# ---------------------------------------------------------------------------

PLANNED = [
    ("fp_longrun_consistency", "driver", "pre_qualifying",
     "Within-stint variance and stint-to-stint stability of FP long-run pace.",
     "Needs FP enrichment for more than R1."),
    ("fp_vs_quali", "driver", "pre_qualifying",
     "Difference between FP race-trim long-run pace and qualifying trim.",
     "Needs both FP long-run and qualifying data for the same rounds."),
    ("fp_race_consistency", "driver", "pre_race",
     "Historical rank error between same-week FP long-run pace and race clean pace.",
     "Needs multi-round FP enrichment; planned calibration feature."),
    ("tyre_deg_slope", "driver", "pre_qualifying",
     "Estimated lap-time slope vs tyre age from FP long runs.",
     "Needs enough clean long-run laps and fuel correction."),
    ("sprint_pace", "driver", "pre_race",
     "Sprint race clean pace and result; same-week race-like sample.",
     "Needs sprint targets; sprint strategy differs from the main race."),
    ("weather_forecast", "event", "pre_race",
     "Forecast rain probability and track temperature.",
     "Needs a historical weather forecast source, not just observed weather."),
    ("track_characteristics", "track", "pre_race",
     "Track archetype, downforce level and degradation severity.",
     "Needs a curated circuit table and 2026 car mapping."),
    ("track_pit_loss", "track", "pre_race",
     "Track-specific pit-lane transit plus stationary loss.",
     "Needs pit-lane transit timing; current pit data is stationary only."),
    ("track_sc_probability", "track", "pre_race",
     "Historical safety-car probability by circuit.",
     "Needs a multi-season circuit/SC table and regulation-era weighting."),
    ("track_overtaking", "track", "pre_race",
     "Overtaking difficulty / position-change baseline by circuit.",
     "Needs historical race position data and a track-normalized model."),
    ("upgrade_form", "team", "pre_qualifying",
     "New-parts/upgrade indicator and recent team form.",
     "Needs a curated upgrade log; FP pace alone is confounded."),
    ("penalty_risk", "driver", "pre_race",
     "PU/gearbox component usage and grid-penalty risk.",
     "Needs component allocation data, not just final grid."),
    ("dnf_cause_rate", "team", "pre_race",
     "Cause-specific DNF rates (PU, gearbox, brakes, accident, operational).",
     "Needs a reliable cause taxonomy; current status text is coarse."),
    ("driver_race_pace_residual", "driver", "post_race",
     "Race pace above/below what the car/team baseline predicts.",
     "Needs a stable car-pace model; post-race feature, lag only."),
    ("strategy_aggressiveness", "team", "pre_race",
     "Historical stop-count and undercut/overcut tendency.",
     "Partially proxied by team_avg_stops; full version needs strategy outcome data."),
    ("wet_skill", "driver", "pre_race",
     "Driver performance in wet sessions/races.",
     "Needs enough wet sessions; very small sample."),
    ("first_lap_gain", "driver", "pre_race",
     "Historical positions gained/lost on lap 1.",
     "Needs lap-1 position data and incident flagging."),
    ("driver_mistake_rate", "driver", "pre_race",
     "Off-track/spin/penalty rate per race.",
     "Needs incident coding; race-control text is noisy."),
    ("track_type_history", "driver", "pre_race",
     "Performance on street/high-speed/high-downforce track types.",
     "Needs a track-type mapping and 2026 regulation adjustment."),
]
for name, level, availability, desc, reason in PLANNED:
    register(FeatureSpec(name, level, availability, "planned", desc, {}, reason=reason))


def feature_catalog() -> dict[str, FeatureSpec]:
    from .base import CATALOG

    return dict(CATALOG)


def feature_table() -> pd.DataFrame:
    rows = []
    for spec in feature_catalog().values():
        rows.append({
            "name": spec.name,
            "level": spec.level,
            "availability": spec.availability,
            "status": spec.status,
            "description": spec.description,
            "default_params": spec.default_params,
            "reason": spec.reason,
        })
    return pd.DataFrame(rows).sort_values(["status", "level", "name"]).reset_index(drop=True)
