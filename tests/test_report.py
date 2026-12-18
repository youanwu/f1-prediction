"""Checks for the two comparisons in the README."""

import unittest

import pandas as pd

from f1predict.features.history import add_practice_history
from f1predict.features.practice_study import after_flag_runs, team_weekends
from f1predict.models.walk_forward import FINISH_MODELS, _full_grid_scores


class ReportTests(unittest.TestCase):
    def test_current_team_change_only_becomes_available_in_a_later_round(self):
        entries = pd.DataFrame({
            "round": [1, 1, 2, 3, 4], "team_id": "red", "fp_longrun_pace": [1, 3, 0, -4, 1],
            "race_pace_gap_pct": [0, 0, 0, 2, 1],
        })
        settings = {"window_races": 2, "half_life_races": 1, "min_periods": 2, "mode": "uniform"}
        history = add_practice_history(entries, settings)
        self.assertTrue(history["practice_race_gap"].iloc[:3].isna().all())
        self.assertEqual(history.loc[3, "practice_race_gap_round"], -6)
        self.assertEqual(history.loc[3, "practice_race_gap"], 1)
        self.assertEqual(history.loc[4, "practice_race_gap"], -3)

    def test_pace_ranks_use_matching_drivers_in_each_round(self):
        entries = pd.DataFrame({
            "round": [1, 1, 1, 1, 1, 2], "team_name": ["Red", "Red", "Blue", "Blue", "Gold", "Blue"],
            "driver_id": ["one", "two", "three", "four", "five", "three"],
            "fp_longrun_pace": [-2, -1, -1, -5, None, 2],
            "race_pace_gap_pct": [0, 1, 0, None, -3, 3],
        })
        teams = team_weekends(entries)
        self.assertNotIn((1, "Gold"), teams.index)
        self.assertEqual(teams.loc[(1, "Blue"), "drivers"], 1)
        self.assertEqual(teams.loc[(1, "Red"), "change_pp"], -2)
        self.assertEqual(teams.loc[(1, "Blue"), "change_pp"], -1)
        self.assertEqual(teams.loc[(1, "Blue"), "practice_rank"], 2)
        self.assertEqual(teams.loc[(1, "Blue"), "race_rank"], 1)
        self.assertEqual(teams.loc[(2, "Blue"), "practice_rank"], 1)

    def test_late_run_requires_a_flag_and_no_earlier_timed_lap(self):
        laps = pd.DataFrame({
            "round": 1, "driver_id": "driver", "session_type": "FP2", "session_id": ["known"] * 5 + ["unknown"],
            "stint_number": [1, 1, 2, 2, 2, 3], "lap_number": [2, 3, 4, 5, 6, 7], "lap_time_s": 91,
            "is_pit_out_lap": [False, False, True, False, False, False], "is_pit_in_lap": False,
            "lap_start_utc": [f"2026-07-17T16:{minute:02d}:00Z" for minute in [1, 4, 2, 5, 6, 7]],
        })
        messages = pd.DataFrame({
            "session_id": ["known", "unknown"], "flag": ["CHEQUERED", "GREEN"],
            "message_time_utc": "2026-07-17T16:03:00Z",
        })
        self.assertEqual(list(after_flag_runs(laps, messages)), [(1, "driver", "FP2", 2)])

    def test_a_retirement_still_uses_up_a_podium_pick(self):
        grid = pd.DataFrame({
            "round": 6, "grid_position": [1, 2, 3, 4], "grid_only": [1, 2, 3, 4],
            "finish_position": [None, 1, 2, 3], "dnf": [1, 0, 0, 0], "dnf_rate": [0.5, 0, 0, 0],
        })
        for model in FINISH_MODELS:
            grid[model] = [4, 1, 2, 3]
        scores = _full_grid_scores(grid)
        self.assertEqual(scores["podium_hits"]["grid_only"], 2)
        self.assertEqual(scores["podium_hits"]["finish_from_basic_pace"], 3)
        self.assertEqual(scores["dnfs_caught"], 1)
