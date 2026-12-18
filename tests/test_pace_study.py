"""Checks for long runs, team comparisons and race-by-race pace forecasts."""

import unittest

import pandas as pd

from f1predict.features.practice_study import add_long_run_history, long_run_seconds, team_weekends
from f1predict.models.walk_forward import _fit_pace_models


class PaceStudyTests(unittest.TestCase):
    def test_two_teams_can_get_faster_while_one_loses_a_place(self):
        entries = pd.DataFrame({
            "round": 1, "team_name": ["Red", "Red", "Blue", "Blue", "Other"],
            "driver_id": list("abcde"), "practice_s": [90, 92, 91, 93, 89],
            "race_pace_green": [89, 91, 87, 89, None],
        })
        teams = team_weekends(entries, in_seconds=True)
        self.assertEqual(len(teams), 2)
        self.assertEqual(teams.loc[(1, "Red"), "change_s"], 1)
        self.assertEqual(teams.loc[(1, "Red"), "rank_gain"], -1)
        self.assertEqual(teams.loc[(1, "Blue"), "change_s"], 4)
        self.assertEqual(teams.loc[(1, "Blue"), "rank_gain"], 1)

    def test_rank_and_second_histories_use_only_past_team_weekends(self):
        entries = pd.DataFrame({"round": [3, 1, 2, 4, 3], "team_name": ["Red"] * 4 + ["Blue"]})
        teams = pd.DataFrame({
            "round": [1, 2, 3], "team_name": "Red", "change_s": [-1, 2, -5], "rank_gain": [-1, 3, -3],
        }).set_index(["round", "team_name"])
        settings = {"window_races": 2, "half_life_races": 1, "min_periods": 2, "mode": "uniform"}
        result = add_long_run_history(entries, teams, settings)
        self.assertTrue(result.loc[[1, 2, 4], "practice_rank_gain"].isna().all())
        self.assertEqual(result.loc[0, "practice_rank_gain"], 1)
        self.assertEqual(result.loc[0, "practice_seconds_gain"], 0.5)
        self.assertEqual(result.loc[3, "practice_rank_gain"], 0)
        self.assertEqual(result.loc[3, "practice_seconds_gain"], -1.5)

    def test_long_runs_count_only_clean_laps_in_one_stint(self):
        laps = pd.DataFrame({
            "round": 1, "driver_id": "driver", "session_type": "FP2", "session_id": "practice",
            "stint_number": [1] * 14 + [2] * 3, "lap_number": range(1, 18),
            "lap_time_s": [45, 50, 51, 45, 45, 45, 45, 52, 53, 45, 45, 50, 60, 45, 45, 45, 45],
            "is_pit_out_lap": [False] * 14 + [True, False, False], "is_pit_in_lap": False,
            "lap_start_utc": [f"2026-01-01T12:{minute:02d}:00Z" for minute in range(1, 18)],
        })
        messages = pd.DataFrame({
            "session_id": "practice", "scope": ["Sector", "Sector", "Sector", None, "Track", "Track"],
            "flag": ["YELLOW", "CLEAR", "CLEAR", None, "CLEAR", "CHEQUERED"],
            "message": ["YELLOW IN TRACK SECTOR 8", "CLEAR IN TRACK SECTOR 9", "CLEAR IN TRACK SECTOR 8",
                        "VSC DEPLOYED", "TRACK CLEAR", "CHEQUERED FLAG"],
            "message_time_utc": [f"2026-01-01T12:{minute:02d}:20Z" for minute in [4, 5, 7, 10, 11, 15]],
        })
        self.assertEqual(long_run_seconds(laps, messages).loc[(1, "driver")], 51)
        self.assertTrue(long_run_seconds(laps, messages, minimum=6).empty)

    def test_pace_forecast_after_round_16_uses_only_earlier_targets(self):
        data = pd.DataFrame({
            "round": [1, 1, 6, 21], "input": [0, 1, 2, 3], "race_pace_gap_pct": [1, 3, 5, -100],
        })
        _fit_pace_models(data, {"forecast": ["input"]}, through=21)
        self.assertAlmostEqual(data.loc[3, "forecast"], 7)
        data.loc[2, "race_pace_gap_pct"] = 100
        _fit_pace_models(data, {"forecast": ["input"]}, through=21)
        self.assertAlmostEqual(data.loc[2, "forecast"], 5)
