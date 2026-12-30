"""Checks for long runs, team comparisons and race-by-race pace forecasts."""

import unittest
from unittest.mock import patch

from matplotlib.figure import Figure
import pandas as pd

from f1predict.features.practice_study import add_long_run_history, long_run_seconds, team_weekends
from f1predict.models.pace_plots import INPUT_LABELS, plot_coefficients, plot_measured_inputs
from f1predict.models.walk_forward import _fit_pace_models, _without_large_qualifying_gaps


class PaceStudyTests(unittest.TestCase):
    def test_scatterplots_use_measured_gaps_for_dots_medians_and_correlations(self):
        entries = pd.DataFrame({
            "round": 6, "code": "TEST", **{name: range(10, 22) for name in INPUT_LABELS},
            "race_pace_gap_pct": [*range(10), None, 11], "fitted_gap": range(12, 0, -1),
        })
        entries.loc[11, list(INPUT_LABELS)] = None
        with patch.object(Figure, "savefig", autospec=True) as save:
            plot_measured_inputs(entries, "scatter.png")
        figure = save.call_args.args[0]
        self.assertIn("Actual race pace gap (%)", [text.get_text() for text in figure.texts])
        self.assertEqual(len(figure.axes), 4)
        for axis in figure.axes:
            dots, medians = axis.collections
            self.assertEqual(dots.get_offsets()[:, 1].tolist(), list(range(10)))
            self.assertEqual(medians.get_offsets()[:, 1].tolist(), [0.5, 2.5, 4.5, 6.5, 8.5])
            self.assertIn("ρ = 1.00", axis.get_title(loc="right"))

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

    def test_each_forecast_keeps_all_driver_records_from_round_one(self):
        data = pd.DataFrame([
            {"round": number, "input": value, "race_pace_gap_pct": number * value}
            for number in range(1, 22) for value in (0, 1)
        ])
        history = []
        _fit_pace_models(data, {"basic_pace": ["input"]}, through=21, basic_history=history)
        self.assertEqual([row["round"] for row in history], list(range(6, 22)))
        for row in history:
            number = row["round"]
            self.assertEqual(row["fit"], "forecast")
            self.assertEqual((row["first_round"], row["last_round"]), (1, number - 1))
            self.assertEqual(row["entries"], 2 * (number - 1))
            self.assertAlmostEqual(row["input"], number / 2)

    def test_current_result_can_only_change_later_forecasts(self):
        data = pd.DataFrame({
            "round": [1, 1, 6, 6, 6, 7], "input": [0, 1, 0, 1, 2, 1],
            "race_pace_gap_pct": [1, 3, 1, 3, None, 3],
        })
        history = []
        _fit_pace_models(data, {"basic_pace": ["input"]}, basic_history=history)
        data.loc[3, "race_pace_gap_pct"] = 9
        updated = []
        _fit_pace_models(data, {"basic_pace": ["input"]}, basic_history=updated)
        self.assertEqual(history[0], updated[0])
        self.assertAlmostEqual(data.loc[3, "basic_pace"], 3)
        self.assertEqual(updated[1]["entries"], 4)
        self.assertAlmostEqual(history[1]["input"], 2)
        self.assertAlmostEqual(updated[1]["input"], 5)

    def test_coefficient_plot_shows_one_forecast_line_for_each_input(self):
        history = pd.DataFrame({
            "round": [6, 7, 8],
            **{name: [index, index + 0.1, index + 0.2] for index, name in enumerate(INPUT_LABELS)},
        })
        with patch.object(Figure, "savefig", autospec=True) as save:
            plot_coefficients(history, "weights.png")
        figure = save.call_args.args[0]
        for axis, name in zip(figure.axes, INPUT_LABELS, strict=True):
            self.assertEqual(len(axis.lines), 1)
            self.assertEqual(axis.lines[0].get_xdata().tolist(), [6, 7, 8])
            self.assertEqual(axis.lines[0].get_ydata().tolist(), history[name].tolist())

    def test_large_qualifying_gap_check_keeps_the_next_race_intact(self):
        training = pd.DataFrame({
            "quali_gap_pct": [0, 1, 12], "fp_longrun_pace": 0, "teammate_race_pace_gap": 0,
            "driver_form": 0, "race_pace_gap_pct": [1, 3, 0],
        })
        race = pd.DataFrame({
            "code": ["ONE", "TWO"], "quali_gap_pct": [13, None], "fp_longrun_pace": 0,
            "teammate_race_pace_gap": 0, "driver_form": 0,
        })
        check = _without_large_qualifying_gaps(training, race)
        self.assertEqual(check["entries"], 2)
        self.assertAlmostEqual(check["predictions_by_driver"]["ONE"], 27)
        self.assertAlmostEqual(check["predictions_by_driver"]["TWO"], 2)
