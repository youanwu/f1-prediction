"""Small checks for the timing rules used in the report."""

import unittest

import pandas as pd

from f1predict.features.history import earlier_average
from f1predict.features.build import practice_pace


class FeatureTimingTests(unittest.TestCase):
    def test_practice_uses_stint_summaries(self):
        stints = pd.DataFrame({
            "round": [1, 1, 2], "driver_id": "albon", "session_type": ["FP1", "FP2", "FP2"],
            "clean_laps": [5, 5, 5], "median_gap": [0.03, 0.00, -0.02],
        })
        settings = {"k": 5, "session_weights": {"FP1": 0.5, "FP2": 1.0}}
        pace = practice_pace(stints, settings)
        self.assertEqual(pace.loc[(1, "albon"), "fp_clean_laps"], 10)
        self.assertAlmostEqual(pace.loc[(1, "albon"), "fp_longrun_pace"], 0.5)
        self.assertAlmostEqual(pace.loc[(2, "albon"), "fp_longrun_pace"], -1.0)

    def test_slow_short_stint_is_dropped(self):
        stints = pd.DataFrame({
            "round": [1, 1], "driver_id": "albon", "session_type": ["FP2", "FP2"],
            "clean_laps": [5, 2], "median_gap": [0.00, 0.33],
        })
        settings = {"k": 5, "session_weights": {"FP2": 1.0}}
        pace = practice_pace(stints, settings)
        self.assertEqual(pace.loc[(1, "albon"), "fp_clean_laps"], 5)
        self.assertAlmostEqual(pace.loc[(1, "albon"), "fp_longrun_pace"], 0.0)

    def test_form_uses_only_earlier_results(self):
        races = pd.DataFrame({"driver_id": "albon", "round": [3, 1, 4, 2], "finish": [9, 5, 1, 7]})
        settings = {"window_races": 2, "min_periods": 2, "half_life_races": 1, "mode": "uniform"}
        form = earlier_average(races, races, ["driver_id"], "finish", settings)
        self.assertEqual(form.iloc[0], 6)  # Round 3 uses finishes 5 and 7.
        self.assertEqual(form.iloc[2], 8)  # Round 4 uses finishes 7 and 9.
        self.assertTrue(form.iloc[[1, 3]].isna().all())
