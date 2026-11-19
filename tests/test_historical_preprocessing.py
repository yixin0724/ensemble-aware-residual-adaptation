"""Training-only preprocessing, original sampling and response-scale contracts."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from runoff_response.historical_preprocessing import (PreprocessingRecipe, fit_preprocessing,
    fit_response_preprocessing, paired_training_raw)
from runoff_response.raw_inputs import forecast_features


class HistoricalPreprocessingTests(unittest.TestCase):
    @staticmethod
    def inputs():
        dates = np.arange(np.datetime64("1999-09-01"), np.datetime64("2001-03-01"))
        t = np.arange(len(dates), dtype=float)
        panel = dict(dates=dates, Q=1 + t ** 1.4 / 1000, P=1 + np.sin(t / 9), T=t / 365)
        pair = []
        for horizon in (3, 9):
            context = np.arange(63, len(dates) - horizon)
            rain = np.ones((len(context), horizon + 1))
            pair.append(dict(issue=dates[context] + np.timedelta64(2, "D"), context=context,
                             target_date=dates[context + horizon], anchor=panel["Q"][context],
                             target=panel["Q"][context + horizon], precipitation=rain,
                             x=forecast_features(panel, horizon, context, rain)))
        topo = dict(gauge_lat=1, gauge_lon=2, elev_mean=3, slope_mean=4, area_gages2=5)
        return panel, pair, topo

    def test_full_target_scale_and_sampled_feature_windows(self):
        panel, pair, topo = self.inputs()
        recipe = PreprocessingRecipe(target_stop="2001-01-01")
        prepared = paired_training_raw(panel, pair, topo, site_index=0, recipe=recipe)
        stats = prepared["statistics"]
        self.assertGreater(stats["full_training_rows"], stats["sampled_training_rows"] * 3)
        self.assertTrue(np.all((prepared["sampled_issue"] - np.datetime64(recipe.issue_start)).astype(int) % 4 == 0))
        covered = np.unique((prepared["sampled_context"][:, None] + np.arange(-63, 1)).ravel())
        np.testing.assert_array_equal(prepared["covered_context"], covered)
        for j, horizon in enumerate((3, 9)):
            context = np.arange(63, len(panel["dates"]) - 9)
            issue = panel["dates"][context] + np.timedelta64(2, "D")
            keep = (issue >= np.datetime64(recipe.issue_start)) & (panel["dates"][context + 9] < np.datetime64(recipe.target_stop))
            full_y = panel["Q"][context[keep] + horizon]
            self.assertAlmostEqual(stats["q_scale"][j], np.std(full_y), places=12)
            self.assertNotEqual(stats["q_scale"][j], np.std(panel["Q"][prepared["sampled_context"] + horizon]))
        self.assertEqual(len(fit_preprocessing([prepared])["sequence"]["mean"]), 3)

    def test_values_after_stop_cannot_change_scalers(self):
        panel, pair, topo = self.inputs()
        recipe = PreprocessingRecipe(target_stop="2001-01-01")
        original = paired_training_raw(panel, pair, topo, site_index=0, recipe=recipe)
        altered = {key: value.copy() for key, value in panel.items()}
        for key in ("Q", "P", "T"):
            altered[key][panel["dates"] >= np.datetime64("2001-01-01")] = np.inf
        changed_pair = [{key: value.copy() for key, value in case.items()} for case in pair]
        for case in changed_pair:
            case["target"][case["target_date"] >= np.datetime64("2001-01-01")] = np.inf
            case["x"][case["issue"] >= np.datetime64("2001-01-01")] = np.inf
        after = paired_training_raw(altered, changed_pair, topo, site_index=0, recipe=recipe)
        self.assertEqual(original["statistics"], after["statistics"])
        self.assertEqual(fit_preprocessing([original]), fit_preprocessing([after]))

    def test_response_scale_floor_and_sampling_guard(self):
        issue = np.array(["2000-01-02", "2000-01-06"] * 2, dtype="datetime64[D]")
        ds = dict(issue=issue, target_date=issue[:, None] + np.array([1, 7]).astype("timedelta64[D]"),
                  site_index=np.array([0, 0, 1, 1]), original_scale=np.array([[.01, .02]] * 2 + [[10., 20.]] * 2),
                  base=np.array([[1., 2.], [3., 4.], [5., 6.], [7., 8.]]), anchor=np.array([1., 2., 3., 4.]))
        stats = fit_response_preprocessing(ds)
        self.assertEqual(stats["loss_scale_floor"], .1 * np.median([.01, .02, 10., 20.]))
        self.assertEqual(stats["original_scales"], [[.01, .02], [10., 20.]])
        changed = dict(ds, issue=issue + np.timedelta64(1, "D"))
        with self.assertRaises(ValueError):
            fit_response_preprocessing(changed)
        with self.assertRaises(ValueError):
            fit_response_preprocessing(dict(ds, target_date=ds["target_date"] + np.timedelta64(1500, "D")))

    def test_calendar_prefix_and_basin_order_rejected(self):
        panel, pair, topo = self.inputs()
        recipe = PreprocessingRecipe(target_stop="2001-01-01")
        broken = [{key: value.copy() for key, value in case.items()} for case in pair]
        broken[1]["precipitation"][:] = 2.
        with self.assertRaises(ValueError):
            paired_training_raw(panel, broken, topo, site_index=0, recipe=recipe)
        prepared = paired_training_raw(panel, pair, topo, site_index=1, recipe=recipe)
        with self.assertRaises(ValueError):
            fit_preprocessing([prepared])
        with self.assertRaises(ValueError):
            PreprocessingRecipe(training_stride=0)


if __name__ == "__main__":
    unittest.main()
