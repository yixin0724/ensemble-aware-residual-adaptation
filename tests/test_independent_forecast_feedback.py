"""Causality and legacy-equivalence checks, not runoff skill measurements."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from runoff_response.calibrated_readout import calibrate as legacy_calibrate
from runoff_response.forecast_arrivals import (attach_observations, frozen_grid_inputs, issue_grid)
from runoff_response.independent_feedback import calibrate, stream
from runoff_response.occurrence_adaptation import AdaptationSpec
from runoff_response.scaled_nonlinear_readout import ScaledNonlinearSpec, stream as legacy_stream
from test_scaled_nonlinear_readout import example


def panel_example():
    dates = np.arange(np.datetime64("2008-08-01"), np.datetime64("2009-02-01"))
    x = np.arange(len(dates), dtype=float)
    panel = dict(dates=dates, Q=2 + .01*x, P=1 + x % 7, T=10 + np.sin(x), A_only=np.ones(len(x), bool))
    origins = np.arange(np.datetime64("2008-12-27"), np.datetime64("2009-01-13"))
    rain = np.ones((len(origins), 16))
    settings = dict(issue_start="2008-12-28", issue_stop="2009-01-14")
    scalers = {key: dict(mean=np.zeros(shape).tolist(), std=np.ones(shape).tolist()) for key, shape in
        dict(state=(77,), season=(2, 4), summary=(2, 6), path1=(14,), path7=(26,)).items()}
    params = dict(site_index=0, topography=dict(gauge_lat=35, gauge_lon=-90, elev_mean=10, slope_mean=2, area_gages2=100),
        original_scale=[1., 1.], q90=[3., 3.], scalers=scalers,
        base_metadata=dict(loss_scale_floor=.2, base_state_mean=np.zeros((2, 3)), base_state_std=np.ones((2, 3))),
        baselines=[dict(year=2004, last_target="2003-12-31", model=None, scale=1.) for _ in range(2)])
    return panel, origins, rain, settings, params


def feedback_example(family="C"):
    ds, cache = example(family=family, unit=family == "cmal")
    ds["input_available"] = np.ones(ds["y"].shape, bool)
    ds["observation_valid"] = np.isfinite(ds["y"])
    ds["maturity"] = ds["target_date"] + np.timedelta64(2, "D")
    return ds, cache


class IndependentForecastContracts(unittest.TestCase):
    def test_a_future_missing_label_does_not_change_prior_publication_or_inputs(self):
        panel, origins, rain, settings, params = panel_example()
        grid = issue_grid(panel, origins, rain, **settings)
        original, _ = frozen_grid_inputs(panel, grid, **params)
        changed = copy.deepcopy(panel)
        changed["Q"][changed["dates"] == np.datetime64("2009-01-06")] = np.nan
        other = issue_grid(changed, origins, rain, **settings)
        revised, _ = frozen_grid_inputs(changed, other, **params)
        until = np.datetime64("2009-01-08")
        np.testing.assert_array_equal(grid["input_available"][grid["issue"] < until],
                                      other["input_available"][other["issue"] < until])
        for key in ("state", "season", "path1", "path7", "base", "base_state"):
            np.testing.assert_array_equal(original[key][original["issue"] < until], revised[key][revised["issue"] < until])
        obs = attach_observations(other, changed, observation_stop="2009-01-15")
        row = np.flatnonzero(other["issue"] == np.datetime64("2009-01-05"))[0]
        self.assertTrue(other["input_available"][row, 0])
        self.assertFalse(obs["observation_valid"][row, 0])

    def test_short_head_is_independent_of_long_weather_prefix(self):
        panel, origins, rain, settings, params = panel_example()
        grid = issue_grid(panel, origins, rain, **settings)
        ds, _ = frozen_grid_inputs(panel, grid, **params)
        rain[:, 4:] = np.nan
        changed = issue_grid(panel, origins, rain, **settings)
        other, _ = frozen_grid_inputs(panel, changed, **params)
        np.testing.assert_array_equal(changed["input_available"][:, 0], grid["input_available"][:, 0])
        self.assertFalse(changed["input_available"][:, 1].any())
        for key in ("state", "path1", "base"):
            np.testing.assert_array_equal(ds[key], other[key])
        np.testing.assert_array_equal(ds["season"][:, 0], other["season"][:, 0])

    def test_observation_cutoff_retains_future_prediction_with_missing_target(self):
        panel, origins, rain, settings, _ = panel_example()
        grid = issue_grid(panel, origins, rain, **settings)
        before = grid["input_available"].copy()
        observations = attach_observations(grid, panel, observation_stop="2009-01-01")
        np.testing.assert_array_equal(grid["input_available"], before)
        self.assertTrue(grid["input_available"].all())
        self.assertTrue(np.isnan(observations["y"][grid["target_date"] >= np.datetime64("2009-01-01")]).all())
        np.testing.assert_array_equal(observations["maturity"], grid["target_date"] + np.timedelta64(2, "D"))


class IndependentFeedbackContracts(unittest.TestCase):
    def test_legacy_paired_predictions_replay_optimizer_and_calibration_exactly(self):
        for family in ("C", "mse", "cmal"):
            with self.subTest(family=family):
                ds, cache = feedback_example(family)
                spec = ScaledNonlinearSpec()
                expected = legacy_stream(ds, cache, family, spec, 73)
                actual = stream(ds, cache, family, spec, 73, issued_mask=ds["input_available"], event_days=np.unique(ds["issue"]))
                np.testing.assert_array_equal(actual["prediction"], expected["prediction"])
                self.assertEqual(actual["sampling_sha256"], expected["sampling_sha256"])
                self.assertEqual(actual["trace"], expected["trace"])
                for key in expected["final_state"]:
                    np.testing.assert_array_equal(actual["final_state"][key], expected["final_state"][key])
                for kind in ("total_scale", "affine"):
                    calibration = AdaptationSpec(kind=kind, half_life_days=365., prior_support=64.)
                    old = legacy_calibrate(ds, expected["prediction"], calibration)
                    new = calibrate(ds, actual["prediction"], calibration, issued_mask=ds["input_available"], event_days=np.unique(ds["issue"]))
                    np.testing.assert_array_equal(new["prediction"], old["prediction"])
                    for key in old["final_state"]:
                        np.testing.assert_array_equal(new["final_state"][key], old["final_state"][key])

    def test_unissued_missing_and_immature_observations_never_update(self):
        ds, cache = feedback_example()
        mask = ds["input_available"].copy()
        mask[::3, 0] = False
        ds["y"][2::5, 1] = np.nan
        ds["observation_valid"] = np.isfinite(ds["y"])
        days = np.unique(ds["issue"])[:17]
        mask[ds["issue"] > days[-1]] = False
        spec = ScaledNonlinearSpec()
        first = stream(ds, cache, "C", spec, 41, issued_mask=mask, event_days=days)
        poison = copy.deepcopy(ds)
        protected = ~mask | (ds["maturity"] > days[-1])
        poison["y"][protected & ds["observation_valid"]] += 100000.
        second = stream(poison, cache, "C", spec, 41, issued_mask=mask, event_days=days)
        np.testing.assert_array_equal(first["prediction"], second["prediction"])
        for key in first["final_state"]:
            np.testing.assert_array_equal(first["final_state"][key], second["final_state"][key])
        self.assertEqual(first["released_rows_by_lead"],
            (mask & ds["observation_valid"] & (ds["maturity"] <= days[-1])).sum(axis=0).tolist())
        self.assertTrue(np.isnan(first["prediction"][~mask]).all())
        calibration = AdaptationSpec("total_scale")
        a = calibrate(ds, first["prediction"], calibration, issued_mask=mask, event_days=days)
        b = calibrate(poison, first["prediction"], calibration, issued_mask=mask, event_days=days)
        np.testing.assert_array_equal(a["prediction"], b["prediction"])

    def test_other_lead_missing_targets_do_not_change_short_lead(self):
        ds, cache = feedback_example()
        days, mask = np.unique(ds["issue"]), ds["input_available"]
        first = stream(ds, cache, "C", ScaledNonlinearSpec(), 101, issued_mask=mask, event_days=days)
        ds["y"][:, 1] = np.nan
        ds["observation_valid"][:, 1] = False
        second = stream(ds, cache, "C", ScaledNonlinearSpec(), 101, issued_mask=mask, event_days=days)
        np.testing.assert_array_equal(first["prediction"][:, 0], second["prediction"][:, 0])
        self.assertEqual(second["released_rows_by_lead"][1], 0)

    def test_daily_calendar_releases_on_a_day_without_any_new_forecast(self):
        ds, cache = feedback_example()
        missing = np.datetime64("2009-01-08")
        mask = ds["input_available"].copy()
        mask[ds["issue"] == missing] = False
        all_days = np.unique(ds["issue"])
        result = stream(ds, cache, "C", ScaledNonlinearSpec(), 21, issued_mask=mask, event_days=all_days)
        due = mask[:, 0] & (ds["maturity"][:, 0] == missing)
        event = next(r for r in result["trace"] if r["day"] == str(missing) and r["lead"] == 1)
        self.assertEqual(event["new_rows"], int(due.sum()))
        with self.assertRaises(ValueError):
            stream(ds, cache, "C", ScaledNonlinearSpec(), 21, issued_mask=ds["input_available"],
                   event_days=all_days[all_days != missing])


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    unittest.main(verbosity=2)
