"""Contracts for a frozen threshold at the delayed-adaptation interface.

These small synthetic checks are not streamflow-accuracy experiments.
"""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from runoff_response.nonlinear_readout import NonlinearReadoutSpec, stream as old_stream
from runoff_response.online_readout import channel_layout, point
from runoff_response.scaled_nonlinear_readout import (
    ScaledNonlinearSpec, decode_Q, loss_elements, stream,
)
from runoff_response import scaled_components as scaled_api
from runoff_response import dense, entity_sharing
from runoff_response.scaled_readout_cache import extract
from test_scaled_components import examples as model_examples, specification


def example(unit=False, family="C"):
    rng = np.random.default_rng(8117)
    pairs = [(day, basin) for day in range(31) for basin in range(2)
             if basin == 0 or day % 5 != 1]
    issue = np.array([np.datetime64("2009-01-01")+np.timedelta64(day, "D") for day, _ in pairs])
    sites = np.array([site for _, site in pairs], dtype=np.int64)
    n, layout, width, hidden = len(issue), channel_layout(family), 4, 5
    earlier = rng.normal(size=(n, 2, len(layout), width)).astype(np.float32)
    preactivation = rng.normal(scale=.2, size=(n, 2, len(layout), hidden)).astype(np.float32)
    features = F.silu(torch.from_numpy(preactivation)).numpy()
    weights, lead_logits = {}, []
    for j in (0, 1):
        parts = []
        for b, channels in enumerate(layout):
            w = rng.normal(scale=.1, size=(channels, hidden)).astype(np.float32)
            weights[f"{j}_{b}"] = w
            parts.append(features[:, j, b]@w.T)
        lead_logits.append(np.concatenate(parts, axis=-1))
    logits = np.stack(lead_logits, axis=1)
    raw = point(torch.from_numpy(logits), family).numpy().astype(np.float64)
    tau = np.ones((n, 2), dtype=np.float32) if unit else rng.uniform(.3, 2., size=(n, 2)).astype(np.float32)
    base = rng.uniform(1.8, 2.2, size=(n, 2))
    scale = rng.uniform(.8, 1.2, size=(n, 2))
    y = np.maximum(0., base+scale*rng.normal(scale=1.1, size=(n, 2)))
    ds = dict(issue=issue, target_date=issue[:, None]+np.array([1, 7], dtype="timedelta64[D]"),
              site_index=sites, base=base, scale=scale, y=y)
    cache = dict(earlier=earlier, preactivation=preactivation, features=features,
                 logits=logits, raw=raw, threshold=tau, output_weights=weights,
                 raw_units="Z", threshold_frozen=True)
    return ds, cache


class ScaledNonlinearContracts(unittest.TestCase):
    def test_original_ordinary_heads_and_entity_input_keep_their_exact_path(self):
        specs = [
            ("mse", dict(family="response", kind="plain_mse")),
            ("huber", dict(family="response", kind="plain_huber")),
            ("cmal", dict(family="mean_distribution", density="cmal", components=3,
                          parameterization="component_mean", target_noise=.05)),
            ("huber", dict(family="entity_response", kind="plain_huber", basin_ids=["a", "b"],
                           entity_mode="film", entity_rank=8)),
        ]
        for family, config in specs:
            with self.subTest(family=family, representation=config["family"]):
                x, ds = model_examples()
                x = x[:6]
                ds.update(issue=np.datetime64("2009-01-02")+np.repeat(np.arange(6), 2).astype("timedelta64[D]"),
                          site_index=np.tile(np.arange(2, dtype=np.int64), 6))
                ds["target_date"] = ds["issue"][:, None]+np.array([1, 7], dtype="timedelta64[D]")
                model = entity_sharing.build_model(dict(context_length=128, widths=[192, 32],
                    dense_hidden=128, dense_dropout=.1, dense_layer_norm=True, **config))
                with torch.no_grad():
                    for head in model.heads:
                        head[-1].weight.fill_(.02)
                    if isinstance(model, entity_sharing.EntityInputs):
                        model.entity_affine.weight.fill_(.1)
                if isinstance(model, entity_sharing.EntityInputs):
                    x = entity_sharing.append_basin_indices(x, ds["site_index"], ["a", "b"], model.basin_ids)
                expected = dense.predict(model, x, ds)
                cache = extract(model, x, ds, family, expected, latest_fit_maturity="2009-01-02")
                self.assertEqual(cache["threshold_mode"], "unit")
                np.testing.assert_array_equal(cache["threshold"], np.ones((12, 2), dtype=np.float32))
                np.testing.assert_array_equal(stream(ds, cache, family, None, 51)["prediction"], expected)

    def test_actual_scaled_forward_is_captured_and_checkpoint_cutoff_checked(self):
        for family, is_point in (("C", False), ("huber", True)):
            with self.subTest(family=family):
                x, ds = model_examples()
                issue = np.datetime64("2009-01-02")+np.repeat(np.arange(6), 2).astype("timedelta64[D]")
                ds.update(issue=issue, site_index=np.tile(np.arange(2, dtype=np.int64), 6),
                          target_date=issue[:, None]+np.array([1, 7], dtype="timedelta64[D]"))
                model = scaled_api.build_model(specification(
                    normalizer="unit" if is_point else "conditional",
                    risk="huber_R" if is_point else "component_Z", point=is_point))
                gen = torch.Generator().manual_seed(712)
                heads = list(model.heads) if is_point else list(model.center_heads)+list(model.tail_heads)
                with torch.no_grad():
                    for layer in model.scale_readouts:
                        layer.weight.copy_(.1*torch.randn(layer.weight.shape, generator=gen))
                    for head in heads:
                        head[-1].weight.copy_(.03*torch.randn(head[-1].weight.shape, generator=gen))
                expected = scaled_api.predict(model, x, ds)
                cache = extract(model, x, ds, family, expected, latest_fit_maturity="2009-01-02")
                np.testing.assert_array_equal(stream(ds, cache, family, None, 51)["prediction"], expected)
                for j in (0, 1):
                    response_heads = [model.heads[j]] if is_point else [model.center_heads[j], model.tail_heads[j]]
                    for b, head in enumerate(response_heads):
                        with torch.inference_mode():
                            expected_pre = head[-3](torch.from_numpy(cache["earlier"][:, j, b])).numpy()
                        np.testing.assert_allclose(cache["preactivation"][:, j, b], expected_pre, rtol=1e-6, atol=1e-6)
                        np.testing.assert_array_equal(cache["features"][:, j, b],
                            F.silu(torch.from_numpy(cache["preactivation"][:, j, b])).numpy())
                with self.assertRaises(ValueError):
                    extract(model, x, ds, family, expected, latest_fit_maturity="2009-01-03")

    def test_unit_threshold_replays_legacy_updates_and_optimizer(self):
        ds, cache = example(unit=True)
        for old_loss, new_loss in (("point", "point_R"), ("components", "component_Z"), ("huber", "huber_R")):
            with self.subTest(loss=new_loss):
                old = old_stream(ds, cache, "C", NonlinearReadoutSpec(
                    loss=old_loss, learning_rate=1e-4, weight_decay=1., replay_days=365, replay_rows=16), 51)
                new = stream(ds, cache, "C", ScaledNonlinearSpec(loss=new_loss), 51)
                np.testing.assert_array_equal(new["prediction"], old["prediction"])
                self.assertEqual(new["sampling_sha256"], old["sampling_sha256"])
                self.assertEqual(new["basin_update_days"], old["basin_update_days"])
                self.assertEqual(set(new["final_state"]), set(old["final_state"]))
                for key in old["final_state"]:
                    np.testing.assert_array_equal(new["final_state"][key], old["final_state"][key])

    def test_disabled_and_untouched_predictions_keep_original_Q_units(self):
        ds, cache = example()
        source_scale = ds["scale"].copy()
        expected = np.maximum(ds["base"]+ds["scale"]*(cache["threshold"].astype(np.float64)*cache["raw"]), 0.)
        blind = {**ds, "y": np.full_like(ds["y"], np.nan)}
        np.testing.assert_array_equal(stream(blind, cache, "C", None, 51)["prediction"], expected)
        adapted = stream(ds, cache, "C", ScaledNonlinearSpec(), 51)
        for j, lead in enumerate((1, 7)):
            before_feedback = ds["issue"] < ds["issue"].min()+np.timedelta64(lead+2, "D")
            np.testing.assert_array_equal(adapted["prediction"][before_feedback, j], expected[before_feedback, j])
        np.testing.assert_array_equal(ds["scale"], source_scale)

    def test_point_gradient_contains_tau_and_threshold_is_frozen(self):
        output = torch.tensor([[-.4], [.7], [1.2]], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([.2, -.1, .6], dtype=torch.float64)
        tau = torch.tensor([.3, 2., 1.5], dtype=torch.float64, requires_grad=True)
        loss = loss_elements(output, target, tau, "mse", "point_R")
        loss.sum().backward()
        expected = 2*(tau.detach().numpy()*output.detach().numpy()[:, 0]-target.numpy())*tau.detach().numpy()
        np.testing.assert_allclose(output.grad.numpy()[:, 0], expected, rtol=1e-14, atol=1e-14)
        self.assertIsNone(tau.grad)

    def test_not_yet_mature_targets_do_not_change_earlier_forecasts(self):
        ds, cache = example()
        cutoff = np.datetime64("2009-01-14")
        other = {key:value.copy() for key, value in ds.items()}
        hidden = other["target_date"]+np.timedelta64(2, "D") > cutoff
        other["y"][hidden] += 100.
        spec = ScaledNonlinearSpec()
        a, b = stream(ds, cache, "C", spec, 51), stream(other, cache, "C", spec, 51)
        known_prefix = ds["issue"] <= cutoff
        np.testing.assert_array_equal(a["prediction"][known_prefix], b["prediction"][known_prefix])
        self.assertEqual(a["sampling_sha256"], b["sampling_sha256"])
        self.assertGreater(float(np.max(np.abs(a["prediction"][~known_prefix]-b["prediction"][~known_prefix]))), 0.)

    def test_other_lead_scale_and_targets_do_not_change_short_lead(self):
        ds, cache = example()
        other_ds = {key:value.copy() for key, value in ds.items()}
        other_cache = copy.deepcopy(cache)
        other_ds["y"][:, 1] += 10.
        other_cache["threshold"][:, 1] *= 3.
        a = stream(ds, cache, "C", ScaledNonlinearSpec(), 51)
        b = stream(other_ds, other_cache, "C", ScaledNonlinearSpec(), 51)
        np.testing.assert_array_equal(a["prediction"][:, 0], b["prediction"][:, 0])
        for key in a["final_state"]:
            if key.startswith("lead1_"):
                np.testing.assert_array_equal(a["final_state"][key], b["final_state"][key])
        self.assertGreater(float(np.max(np.abs(a["prediction"][:, 1]-b["prediction"][:, 1]))), 0.)

    def test_cache_identity_and_invalid_threshold_are_rejected(self):
        ds, cache = example()
        for key, replacement in (("raw_units", "R"), ("threshold_frozen", False)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                stream(ds, {**cache, key:replacement}, "C", None, 51)
        for value in (0., -1., np.nan, np.inf):
            invalid = copy.deepcopy(cache)
            invalid["threshold"][0, 0] = value
            with self.subTest(threshold=value), self.assertRaises(ValueError):
                stream(ds, invalid, "C", None, 51)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    unittest.main()
