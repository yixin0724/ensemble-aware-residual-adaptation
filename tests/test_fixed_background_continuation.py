"""Analytic gradient, inference, and evaluation contracts on artificial data."""
import unittest

import numpy as np
import torch

from runoff_response import fixed_background_continuation as api
from runoff_response import output_aligned_components, scaled_components
from test_scaled_components import examples, specification


class FixedBackgroundTests(unittest.TestCase):
    def fixture(self):
        p = torch.tensor([[[4., 2.], [3., 5.]], [[3., 6.], [1., 8.]],
                          [[2., 4.], [2., 3.]]], dtype=torch.float64, requires_grad=True)
        initial = p.detach() + torch.tensor([-.5, .25, 1.], dtype=torch.float64)[:, None, None]
        background = torch.tensor([[[8., 9.], [1., 2.]], [[6., 3.], [7., 4.]]], dtype=torch.float64)
        y = torch.tensor([[3., 8.], [6., 2.]], dtype=torch.float64)
        scale = torch.tensor([[.5, 2.], [4., 3.]], dtype=torch.float64)
        return p, initial, background, y, scale

    def test_complete_risk_gradient_and_change_identity(self):
        p, initial, background, y, scale = self.fixture()
        terms = api.risk_terms(p, initial, background, y, scale, rho=1.)
        gradient, = torch.autograd.grad(terms["loss_elements"].sum(), p)
        expected = (2. * (terms["prediction"].detach() - y)[None] / (9. * scale[None].square())
                    + 2. * (p.detach() - initial) / (27. * scale[None].square()))
        torch.testing.assert_close(gradient, expected, rtol=2e-14, atol=2e-14)
        delta = terms["loss_elements"] - terms["initial_full_risk"]
        identity = (terms["cross_term"] + 2. * terms["output_change_square"]
                    + terms["member_change_disagreement"])
        torch.testing.assert_close(delta, identity, rtol=2e-13, atol=2e-13)
        self.assertTrue(bool((terms["prediction"] >= background.sum(0) / 3.).all()))

    def test_isolated_control_has_same_curvature_and_background_changes_gradient(self):
        p, initial, background, y, scale = self.fixture()
        full = api.risk_terms(p, initial, background, y, scale, objective="full")
        isolated = api.risk_terms(p, initial, background, y, scale, objective="isolated")
        gf, = torch.autograd.grad(full["loss_elements"].sum(), p, create_graph=True)
        gi, = torch.autograd.grad(isolated["loss_elements"].sum(), p, create_graph=True)
        expected = 2. * (background.sum(0) - 2. * y)[None] / (27. * scale[None].square())
        torch.testing.assert_close(gf - gi, expected.expand_as(p), rtol=2e-13, atol=2e-13)
        direction = torch.arange(p.numel(), dtype=torch.float64).reshape_as(p) / 7.
        hf, = torch.autograd.grad((gf * direction).sum(), p)
        hi, = torch.autograd.grad((gi * direction).sum(), p)
        torch.testing.assert_close(hf, hi, rtol=2e-13, atol=2e-13)

    def test_zero_update_and_fixed_arrays_receive_no_gradient(self):
        p, _, background, y, scale = self.fixture()
        initial = p.detach().clone().requires_grad_()
        for value in (background, y, scale):
            value.requires_grad_()
        terms = api.risk_terms(p, initial, background, y, scale)
        for name in ("anchor_penalty", "cross_term", "output_change_square", "member_change_disagreement"):
            torch.testing.assert_close(terms[name], torch.zeros_like(y), rtol=0, atol=0)
        terms["loss_elements"].sum().backward()
        self.assertIsNotNone(p.grad)
        for value in (initial, background, y, scale):
            self.assertIsNone(value.grad)

    def test_decoder_matches_established_C_R_Z_inference_with_nonunit_scales(self):
        inputs, ds = examples()
        ds["scale"] = np.exp(np.linspace(-2, 2, 24)).reshape(12, 2)
        for coordinate in ("C", "R", "Z"):
            torch.manual_seed(1401)
            if coordinate == "C":
                model = scaled_components.build_model(specification())
            else:
                model = output_aligned_components.build_model(dict(
                    specification(risk="point_" + coordinate),
                    family="output_aligned_scale_conditional", point_coordinate=coordinate,
                    project_nonnegative=True, point_coefficient=1.))
            with torch.no_grad():
                for head in (*model.center_heads, *model.tail_heads):
                    head[-1].weight.normal_(std=.2)
            model.eval()
            reference = scaled_components.predict(model, inputs, ds)
            scales = inputs[-1].clone().requires_grad_()
            point = api.decoded_point(model, [*inputs[:-1], scales],
                                      torch.from_numpy(ds["base"]), torch.from_numpy(ds["scale"]))
            np.testing.assert_array_equal(point.detach().numpy(), reference)
            point.sum().backward()
            self.assertIsNone(scales.grad)
            # The forward path has no target argument and D+1 remains isolated.
            changed = [x.clone() for x in inputs]
            changed[2][:, 1] += 11.
            changed[4] *= -9.
            changed[5][:, 1] += 13.
            changed[6][:, 1] *= 5.
            other = api.decoded_point(model, changed, torch.from_numpy(ds["base"]),
                                      torch.from_numpy(ds["scale"]))
            torch.testing.assert_close(point[:, 0], other[:, 0], rtol=0, atol=0)

    def test_projection_below_and_at_zero_and_readout_scope(self):
        inputs, ds = examples()
        model = scaled_components.build_model(specification())
        selected = api.configure_trainable(model, "readout")
        self.assertEqual(len(selected), 8)
        self.assertTrue(all(name.startswith(("center_heads.", "tail_heads.")) for name in selected))
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 396)
        zero = torch.zeros((12, 2), dtype=torch.float64)
        point = api.decoded_point(model, inputs, zero, torch.from_numpy(ds["scale"]))
        point.sum().backward()
        # All heads start at zero correction; the boundary uses the model derivative.
        self.assertGreater(float(model.center_heads[0][-1].bias.grad.abs().sum()), 0.)
        with torch.no_grad():
            for head in model.center_heads:
                head[-1].bias.fill_(-10.)
        model.zero_grad(set_to_none=True)
        point = api.decoded_point(model, inputs, zero, torch.from_numpy(ds["scale"]))
        point.sum().backward()
        torch.testing.assert_close(point, zero, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None or not bool(p.grad.any()) for p in model.parameters()))
        api.configure_trainable(model, "all")
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertFalse(model.training)

    def test_equal_basin_weights_with_different_lead_support(self):
        site = np.array([0, 0, 1, 1, 1])
        valid = np.array([[1, 1], [0, 1], [1, 0], [1, 1], [1, 0]], dtype=bool)
        values = np.arange(10).reshape(5, 2)
        weight = api.basin_lead_weights(site, valid)
        expected = np.mean([values[(site == s) & valid[:, j], j].mean()
                            for s in (0, 1) for j in (0, 1)])
        self.assertAlmostEqual(float((values * weight).mean()), float(expected))
        self.assertTrue((weight[~valid] == 0).all())
        with self.assertRaises(ValueError):
            api.basin_lead_weights(site, np.zeros_like(valid))

    def test_invalid_coordinates_and_training_dropout_are_rejected(self):
        p, initial, background, y, scale = self.fixture()
        for bad in (torch.zeros_like(scale), -scale, scale.float()):
            with self.assertRaises(ValueError):
                api.risk_terms(p, initial, background, y, bad)
        with self.assertRaises(ValueError):
            api.risk_terms(p, initial, background, y, scale, rho=-1.)
        inputs, ds = examples()
        with self.assertRaises(ValueError):
            api.decoded_point(scaled_components.build_model(specification()), inputs,
                              torch.from_numpy(ds["base"]), torch.from_numpy(ds["scale"]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
