"""Numerical contracts for coordinate/projection changes and their controls."""
import io
import math
import unittest

import numpy as np
import torch

from runoff_response import output_aligned_components as api
from runoff_response import coupled_scaled_components as prior, scaled_components as base
from test_scaled_components import examples, specification


def spec(coordinate="R", projected=True, coefficient=.1, point_only=False):
    return dict(specification(), family="output_aligned_scale_conditional",
                kind="product_mse" if point_only else "conditional",
                scale_risk="point_"+coordinate if point_only else "component_Z",
                point_coordinate=coordinate, project_nonnegative=projected,
                point_coefficient=1. if point_only else coefficient)


class OutputAlignedTests(unittest.TestCase):
    def test_known_losses_below_and_above_forecast_boundary(self):
        # u=0, p=(.5,.25,.25), mu=(2,3), so e=-.25.
        raw = torch.tensor([0., math.log(.5), math.log(.25), math.log(.25),
                            math.log(math.expm1(2.)), math.log(math.expm1(3.))], dtype=torch.float64)
        raw = raw.repeat(3, 2, 1).requires_grad_()
        scales = torch.ones(3, 2, 2, dtype=torch.float64)
        scales[..., 0] = torch.tensor([2., .5, 1.], dtype=torch.float64)[:, None]
        residual = torch.tensor([3., -2., 0.], dtype=torch.float64)[:, None].repeat(1, 2)
        lower = torch.tensor([-.2, -3., -.5], dtype=torch.float64)[:, None].repeat(1, 2)
        target = torch.stack((residual, lower), -1)
        component = torch.tensor([1+math.log(4)+2.25, 1+math.log(4), math.log(2)], dtype=torch.float64)[:, None].repeat(1, 2)
        for coordinate, values in (("R", [10.24, 3.515625, .0625]), ("Z", [2.56, 14.0625, .0625])):
            expected = torch.tensor(values, dtype=torch.float64)[:, None].repeat(1, 2)
            point = api.loss_elements(api.build_model(spec(coordinate, point_only=True)), raw, target, scales)
            joint = api.loss_elements(api.build_model(spec(coordinate)), raw, target, scales)
            torch.testing.assert_close(point, expected, rtol=1e-13, atol=1e-13)
            torch.testing.assert_close(joint, component+.1*expected, rtol=1e-13, atol=1e-13)
            gp, = torch.autograd.grad(point.sum(), raw, retain_graph=True)
            gj, = torch.autograd.grad(joint.sum(), raw, retain_graph=True)
            torch.testing.assert_close(gp[0], torch.zeros_like(gp[0]), rtol=0, atol=0)
            self.assertGreater(float(gj[0].norm()), 0.)

    def test_zero_and_unprojected_R_recover_original_updates(self):
        x, ds = examples()
        for coefficient in (0., .1):
            old_spec = specification() if coefficient == 0 else dict(specification(), family="coupled_scale_conditional", point_coefficient=.1)
            old_api = base if coefficient == 0 else prior
            torch.manual_seed(778); a = old_api.build_model(old_spec)
            torch.manual_seed(778); b = api.build_model(spec(projected=False, coefficient=coefficient))
            for key, val in a.state_dict().items():
                torch.testing.assert_close(val, b.state_dict()[key], rtol=0, atol=0)
            with torch.no_grad():
                for head in a.center_heads: head[-1].weight.fill_(.02)
                for head in a.tail_heads: head[-1].weight.fill_(.03)
            b.load_state_dict(a.state_dict())
            np.testing.assert_array_equal(old_api.predict(a, x, ds), api.predict(b, x, ds))
            oa = torch.optim.AdamW(a.parameters(), lr=.003, weight_decay=1e-4)
            ob = torch.optim.AdamW(b.parameters(), lr=.003, weight_decay=1e-4)
            a.train(); b.train(); state = torch.get_rng_state()
            la = old_api.loss_elements(a, a(*x), old_api.training_targets(ds, a), x[-1]).mean()
            la.backward(); torch.set_rng_state(state)
            lb = api.loss_elements(b, b(*x), api.training_targets(ds, b), x[-1]).mean()
            lb.backward()
            torch.testing.assert_close(la, lb, rtol=0, atol=0)
            for pa, pb in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(pa.grad, pb.grad, rtol=0, atol=0)
            torch.nn.utils.clip_grad_norm_(a.parameters(), 1.)
            torch.nn.utils.clip_grad_norm_(b.parameters(), 1.)
            oa.step(); ob.step()
            for pa, pb in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(pa, pb, rtol=0, atol=0)

    def test_boundary_uses_model_derivative(self):
        raw = torch.zeros(2, 2, 6, dtype=torch.float64, requires_grad=True)
        target = torch.stack((torch.ones(2, 2), torch.zeros(2, 2)), -1).double()
        scales = torch.ones(2, 2, 2, dtype=torch.float64)
        unprojected = api.loss_elements(api.build_model(spec(projected=False, point_only=True)), raw, target, scales)
        projected = api.loss_elements(api.build_model(spec(point_only=True)), raw, target, scales)
        gu, = torch.autograd.grad(unprojected.sum(), raw, retain_graph=True)
        gp, = torch.autograd.grad(projected.sum(), raw)
        torch.testing.assert_close(projected, unprojected, rtol=0, atol=0)
        torch.testing.assert_close(gp, gu, rtol=0, atol=0)
        self.assertLess(float(gp[0, 0, 0]), 0.)

    def test_frozen_scale_inference_and_roundtrip(self):
        for coordinate, projected, point in (("Z", False, False), ("R", True, False),
                                              ("Z", True, False), ("R", True, True), ("Z", True, True)):
            x, ds = examples(); x[-1].requires_grad_()
            model = api.build_model(spec(coordinate, projected, point_only=point))
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            for _ in range(2):
                optimizer.zero_grad()
                loss = api.loss_elements(model, model(*x), api.training_targets(ds, model), x[-1]).mean()
                loss.backward(); optimizer.step()
            self.assertIsNone(x[-1].grad)
            api.verify_inference_contract(model, x, ds)
            stream = io.BytesIO()
            torch.save(dict(spec=model.specification(), state=model.state_dict()), stream)
            stream.seek(0); value = torch.load(stream, weights_only=True)
            other = api.build_model(value["spec"]); other.load_state_dict(value["state"])
            np.testing.assert_array_equal(api.predict(model, x, ds), api.predict(other, x, ds))


if __name__ == "__main__":
    unittest.main()
