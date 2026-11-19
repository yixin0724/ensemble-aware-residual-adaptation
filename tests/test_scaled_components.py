"""Threshold reconstruction, risk identity, gradients, and issue-time contracts."""
import copy
import io
import unittest

import numpy as np
import torch

from runoff_response import conditional, dense, scaled_components as api


def specification(normalizer="conditional", risk="component_Z", point=False):
    return dict(family="scale_response" if point else "scale_conditional",
        kind="plain_huber" if point else ("conditional" if risk.startswith("component") else "product_mse"),
        context_length=128, widths=[192, 32] if point else [96, 32],
        dense_hidden=128, dense_dropout=.1, dense_layer_norm=True,
        normalizer=normalizer, scale_risk=risk)


def examples():
    gen = torch.Generator().manual_seed(608)
    x = [torch.randn(12, 128, 6, generator=gen), torch.randn(12, 77, generator=gen),
         torch.randn(12, 2, 4, generator=gen), torch.randn(12, 14, generator=gen),
         torch.randn(12, 26, generator=gen), torch.randn(12, 2, 3, generator=gen),
         torch.exp(torch.randn(12, 2, 2, generator=gen))]
    x[0][..., 3:] = (x[0][..., 3:] > 0).float()
    ds = dict(base=np.full((12, 2), 4.), scale=np.ones((12, 2)),
              y=np.linspace(.1, 9., 24).reshape(12, 2), q90=np.full((12, 2), 7.))
    return x, ds


class ScaledComponentTests(unittest.TestCase):
    def test_unit_scale_recovers_original_function_and_loss(self):
        spec = specification("unit", "component_Z")
        torch.manual_seed(777)
        model = api.build_model(spec)
        old_spec = {k: v for k, v in spec.items() if k not in ("normalizer", "scale_risk")}
        old_spec["family"] = "conditional"
        torch.manual_seed(777)
        old = dense.build_model(old_spec)
        # Use the same nontrivial output function, so the test is not just zero initialization.
        with torch.no_grad():
            for head in old.center_heads:
                head[-1].weight.fill_(.02)
            for head in old.tail_heads:
                head[-1].weight.fill_(.03)
            own = model.state_dict()
            for key, value in old.state_dict().items():
                own[key].copy_(value)
        x, ds = examples()
        x[-1] = torch.ones_like(x[-1])
        model.eval(); old.eval()
        raw = model(*x)
        torch.testing.assert_close(raw, old(*x[:-1]), rtol=0, atol=0)
        target = api.training_targets(ds, model)
        torch.testing.assert_close(api.loss_elements(model, raw, target, x[-1]),
            conditional.loss_elements(raw, target, "conditional"), rtol=0, atol=0)
        np.testing.assert_array_equal(api.predict(model, x, ds), dense.predict(old, x[:-1], ds))

    def test_reconstruction_and_original_unit_point_risk_gradients(self):
        residual = torch.linspace(-5, 6, 24, dtype=torch.float64).reshape(12, 2)
        scales = torch.exp(torch.linspace(-3, 3, 48, dtype=torch.float64).reshape(12, 2, 2))
        tau = scales[..., 0]
        z = residual/tau
        reconstruction = tau*(z.clamp(-1, 1) + (z-1).clamp_min(0) - (-z-1).clamp_min(0))
        torch.testing.assert_close(reconstruction, residual, atol=1e-12, rtol=1e-12)
        raw = torch.linspace(-2, 2, 144, dtype=torch.float64).reshape(12, 2, 6).requires_grad_()
        one = api.build_model(specification(risk="point_R"))
        two = api.build_model(specification(risk="point_Z"))
        a = api.loss_elements(one, raw, residual, scales)
        b = tau.square()*api.loss_elements(two, raw, residual, scales)
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-12)
        da, = torch.autograd.grad(a.sum(), raw, retain_graph=True)
        db, = torch.autograd.grad(b.sum(), raw)
        torch.testing.assert_close(da, db, atol=1e-11, rtol=1e-12)

    def test_scale_is_frozen_in_features_and_objective(self):
        model = api.build_model(specification(risk="component_raw"))
        x, ds = examples()
        x[-1].requires_grad_()
        raw = model(*x)
        loss = api.loss_elements(model, raw, api.training_targets(ds, model), x[-1]).mean()
        loss.backward()
        self.assertIsNone(x[-1].grad)
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(all(bool(torch.isfinite(v).all()) for v in gradients))
        self.assertGreater(sum(float(v.abs().sum()) for v in gradients), 0.)

    def test_all_declared_heads_train_and_preserve_contract(self):
        settings = [("unit", "component_Z", False), ("station", "component_Z", False),
                    ("conditional", "component_Z", False), ("conditional", "component_raw", False),
                    ("conditional", "point_R", False), ("conditional", "point_Z", False),
                    ("unit", "huber_R", True)]
        x, ds = examples()
        for normalizer, risk, point in settings:
            with self.subTest(normalizer=normalizer, risk=risk):
                torch.manual_seed(990)
                model = api.build_model(specification(normalizer, risk, point))
                np.testing.assert_array_equal(api.predict(model, x, ds), ds["base"])
                opt = torch.optim.AdamW(model.parameters(), lr=.001)
                for _ in range(2):
                    opt.zero_grad()
                    loss = api.loss_elements(model, model(*x), api.training_targets(ds, model), x[-1]).mean()
                    loss.backward(); opt.step()
                api.verify_inference_contract(model, x, ds)
                np.testing.assert_allclose(api.predict(model, x, ds, batch=3), api.predict(model, x, ds), rtol=2e-6, atol=2e-6)
                payload = io.BytesIO()
                torch.save(dict(spec=model.specification(), state=model.state_dict()), payload)
                payload.seek(0)
                saved = torch.load(payload, weights_only=True)
                other = api.build_model(saved["spec"]); other.load_state_dict(saved["state"])
                np.testing.assert_array_equal(api.predict(model, x, ds), api.predict(other, x, ds))

    def test_capacity_initialization_and_invalid_scales(self):
        torch.manual_seed(902)
        a = api.build_model(specification(risk="component_Z"))
        torch.manual_seed(902)
        b = api.build_model(specification(risk="point_R"))
        self.assertEqual(sum(p.numel() for p in a.parameters()), sum(p.numel() for p in b.parameters()))
        for key, value in a.state_dict().items():
            torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)
        x, _ = examples()
        x[-1][0, 0, 0] = 0
        with self.assertRaises(ValueError):
            a(*x)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
