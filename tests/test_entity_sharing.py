"""Information, identity, function and optimization contracts for partial sharing."""
import io
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from runoff_response import dense, entity_sharing as api
from test_conditional import DummyGuard, small_data

BASE = dict(family="conditional", kind="conditional", context_length=128,
            widths=[96, 32], dense_hidden=128, dense_dropout=.1, dense_layer_norm=True)
IDS = ["01000000", "02000000", "03000000"]


def inputs_and_data():
    ds, inputs = small_data()
    inputs[0] = inputs[0].repeat(1, 2, 1)
    ds["site_index"] = (np.arange(len(ds["y"])) % 3).astype(np.int16)
    return ds, inputs


def specification(mode="film", kind="conditional"):
    return {**BASE, "family": "entity_conditional", "kind": kind, "basin_ids": IDS,
            "entity_mode": mode, "entity_rank": 8}


class EntitySharingContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_string_mapping_preserves_permuted_dataset_identity_and_narrow_integer_indices(self):
        ds, inputs = inputs_and_data()
        expected = api.append_basin_indices(inputs, ds["site_index"], IDS, IDS)
        permutation = np.array([2, 0, 1])
        reordered = [IDS[i] for i in permutation]
        remapped = np.argsort(permutation)[ds["site_index"]].astype(np.int16)
        actual = api.append_basin_indices(inputs, remapped, reordered, IDS)
        torch.testing.assert_close(actual[-1], expected[-1], rtol=0, atol=0)
        self.assertEqual(actual[-1].dtype, torch.int64)
        with self.assertRaises(ValueError):
            api.append_basin_indices(inputs, ds["site_index"], IDS, IDS[:2])
        for bad in (["01000000", "01000000"], [1000000], [" bad"], []):
            with self.assertRaises(ValueError): api.validate_basin_ids(bad)

    def test_zero_adjustment_preserves_original_after_nonzero_shared_parameters(self):
        ds, inputs = inputs_and_data()
        torch.manual_seed(4501); original = dense.build_model(BASE)
        with torch.no_grad():
            for head in list(original.center_heads)+list(original.tail_heads):
                head[-1].weight.normal_(std=.05)
        original.eval()
        for mode in api.MODES:
            torch.manual_seed(4501); model = api.build_model(specification(mode))
            missing = model.load_state_dict(original.state_dict(), strict=False).missing_keys
            self.assertTrue(all(k.startswith(("basin_embedding", "entity_affine", "identity_readouts")) for k in missing))
            model.eval(); extended = api.append_basin_indices(inputs, ds["site_index"], IDS, model.basin_ids)
            torch.testing.assert_close(original(*inputs), model(*extended), rtol=0, atol=0)
            np.testing.assert_array_equal(dense.predict(original, inputs, ds), api.predict(model, extended, ds))

    def test_none_mode_preserves_two_original_optimizer_updates(self):
        ds, inputs = inputs_and_data(); extended = api.append_basin_indices(inputs, ds["site_index"], IDS, IDS)
        torch.manual_seed(4502); old = dense.build_model(BASE)
        torch.manual_seed(4502); new = api.build_model(specification("none"))
        op = [torch.optim.AdamW(m.parameters(), lr=.003, weight_decay=1e-4) for m in (old, new)]
        for step in range(2):
            for i, (m, x) in enumerate(((old, inputs), (new, extended))):
                torch.manual_seed(4503+step)
                api.train_epoch(m, op[i], x, api.training_targets(ds, m), torch.ones(len(ds["y"])),
                    np.random.default_rng(4504+step), DummyGuard())
        for key, value in old.state_dict().items():
            torch.testing.assert_close(value, new.state_dict()[key], rtol=0, atol=0)

    def test_component_and_product_parameters_are_identical(self):
        for mode in ("film", "concat"):
            torch.manual_seed(4505); component = api.build_model(specification(mode))
            torch.manual_seed(4505); product = api.build_model(specification(mode, "product_mse"))
            self.assertEqual(sum(p.numel() for p in component.parameters()), sum(p.numel() for p in product.parameters()))
            for key, value in component.state_dict().items():
                torch.testing.assert_close(value, product.state_dict()[key], rtol=0, atol=0)

    def test_concat_is_an_ordinary_affine_identity_input_and_has_no_inactive_parameters(self):
        model = api.build_model(specification("concat")); model.eval()
        features, embedding = torch.randn(5, 130), torch.randn(5, 8)
        with torch.no_grad():
            model.identity_readouts[0].weight.normal_(std=.03)
            model.center_heads[0][-1].weight.normal_(std=.05)
        head = model.center_heads[0]
        direct = torch.nn.functional.linear(torch.cat((features, embedding), dim=1),
            torch.cat((head[0].weight, model.identity_readouts[0].weight), dim=1), head[0].bias)
        for layer in head[1:]: direct = layer(direct)
        torch.testing.assert_close(direct, model._readout(head, features, embedding, 0), rtol=2e-6, atol=2e-7)
        ds, inputs = inputs_and_data(); extended = api.append_basin_indices(inputs, ds["site_index"], IDS, IDS)
        for mode in ("film", "concat"):
            torch.manual_seed(4506); model = api.build_model(specification(mode))
            optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=1e-4)
            for step in range(4):
                api.train_epoch(model, optimizer, extended, api.training_targets(ds, model),
                    torch.ones(len(ds["y"])), np.random.default_rng(4506+step), DummyGuard())
            for name, parameter in model.named_parameters():
                if name.startswith(("basin_embedding", "entity_affine", "identity_readouts")):
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertGreater(float(parameter.grad.abs().sum()), 0., name)
            model.eval()
            changed = [x.clone() for x in extended]; changed[-1][:] = (changed[-1]+1) % 3
            self.assertGreater(float((model(*extended)-model(*changed)).abs().sum().detach()), 0.)

    def test_saved_model_information_contract_and_batch_row_independence(self):
        ds, inputs = inputs_and_data()
        for mode in ("film", "concat"):
            specs = [specification(mode), {**specification(mode), "family": "entity_response",
                     "kind": "plain_huber", "widths": [192,32], "architecture": "shared"}]
            for spec in specs:
                torch.manual_seed(4507); model = api.build_model(spec)
                extended = api.append_basin_indices(inputs, ds["site_index"], IDS, model.basin_ids)
                np.testing.assert_array_equal(api.predict(model, extended, ds), ds["base"])
                optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
                for step in range(3):
                    api.train_epoch(model, optimizer, extended, api.training_targets(ds, model),
                        torch.ones(len(ds["y"])), np.random.default_rng(4507+step), DummyGuard())
                self.assertTrue(api.verify_inference_contract(model, extended, ds)["d1_prefix_isolated"])
                buffer = io.BytesIO(); torch.save(dict(model=model.specification(), state=model.state_dict()), buffer)
                buffer.seek(0); saved = torch.load(buffer, weights_only=True)
                restored = api.build_model(saved["model"]); restored.load_state_dict(saved["state"])
                np.testing.assert_array_equal(api.predict(model, extended, ds), api.predict(restored, extended, ds))
                baseline = model(*extended); changed = [x.clone() for x in extended]
                changed[0][0] *= -19.; changed[-1][0] = (changed[-1][0]+1) % 3
                torch.testing.assert_close(baseline[1:], model(*changed)[1:], rtol=0, atol=0)

    def test_reject_invalid_forward_id_and_specification(self):
        ds, inputs = inputs_and_data(); model = api.build_model(specification())
        for index in (torch.zeros(12), torch.full((12,), 3), torch.full((12,), -1), torch.zeros((12,1), dtype=torch.long)):
            with self.assertRaises(ValueError): model(*inputs, index)
        for extra in (dict(entity_rank=True), dict(entity_rank=0), dict(entity_mode="unknown"), dict(information="future_observed")):
            with self.assertRaises(ValueError): api.build_model({**specification(), **extra})


if __name__ == "__main__":
    unittest.main()
