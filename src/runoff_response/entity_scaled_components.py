"""Known-basin representations for the existing frozen-scale objectives.

The eight inputs are the original six features, a saved-order basin index,
and the two frozen scales. FiLM and identity concatenation follow the earlier
entity_sharing implementation. Neither is claimed as an original mechanism.
"""
import numpy as np
import torch
from torch import nn

from . import entity_sharing, output_aligned_components as aligned, scaled_components as scaled
from .online_readout import channel_layout, point
from .scaled_nonlinear_readout import decode_Q, validate


def append_basin_indices(inputs, site_index, data_basin_ids, model_basin_ids):
    if len(inputs) != 7:
        raise ValueError("Require the original six features followed by frozen scales")
    original = entity_sharing.append_basin_indices(
        inputs[:6], site_index, data_basin_ids, model_basin_ids)
    if len(inputs[-1]) != len(original[-1]):
        raise ValueError("Scale and basin rows differ")
    return original + [inputs[-1]]


class BasinScaleInputs:
    def __init__(self, *args, basin_ids, entity_mode="film", entity_rank=8, **kwargs):
        ids = entity_sharing.validate_basin_ids(basin_ids)
        if entity_mode not in ("film", "concat", "none"):
            raise ValueError("Unknown basin representation")
        if isinstance(entity_rank, bool) or not isinstance(entity_rank, int) or entity_rank < 1:
            raise ValueError("A positive integer rank is required")
        super().__init__(*args, **kwargs)
        self.basin_ids, self.entity_mode, self.entity_rank = ids, entity_mode, entity_rank
        if entity_mode == "none":
            return
        # Preserve the existing encoder, response heads and scale-readout RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed() + 40501)
            self.basin_embedding = nn.Embedding(len(ids), entity_rank)
            nn.init.normal_(self.basin_embedding.weight, std=.1)
            if entity_mode == "film":
                self.entity_affine = nn.Linear(entity_rank, 64, bias=False)
                nn.init.zeros_(self.entity_affine.weight)
            else:
                count = 4 if hasattr(self, "center_heads") else 2
                self.identity_readouts = nn.ModuleList([
                    nn.Linear(entity_rank, self.widths[0], bias=False) for _ in range(count)])
                for layer in self.identity_readouts:
                    nn.init.zeros_(layer.weight)

    def _conditioned_head(self, head, features, log_scales, embedding, index):
        value = head[0](features) + self.scale_readouts[index](log_scales)
        if self.entity_mode == "concat":
            value = value + self.identity_readouts[index](embedding)
        for layer in head[1:]:
            value = layer(value)
        return value

    def forward(self, sequence, state, season, path1, path7, base_state, basin_index, scales):
        if (basin_index.ndim != 1 or len(basin_index) != len(sequence)
                or basin_index.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
            raise ValueError("One integer basin index is required per row")
        index = basin_index.to(torch.int64)
        if not len(index) or int(index.min()) < 0 or int(index.max()) >= len(self.basin_ids):
            raise ValueError("The basin identity has no fitted parameter")
        self.threshold(scales)
        if self.entity_mode == "none":
            return super().forward(sequence, state, season, path1, path7, base_state, scales)
        hidden = self.encoder(sequence)[1][0][-1]
        embedding = self.basin_embedding(index)
        if self.entity_mode == "film":
            scale, shift = self.entity_affine(embedding).chunk(2, dim=-1)
            hidden = hidden * (1. + torch.tanh(scale)) + torch.tanh(shift)
        history = torch.cat((hidden, state), dim=1)
        log_scales = torch.log(scales.detach())
        outputs = []
        for j, weather in enumerate((path1, path7)):
            features = torch.cat((history, season[:, j], base_state[:, j], weather), dim=1)
            if hasattr(self, "center_heads"):
                center = self._conditioned_head(self.center_heads[j], features, log_scales[:, j], embedding, j)
                tail = self._conditioned_head(self.tail_heads[j], features, log_scales[:, j], embedding, j + 2)
                outputs.append(torch.cat((center, tail), dim=-1))
            else:
                outputs.append(self._conditioned_head(self.heads[j], features, log_scales[:, j], embedding, j))
        return torch.stack(outputs, dim=1)

    def specification(self):
        original = super().specification()
        return dict(original, family="basin_" + original["family"],
                    basin_ids=list(self.basin_ids), entity_mode=self.entity_mode,
                    entity_rank=self.entity_rank, information="forecast")


class EntityScaledConditional(BasinScaleInputs, scaled.ScaledConditional):
    pass


class EntityScaledAligned(BasinScaleInputs, aligned.OutputAlignedConditional):
    pass


class EntityScaledPoint(BasinScaleInputs, scaled.ScaledPoint):
    pass


CLASSES = dict(basin_scale_conditional=EntityScaledConditional,
               basin_output_aligned_scale_conditional=EntityScaledAligned,
               basin_scale_response=EntityScaledPoint)


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") not in CLASSES:
        raise ValueError("Declare a combined basin/scale model family explicitly")
    cls = CLASSES[spec.pop("family")]
    if spec.pop("backbone", "dense_history") != "dense_history" or spec.pop("information", "forecast") != "forecast":
        raise ValueError("Retain the dense history and issued-weather information")
    return cls(**spec)


training_targets = aligned.training_targets
loss_elements = aligned.loss_elements
train_epoch = aligned.train_epoch
predict = scaled.predict


def verify_inference_contract(model, inputs, ds):
    if not isinstance(model, BasinScaleInputs) or len(inputs) != 8:
        raise ValueError("An explicit eight-input combined model is required")
    sample = [value[:128].clone() for value in inputs]
    model.eval()
    with torch.inference_mode():
        before = model(*sample)
        changed = [value.clone() for value in sample]
        changed[2][:, 1] += 19.
        changed[4] *= -9.
        changed[5][:, 1] += 13.
        changed[7][:, 1] *= 7.
        if not torch.equal(before[:, 0], model(*changed)[:, 0]):
            raise AssertionError("D+1 uses another lead's exclusive features")
        if not torch.equal(model.threshold(sample[-1])[:, 0], model.threshold(changed[-1])[:, 0]):
            raise AssertionError("D+1 decoding uses another lead's scale")
    small = {key: value[:128] for key, value in ds.items()}
    expected = predict(model, sample, small)
    changed_labels = dict(small, y=np.full_like(small["y"], np.nan),
                          q90=np.full_like(small["q90"], -99.))
    np.testing.assert_array_equal(expected, predict(model, sample, changed_labels))
    return dict(eight_input_contract=True, d1_prefix_and_scale_isolated=True,
                inference_independent_of_labels=True, entity_mode=model.entity_mode,
                entity_rank=model.entity_rank, known_basins=len(model.basin_ids),
                unseen_basin_transfer_claim=False, normalizer=model.normalizer,
                scale_risk=model.scale_risk, context_length=model.context_length)


def extract_cache(model, inputs, ds, family, expected, *, latest_fit_maturity, guard=None):
    """Capture the same response layers under the new eight-input contract.

    The response/feedback representation and Q arithmetic follow
    independent_forecast_cache. All rows use the original 256-row batches.
    """
    n = len(ds["issue"])
    cutoff = np.datetime64(latest_fit_maturity, "D")
    if (not isinstance(model, BasinScaleInputs) or len(inputs) != 8
            or not n or any(len(value) != n for value in inputs)
            or np.isnat(cutoff) or cutoff > np.min(ds["issue"])):
        raise ValueError("Aligned eight-input rows and a mature checkpoint are required")
    layout = channel_layout(family)
    if family not in ("C", "product", "huber"):
        raise ValueError("Only the declared component and Huber heads use this contract")
    captured, weights, handles = {}, {}, []
    widths = None

    def hook(key):
        def receive(module, args):
            if key in captured:
                raise ValueError("A response layer was called twice")
            captured[key] = args[0]
        return receive

    try:
        for j in (0, 1):
            heads = [model.center_heads[j], model.tail_heads[j]] if len(layout) == 2 else [model.heads[j]]
            for b, (head, channels) in enumerate(zip(heads, layout)):
                if not (len(head) == 5 and isinstance(head[-3], nn.Linear)
                        and isinstance(head[-2], nn.SiLU) and isinstance(head[-1], nn.Linear)
                        and head[-1].out_features == channels and head[-1].in_features == head[-3].out_features):
                    raise ValueError("The existing two-hidden-layer response head is required")
                current = (head[-3].in_features, head[-3].out_features)
                if widths is None:
                    widths = current
                if current != widths:
                    raise ValueError("Response widths differ across branches")
                for name, layer in (("earlier", head[-3]), ("preactivation", head[-2]), ("features", head[-1])):
                    handles.append(layer.register_forward_pre_hook(hook((j, b, name))))
                weights[f"{j}_{b}"] = head[-1].weight.detach().cpu().numpy().copy()
        branches = len(layout)
        result = dict(earlier=np.empty((n, 2, branches, widths[0]), np.float32),
            preactivation=np.empty((n, 2, branches, widths[1]), np.float32),
            features=np.empty((n, 2, branches, widths[1]), np.float32),
            logits=np.empty((n, 2, sum(layout)), np.float32), raw=np.empty((n, 2), np.float64),
            threshold=np.empty((n, 2), np.float32), output_weights=weights,
            raw_units="Z", threshold_frozen=True, family=family,
            latest_fit_maturity=str(cutoff), common_count=n,
            threshold_mode=model.normalizer, entity_conditioned=model.entity_mode != "none",
            entity_mode=model.entity_mode, explicit_input_count=8, batch_sections=[n, 0])
        model.eval()
        with torch.inference_mode():
            for start in range(0, n, 256):
                stop = min(start + 256, n)
                batch = [value[start:stop] for value in inputs]
                captured.clear()
                raw = model(*batch)
                result["logits"][start:stop] = raw.numpy()
                result["raw"][start:stop] = point(raw, family).numpy().astype(np.float64)
                result["threshold"][start:stop] = model.threshold(batch[-1]).numpy()
                for j in (0, 1):
                    for b in range(branches):
                        for name in ("earlier", "preactivation", "features"):
                            value = captured[j, b, name]
                            if value.dtype != torch.float32:
                                raise ValueError("Preserve float32 response features")
                            result[name][start:stop, j, b] = value.numpy()
                if guard is not None:
                    guard.check()
        validate(ds, result, family)
        np.testing.assert_array_equal(decode_Q(ds, result["raw"], result["threshold"]), expected)
        result["original_prediction_bitwise_replayed"] = True
        return result
    finally:
        for handle in handles:
            handle.remove()
