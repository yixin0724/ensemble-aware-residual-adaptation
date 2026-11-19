"""Endpoint-only shared responses with the original six weather summaries.

The summaries are frozen input features, not new meteorological information.
Both shared branches receive a zero-initialized projection of these features.
Intermediate slots exist only to preserve the preceding endpoint training graph;
their returned zeros are placeholders, never intermediate runoff predictions.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import shared_future as previous

ENDPOINTS, MIDDLE = previous.ENDPOINTS, previous.MIDDLE
LEADS = previous.LEADS
canonical_weather = previous.canonical_weather
training_targets = previous.training_targets
predict = previous.predict
loss_elements = previous.loss_elements


def endpoint_summaries(ds):
    """Copy original rounded, standardized features without recomputing them."""
    n = len(ds["issue"])
    if ds["path1"].shape != (n, 14) or ds["path7"].shape != (n, 26):
        raise ValueError("Expected the original endpoint weather feature arrays")
    result = np.zeros((n, 7, 6), dtype=np.float32)
    result[:, ENDPOINTS] = np.stack((ds["path1"][:, :6], ds["path7"][:, :6]), axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Finite placeholders must accompany issuance masks")
    return result


class SharedEndpointSummary(previous.SharedFutureComponents):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Do not change the existing initialization or the subsequent dropout RNG.
        with torch.random.fork_rng(devices=[]):
            self.summary_readouts = nn.ModuleList([
                nn.Linear(6, self.widths[0], bias=False) for _ in range(2)])
            for layer in self.summary_readouts:
                nn.init.zeros_(layer.weight)

    def _forward_leads(self, sequence, state, season, weather, base_state,
                       weather_summary, scales, *, indices, capture=False):
        n, count = len(sequence), len(indices)
        if (state.shape != (n, self.state_width) or season.shape != (n, 7, 4)
                or weather.shape != (n, 10, 2) or base_state.shape != (n, 7, 3)
                or weather_summary.shape != (n, 7, 6)):
            raise ValueError("Aligned history, endpoint summaries and frozen metadata required")
        if not bool(torch.isfinite(weather_summary).all()):
            raise ValueError("Nonfinite endpoint summary input")
        self.threshold(scales)
        ix = list(indices)
        hidden = self.encoder(sequence)[1][0][-1]
        mask = self.prefix[ix]
        path = torch.where(mask[None, :, :, None], weather[:, None], torch.zeros_like(weather[:, None]))
        x = torch.cat((hidden[:, None].expand(-1, count, -1), state[:, None].expand(-1, count, -1),
                       season[:, ix], base_state[:, ix], path.flatten(2),
                       mask[None].to(hidden.dtype).expand(n, -1, -1),
                       self.lead_coordinate[ix][None, :, None].expand(n, -1, -1)), dim=-1)
        log_scale = torch.log(scales[:, ix].detach())
        outputs, records = [], []
        for head, scale_layer, summary_layer in zip(self.branches, self.scale_readouts, self.summary_readouts):
            earlier = head[1](head[0](x) + scale_layer(log_scale) + summary_layer(weather_summary[:, ix]))
            preactivation = head[2](earlier)
            features = head[3](preactivation)
            outputs.append(head[4](features))
            if capture:
                records.append(dict(earlier=earlier, preactivation=preactivation, features=features))
        raw = torch.cat(outputs, dim=-1)
        return (raw, records) if capture else raw

    def forward_leads(self, *inputs, indices=ENDPOINTS, capture=False):
        if not indices or any(i not in ENDPOINTS for i in indices) or len(set(indices)) != len(indices):
            raise ValueError("Only the two endpoints have defined summary features")
        return self._forward_leads(*inputs, indices=indices, capture=capture)

    def forward_all(self, *inputs):
        # Keep the original seven-slot matrix dimensions for matched E training.
        raw = self._forward_leads(*inputs, indices=tuple(range(7)))
        return raw.index_fill(1, torch.tensor(MIDDLE, device=raw.device), 0.)

    def specification(self):
        return {**super().specification(), "family": "shared_endpoint_summary_v1"}


def build_model(specification):
    spec = dict(specification)
    if spec.pop("family") != "shared_endpoint_summary_v1":
        raise ValueError("Expected the endpoint-summary specification")
    return SharedEndpointSummary(**spec)


def train_epoch(model, optimizer, inputs, target, weight, rng, guard, *, coefficient):
    if coefficient != 0.:
        raise ValueError("Endpoint summaries do not define F7 supervision")
    return previous.train_epoch(model, optimizer, inputs, target, weight, rng, guard, coefficient=0.)


def extract_cache(*args, **kwargs):
    cache = previous.extract_cache(*args, **kwargs)
    cache.update(weather_summary_in_actual_forward=True, endpoint_only_summary=True)
    return cache


def verify_inference_contract(model, inputs, ds):
    model.eval()
    small = [x[:128].clone() for x in inputs]
    with torch.inference_mode():
        before = model(*small)
        for column, j in enumerate(ENDPOINTS):
            changed = [x.clone() for x in small]
            changed[3][:, j + 4:] += 31.
            other = [i for i in range(7) if i != j]
            changed[2][:, other] += 9.
            changed[4][:, other] -= 17.
            changed[5][:, other] += 23.
            changed[6][:, other] *= 4.
            if not torch.equal(before[:, column], model(*changed)[:, column]):
                raise AssertionError(f"Endpoint D+{j+1} reads another lead or a weather suffix")
        seven = model.forward_all(*small)
        if not torch.equal(seven[:, list(MIDDLE)], torch.zeros_like(seven[:, list(MIDDLE)])):
            raise AssertionError("Intermediate outputs must be explicit placeholders")
    data = {k: v[:128] for k, v in ds.items()}
    first = predict(model, small, data)
    for key in ("y", "q90", "daily_y"):
        if key in data:
            data[key] = np.full_like(data[key], np.nan)
    np.testing.assert_array_equal(first, predict(model, small, data))
    return dict(endpoint_prefixes_isolated=True, other_lead_metadata_and_summaries_isolated=True,
                inference_independent_of_labels=True, scales_detached=True,
                shared_response_parameters=True, endpoint_only=True,
                intermediate_slots_are_not_predictions=True, no_future_Q_feedback=True)
