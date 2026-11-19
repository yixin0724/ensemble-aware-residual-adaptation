"""Deterministic mature residual-context prototype, inspired by CNP/ANP.

The existing dense encoder and component/Huber objectives are unchanged. A
shared support-pair encoder supplies either a uniform or query-specific
context. This is neither the full probabilistic ANP nor a TAM-RL reproduction.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import conditional, dense
from .mature_context_data import FEATURE_WIDTH, PACKED_WIDTH


class MatureContextInputs:
    def __init__(self, *args, support_mode="attention", support_width=32,
                 support_key_width=16, support_points=64, support_window_days=365, **kwargs):
        if support_mode not in ("mean", "attention"):
            raise ValueError("Use the declared mean or query-attention context")
        for value in (support_width, support_key_width, support_points, support_window_days):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Context widths and limits must be positive integers")
        super().__init__(*args, **kwargs)
        self.support_mode, self.support_width = support_mode, support_width
        self.support_key_width = support_key_width
        self.support_points, self.support_window_days = support_points, support_window_days
        if self.kind not in ("conditional", "product_mse", "plain_huber"):
            raise ValueError("Only original component, matched point, and Huber heads are supported")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed()+40701)
            self.support_values = nn.ModuleList([nn.Sequential(
                nn.Linear(FEATURE_WIDTH+2, support_width), nn.SiLU(),
                nn.Linear(support_width, support_width), nn.SiLU()) for _ in range(2)])
            count = 4 if hasattr(self, "center_heads") else 2
            self.support_readouts = nn.ModuleList([
                nn.Linear(support_width, self.widths[0], bias=False) for _ in range(count)])
            for layer in self.support_readouts:
                nn.init.zeros_(layer.weight)
            if support_mode == "attention":
                def address():
                    return nn.Sequential(nn.Linear(FEATURE_WIDTH+1, support_width), nn.SiLU(),
                                         nn.Linear(support_width, support_key_width))
                self.support_keys = nn.ModuleList([address() for _ in range(2)])
                self.support_queries = nn.ModuleList([address() for _ in range(2)])

    def context(self, query, support, lead):
        valid = support[..., -1] > .5
        values = self.support_values[lead](support[..., :FEATURE_WIDTH+2])
        if self.support_mode == "mean":
            weights = valid.to(values.dtype)/valid.sum(dim=-1, keepdim=True).clamp_min(1)
        else:
            key_input = torch.cat((support[..., :FEATURE_WIDTH],
                                   support[..., FEATURE_WIDTH+1:FEATURE_WIDTH+2]), dim=-1)
            query_input = torch.cat((query, torch.zeros_like(query[..., :1])), dim=-1)
            key = self.support_keys[lead](key_input)
            q = self.support_queries[lead](query_input)
            logits = (key*q[:, None]).sum(dim=-1)/math.sqrt(self.support_key_width)
            masked = logits.masked_fill(~valid, -torch.inf)
            masked = torch.where(valid.any(dim=-1, keepdim=True), masked, torch.zeros_like(masked))
            weights = torch.where(valid, torch.softmax(masked, dim=-1), torch.zeros_like(masked))
        return (weights[..., None]*values).sum(dim=-2)

    def _conditioned(self, head, features, context, index):
        value = head[0](features)+self.support_readouts[index](context)
        for layer in head[1:]:
            value = layer(value)
        return value

    def forward(self, sequence, state, season, path1, path7, base_state, support):
        if support.shape != (len(sequence), 2, self.support_points, PACKED_WIDTH):
            raise ValueError("Support batch is inconsistent with the saved model specification")
        hidden = self.encoder(sequence)[1][0][-1]
        history = torch.cat((hidden, state), dim=1)
        output = []
        for j, weather in enumerate((path1, path7)):
            padded = F.pad(weather, (0, 26-weather.shape[-1]))
            query = torch.cat((state, season[:, j], base_state[:, j], padded), dim=-1)
            context = self.context(query, support[:, j].detach(), j)
            features = torch.cat((history, season[:, j], base_state[:, j], weather), dim=-1)
            if hasattr(self, "center_heads"):
                center = self._conditioned(self.center_heads[j], features, context, j)
                tail = self._conditioned(self.tail_heads[j], features, context, j+2)
                output.append(torch.cat((center, tail), dim=-1))
            else:
                output.append(self._conditioned(self.heads[j], features, context, j))
        return torch.stack(output, dim=1)

    def specification(self):
        spec = super().specification()
        return {**spec, "family": "mature_"+spec.get("family", "response"), "support_mode": self.support_mode,
                "support_width": self.support_width, "support_key_width": self.support_key_width,
                "support_points": self.support_points, "support_window_days": self.support_window_days,
                "information": "forecast_and_within_phase_mature_B_residual_context"}


class MatureConditional(MatureContextInputs, dense.DenseConditional):
    pass


class MaturePoint(MatureContextInputs, dense.DenseResponse):
    pass


def build_model(specification):
    spec = dict(specification)
    cls = {"mature_conditional": MatureConditional, "mature_response": MaturePoint}.get(spec.get("family"))
    if cls is None:
        return dense.build_model(spec)
    spec.pop("family")
    if spec.pop("backbone", "dense_history") != "dense_history":
        raise ValueError("Retain the original dense historical encoder")
    information = spec.pop("information", "forecast_and_within_phase_mature_B_residual_context")
    if information != "forecast_and_within_phase_mature_B_residual_context":
        raise ValueError("Declare the additional mature-support information")
    return cls(**spec)


training_targets = dense.training_targets
train_epoch = dense.train_epoch
predict = dense.predict


def verify_inference_contract(model, inputs, ds):
    if not isinstance(model, MatureContextInputs):
        return dense.verify_inference_contract(model, inputs, ds)
    model.eval()
    sample = [x[:128].clone() for x in inputs]
    with torch.inference_mode():
        before = model(*sample)
        changed = [x.clone() for x in sample]
        changed[2][:, 1] += 19.
        changed[4] *= -9.
        changed[5][:, 1] += 13.
        changed[6][:, 1, :, :FEATURE_WIDTH+2] += 7.
        if not torch.equal(before[:, 0], model(*changed)[:, 0]):
            raise AssertionError("D+1 reads D+7-only query features or context")
    small = {k: v[:128] for k, v in ds.items()}
    first = predict(model, sample, small)
    without_current_targets = {k: v for k, v in small.items() if k not in ("y", "q90")}
    if not np.array_equal(first, predict(model, sample, without_current_targets)):
        raise AssertionError("The decoder reads current evaluation targets")
    return dict(d1_prefix_and_context_isolated=True, decoder_independent_of_current_targets=True,
                conditional_on_mature_support=True, source_maturity_requires_separate_index_review=True,
                support_mode=model.support_mode, support_points=model.support_points,
                support_window_days=model.support_window_days, context_length=model.context_length)
