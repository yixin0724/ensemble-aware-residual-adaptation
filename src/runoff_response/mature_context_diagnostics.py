"""Inference interventions for frozen mature-context models.

These are sensitivity diagnostics, not retrained ablations or candidate
forecasting policies. No operation changes the legal support index set.
"""
from contextlib import contextmanager
import math

import numpy as np
import torch

from .mature_context_data import FEATURE_WIDTH, PACKED_WIDTH


SUPPORT_MODES = ("original", "response_zero", "response_rotate", "empty")


def intervene_support(packed, mode):
    if mode not in SUPPORT_MODES:
        raise ValueError("Undeclared support intervention")
    if packed.ndim != 4 or packed.shape[1] != 2 or packed.shape[-1] != PACKED_WIDTH:
        raise ValueError("Expected a two-lead packed support batch")
    if mode == "original":
        return packed
    if mode == "empty":
        return torch.zeros_like(packed)
    result = packed.clone()
    if mode == "response_zero":
        result[..., FEATURE_WIDTH] = 0.
        return result
    # Rotate only the response among this query's valid slots, independently
    # for each lead. The rank mapping also handles gaps among valid slots.
    valid = packed[..., -1] > .5
    count = valid.sum(dim=-1, keepdim=True)
    width = packed.shape[-2]
    slots = torch.arange(width, device=packed.device).expand_as(valid)
    ordered = torch.where(valid, slots, width).sort(dim=-1).values
    rank = valid.long().cumsum(dim=-1)-1
    source_rank = (rank+count//2) % count.clamp_min(1)
    source_slot = ordered.gather(-1, source_rank).clamp_max(width-1)
    response = packed[..., FEATURE_WIDTH].gather(-1, source_slot)
    result[..., FEATURE_WIDTH] = torch.where(valid, response, torch.zeros_like(response))
    return result


class InterventionSupport:
    """Keep sparse, batchwise access and optionally check execution resources."""

    def __init__(self, bank, mode, guard=None):
        if mode not in SUPPORT_MODES:
            raise ValueError(mode)
        self.bank, self.mode, self.guard = bank, mode, guard

    def __len__(self):
        return len(self.bank)

    def __getitem__(self, take):
        if self.guard is not None:
            self.guard.check()
        return intervene_support(self.bank[take], self.mode)


@contextmanager
def uniform_aggregation(model):
    """Temporarily use uniform aggregation with the same trained value map."""
    old = model.support_mode
    if old not in ("mean", "attention"):
        raise ValueError("Unknown context aggregator")
    try:
        model.support_mode = "mean"
        yield
    finally:
        model.support_mode = old


def context_weights(model, query, support, lead):
    """Expose the frozen forward rule without editing the model implementation."""
    valid = support[..., -1] > .5
    if model.support_mode == "mean":
        return valid.to(support.dtype)/valid.sum(dim=-1, keepdim=True).clamp_min(1)
    if model.support_mode != "attention":
        raise ValueError("Unknown context aggregator")
    key_input = torch.cat((support[..., :FEATURE_WIDTH],
                           support[..., FEATURE_WIDTH+1:FEATURE_WIDTH+2]), dim=-1)
    query_input = torch.cat((query, torch.zeros_like(query[..., :1])), dim=-1)
    key = model.support_keys[lead](key_input)
    q = model.support_queries[lead](query_input)
    logits = (key*q[:, None]).sum(dim=-1)/math.sqrt(model.support_key_width)
    masked = logits.masked_fill(~valid, -torch.inf)
    masked = torch.where(valid.any(dim=-1, keepdim=True), masked, torch.zeros_like(masked))
    return torch.where(valid, torch.softmax(masked, dim=-1), torch.zeros_like(masked))


def weight_statistics(weights, support, window_days):
    valid = support[..., -1] > .5
    count = valid.sum(dim=-1)
    w = weights.to(torch.float64)
    if not bool(torch.isfinite(w).all()) or bool((w < 0).any()):
        raise FloatingPointError("Invalid context weights")
    if bool((w[~valid] != 0).any()):
        raise AssertionError("An absent support received weight")
    torch.testing.assert_close(w.sum(dim=-1), (count > 0).to(w.dtype), rtol=1e-6, atol=1e-7)
    age = torch.expm1(support[..., FEATURE_WIDTH+1].to(w.dtype)*math.log1p(window_days))
    response = support[..., FEATURE_WIDTH]
    # The stored response is asinh(r), where the component boundary is |r|=1.
    boundary = math.asinh(1.)
    return dict(
        kept=count,
        effective_points=torch.where(count > 0, 1/w.square().sum(dim=-1).clamp_min(1e-30), 0.),
        maximum_weight=w.max(dim=-1).values,
        weighted_age_days=(w*age).sum(dim=-1),
        positive_tail_weight=(w*(response > boundary)).sum(dim=-1),
        negative_tail_weight=(w*(response < -boundary)).sum(dim=-1),
        center_weight=(w*(response.abs() <= boundary)).sum(dim=-1),
    )


def collect_context_behaviour(model, bank, guard=None, batch=256):
    """Return all-row descriptors and check them against the actual context."""
    model.eval()
    output = None
    max_difference = 0.
    with torch.inference_mode():
        for start in range(0, len(bank), batch):
            stop = min(start+batch, len(bank))
            support = bank[start:stop]
            for lead in (0, 1):
                query = bank.features[start:stop, lead]
                weights = context_weights(model, query, support[:, lead], lead)
                values = model.support_values[lead](support[:, lead, :, :FEATURE_WIDTH+2])
                reconstructed = (weights[..., None]*values).sum(dim=-2)
                actual = model.context(query, support[:, lead], lead)
                torch.testing.assert_close(reconstructed, actual, rtol=1e-6, atol=1e-7)
                max_difference = max(max_difference, float((actual-reconstructed).abs().max()))
                stats = weight_statistics(weights, support[:, lead], model.support_window_days)
                if output is None:
                    output = {k:np.empty((len(bank), 2), dtype=v.numpy().dtype) for k,v in stats.items()}
                for key, value in stats.items():
                    output[key][start:stop, lead] = value.numpy()
            if guard is not None:
                guard.check()
    if output is None:
        raise ValueError("No diagnostic queries")
    return output, max_difference
