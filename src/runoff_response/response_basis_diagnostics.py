"""Readout diagnostics for the explicit mature-response representation.

These interventions use frozen weights and existing legal cases. In particular,
mean collapse is an artificial information-removal diagnostic, not a candidate
forecasting policy or a new observed history.
"""
from contextlib import contextmanager
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

from .basis_case_context import BasisCaseInputs
from .mature_context_data import FEATURE_WIDTH
from .mature_context_diagnostics import weight_statistics


CONTEXT_MODES = ("uniform", "difference_zero", "mean_collapse")


def require_basis(model):
    if not isinstance(model, BasisCaseInputs) or model.case_value != "label_difference":
        raise ValueError("Use an explicit-response basis model, not the old attention diagnostic")
    if model.response_basis not in ("raw_scalar", "signed_components"):
        raise ValueError("This diagnostic compares decoded raw and component responses")
    if any(layer.bias is not None for layer in model.support_responses):
        raise ValueError("The mean-preservation argument assumes the declared bias-free projection")


def decoded_features(residual, basis):
    """Features of the collapsed raw mean, without an extra asinh round trip."""
    if residual.shape[-1] != 1 or not bool(torch.isfinite(residual).all()):
        raise ValueError("Provide a finite scalar raw residual")
    if basis == "raw_scalar":
        return residual
    if basis != "signed_components":
        raise ValueError("Undeclared collapsed representation")
    return torch.cat((residual.clamp(-1, 1), (residual > 1).to(residual.dtype),
        (residual < -1).to(residual.dtype), (residual-1).clamp_min(0),
        (-residual-1).clamp_min(0)), dim=-1)


def parts(model, query, support, lead):
    require_basis(model)
    weights, difference = model.matching(query, support, lead)
    encoded = support[..., FEATURE_WIDTH:FEATURE_WIDTH+1]
    response = model.support_responses[lead](encoded)
    adjustment = model.support_differences[lead](difference)
    raw = torch.sinh(encoded)
    if not bool(torch.isfinite(raw).all()):
        raise FloatingPointError("The historical raw response is not finite")
    return weights, response, adjustment, raw


def altered_context(model, query, support, lead, mode):
    if mode not in CONTEXT_MODES:
        raise ValueError("Undeclared explicit-response intervention")
    weights, response, adjustment, raw = parts(model, query, support, lead)
    if mode == "uniform":
        valid = support[..., -1] > .5
        weights = valid.to(weights.dtype)/valid.sum(dim=-1, keepdim=True).clamp_min(1)
        return (weights[..., None]*(response+adjustment)).sum(dim=-2)
    if mode == "difference_zero":
        return (weights[..., None]*response).sum(dim=-2)
    # For raw_scalar, linearity makes this the same response aggregate in real
    # arithmetic. Components may change despite preserving the weighted mean.
    # We intentionally expose, measure and check floating-point differences.
    mean = (weights[..., None]*raw).sum(dim=-2)
    collapsed = F.linear(decoded_features(mean, model.response_basis),
                         model.support_responses[lead].weight)
    return collapsed+(weights[..., None]*adjustment).sum(dim=-2)


@contextmanager
def temporary_context(model, mode):
    """Override the actual context method; changing support_mode would not work."""
    require_basis(model)
    if mode not in CONTEXT_MODES:
        raise ValueError(mode)
    missing = object()
    prior = model.__dict__.get("context", missing)
    def replacement(self, query, support, lead):
        return altered_context(self, query, support, lead, mode)
    model.context = MethodType(replacement, model)
    try:
        yield
    finally:
        if prior is missing:
            delattr(model, "context")
        else:
            model.context = prior


def collect_basis_behaviour(model, bank, guard=None, batch=256):
    require_basis(model)
    model.eval()
    output = None
    reconstruction_difference = 0.
    split_difference = 0.
    with torch.inference_mode():
        for start in range(0, len(bank), batch):
            stop = min(start+batch, len(bank))
            support = bank[start:stop]
            for lead in (0, 1):
                query = bank.features[start:stop, lead]
                packed = support[:, lead]
                weights, response, adjustment, raw = parts(model, query, packed, lead)
                combined = (weights[..., None]*(response+adjustment)).sum(dim=-2)
                actual = model.context(query, packed, lead)
                torch.testing.assert_close(combined, actual, rtol=0, atol=0)
                reconstruction_difference = max(reconstruction_difference,
                    float((actual-combined).abs().max()))
                label_context = (weights[..., None]*response).sum(dim=-2)
                difference_context = (weights[..., None]*adjustment).sum(dim=-2)
                split_error = (label_context+difference_context-combined).abs()
                reference = 1+label_context.abs()+difference_context.abs()
                relative = float((split_error/reference).max())
                if relative > 3e-6:
                    raise AssertionError("The two value branches do not reconstruct the combined context")
                split_difference = max(split_difference, relative)
                mean = (weights[..., None]*raw).sum(dim=-2)
                collapsed = F.linear(decoded_features(mean, model.response_basis),
                                     model.support_responses[lead].weight)
                moments = (weights[..., None]*decoded_features(raw, "signed_components")).sum(dim=-2)
                recomposed = moments[..., 0]+moments[..., 3]-moments[..., 4]
                torch.testing.assert_close(recomposed, mean[..., 0], rtol=3e-6, atol=3e-6)
                stats = weight_statistics(weights, packed, model.support_window_days)
                stats.update(weighted_raw_mean=mean[..., 0],
                    weighted_center= moments[..., 0],
                    weighted_positive_excess=moments[..., 3],
                    weighted_negative_excess=moments[..., 4],
                    response_context_norm=label_context.norm(dim=-1),
                    difference_context_norm=difference_context.norm(dim=-1),
                    combined_context_norm=combined.norm(dim=-1),
                    mean_collapse_response_change=(label_context-collapsed).norm(dim=-1))
                if output is None:
                    output = {k:np.empty((len(bank),2),dtype=v.numpy().dtype) for k,v in stats.items()}
                for key,value in stats.items():
                    if not bool(torch.isfinite(value).all()):
                        raise FloatingPointError("Non-finite diagnostic descriptor: "+key)
                    output[key][start:stop,lead] = value.numpy()
            if guard is not None:
                guard.check()
    if output is None:
        raise ValueError("No historical queries to inspect")
    return output, dict(actual_context_maximum_difference=reconstruction_difference,
        split_context_maximum_normalized_difference=split_difference)
