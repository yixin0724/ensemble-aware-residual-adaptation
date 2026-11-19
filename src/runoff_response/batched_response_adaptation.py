"""Independent response-head SGD tasks in one batch, with exact outer gradients.

Dates and labels eligible for support are supplied by the caller. This module
accepts no query labels and maintains no state between forecast tasks.
"""
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import numbers

import torch
from torch.func import functional_call
from torch.nn import functional as F

from . import conditional, dense
from .functional_response_adaptation import _inputs, _model_contract
from .gradient_adaptation import _nonnegative


@dataclass
class BatchedAdaptedResponse:
    raw: torch.Tensor
    response: torch.Tensor
    local_parameters: dict[str, torch.Tensor]
    adaptation_names: tuple[str, ...]
    support_rows: torch.Tensor


def _branches(model, j):
    prefixes = ("center_heads", "tail_heads") if isinstance(model, dense.DenseConditional) else ("heads",)
    names = []
    for prefix in prefixes:
        head = getattr(model, prefix)[j]
        if tuple(type(layer) for layer in head) != (
                torch.nn.Linear, torch.nn.SiLU, torch.nn.Linear, torch.nn.SiLU, torch.nn.Linear):
            raise ValueError("Batch arithmetic requires the original Linear/SiLU head sequence")
        names.append(f"{prefix}.{j}")
    return tuple(names)


def _features(model, parameters, inputs, j, branches):
    sequence, state, season, path1, path7, base_state = inputs
    encoder = {key.removeprefix("encoder."): value for key, value in parameters.items()
               if key.startswith("encoder.")}
    hidden = functional_call(model.encoder, (encoder, {}), (sequence,), strict=True)[1][0][-1]
    x = torch.cat((hidden, state, season[:, j], base_state[:, j], (path1, path7)[j]), dim=-1)
    return tuple(F.silu(F.linear(x, parameters[p+".0.weight"], parameters[p+".0.bias"]))
                 for p in branches)


def _raw(features, local, branches):
    """features are task x example x first-head-width."""
    values = []
    for x, prefix in zip(features, branches, strict=True):
        hidden = F.silu(torch.bmm(x, local[prefix+".2.weight"].transpose(1, 2))
                        + local[prefix+".2.bias"][:, None])
        values.append(torch.bmm(hidden, local[prefix+".4.weight"].transpose(1, 2))
                      + local[prefix+".4.bias"][:, None])
    return torch.cat(values, dim=-1)


def adapt_response_batch(
    model,
    support_inputs: Sequence[torch.Tensor],
    support_residual: torch.Tensor,
    support_mask: torch.Tensor,
    query_inputs: Sequence[torch.Tensor],
    *,
    lead: int,
    step_size: float,
    steps: int = 2,
    anchor_strength: float = 0.,
    maximum_gradient_norm: float | None = None,
    differentiable: bool = True,
    parameters: Mapping[str, torch.Tensor] | None = None,
) -> BatchedAdaptedResponse:
    """One independent query per task, each with a padded support set.

    Support tensors are [tasks, slots, ...]; query tensors are [tasks, ...].
    The target is the complete original standardized residual R, not asinh(R).
    Each task minimizes its own mean point-MSE. Gradients are summed across
    tasks only to compute independent parameter copies in a single call; their
    magnitude is not divided by task count. Clipping is independent per task.

    differentiable=True retains the full derivative through all support
    updates, including the representation, anchor and clipping. False is a
    value-only inference path: it does not return first-order meta-gradients.
    Both paths reset from the supplied regional parameters on every call.
    local_parameters contains only the selected head parameters, with a new
    leading task dimension. Original model parameters and .grad are untouched.
    """
    j, names = _model_contract(model, lead)
    branches = _branches(model, j)
    step_size = _nonnegative(step_size, "step_size")
    anchor_strength = _nonnegative(anchor_strength, "anchor_strength")
    if maximum_gradient_norm is not None:
        maximum_gradient_norm = _nonnegative(maximum_gradient_norm, "maximum_gradient_norm", positive=True)
    if isinstance(steps, bool) or not isinstance(steps, numbers.Integral) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if not isinstance(differentiable, bool):
        raise ValueError("differentiable must be an explicit boolean")
    if differentiable and not torch.is_grad_enabled():
        raise ValueError("Exact outer gradients require gradient-enabled execution")
    if torch.is_inference_mode_enabled():
        raise ValueError("Inner SGD requires autograd; use differentiable=False for prediction")
    original = dict(model.named_parameters())
    initial = original if parameters is None else dict(parameters)
    if set(initial) != set(original):
        raise ValueError("A complete regional parameter mapping is required")
    for name, value in initial.items():
        ref = original[name]
        if (not isinstance(value, torch.Tensor) or value.shape != ref.shape
                or value.dtype != ref.dtype or value.device != ref.device):
            raise ValueError("Regional parameters must preserve shape, dtype and device")
    if differentiable and not all(initial[n].requires_grad for n in names):
        raise ValueError("Local initial parameters must be differentiable")
    reference = next(iter(initial.values()))
    query, tasks = _inputs(model, query_inputs, reference, finite=True)
    if tasks < 1 or not isinstance(support_inputs, Sequence) or len(support_inputs) != 6:
        raise ValueError("Supply a nonempty task batch and six padded support inputs")
    if (not isinstance(support_mask, torch.Tensor) or support_mask.dtype != torch.bool
            or support_mask.ndim != 2 or support_mask.shape[0] != tasks
            or support_mask.device != reference.device):
        raise ValueError("Use a boolean [tasks, slots] support mask on the model device")
    slots = support_mask.shape[1]
    for x, q in zip(support_inputs, query, strict=True):
        if (not isinstance(x, torch.Tensor) or x.shape != (tasks, slots, *q.shape[1:])
                or x.dtype != reference.dtype or x.device != reference.device):
            raise ValueError("Padded support shapes, dtype or device do not match the query")
    if (not isinstance(support_residual, torch.Tensor) or support_residual.shape != (tasks, slots)
            or support_residual.dtype != reference.dtype or support_residual.device != reference.device
            or support_residual.requires_grad):
        raise ValueError("Use a fixed [tasks, slots] original residual archive")
    counts = support_mask.sum(1)
    active = bool(support_mask.any()) and steps > 0 and step_size > 0
    # where() prevents padded NaN values entering either encoder or residual loss.
    if active:
        support = tuple(torch.where(support_mask.reshape(tasks, slots, *([1]*(x.ndim-2))),
                                    x, torch.zeros_like(x)).flatten(0, 1)
                        for x in support_inputs)
        support, _ = _inputs(model, support, reference, finite=True)
        target = torch.where(support_mask, support_residual, torch.zeros_like(support_residual))
        if not bool(torch.isfinite(target).all()):
            raise ValueError("Nonfinite mature support residual")
    local = {name: initial[name].unsqueeze(0).expand(tasks, *initial[name].shape).clone()
             for name in names}
    if not differentiable:
        local = {name: value.detach().requires_grad_() for name, value in local.items()}
    regional_local = dict(local)
    if not all(bool(torch.isfinite(p).all()) for p in local.values()):
        raise FloatingPointError("Nonfinite initial local parameter")
    if active:
        with nullcontext() if differentiable else torch.no_grad():
            support_features = tuple(x.reshape(tasks, slots, -1)
                                     for x in _features(model, initial, support, j, branches))
        for _ in range(steps):
            with torch.enable_grad():
                response = conditional.components(model, _raw(support_features, local, branches)).sum(-1)
                per_task = torch.where(support_mask, (response-target).square(), torch.zeros_like(response)).sum(1)
                per_task = per_task/counts.clamp_min(1).to(per_task.dtype)
                if not bool(torch.isfinite(per_task).all()):
                    raise FloatingPointError("Nonfinite per-task support risk")
                gradients = torch.autograd.grad(per_task.sum(), tuple(local[n] for n in names),
                                                create_graph=differentiable, allow_unused=False)
                directions = [g+anchor_strength*(local[n]-regional_local[n])
                              for n, g in zip(names, gradients, strict=True)]
                if not all(bool(torch.isfinite(g).all()) for g in directions):
                    raise FloatingPointError("Nonfinite per-task support direction")
                if maximum_gradient_norm is not None:
                    squared = torch.stack([g.flatten(1).square().sum(1) for g in directions]).sum(0)
                    if not bool(torch.isfinite(squared).all()):
                        raise FloatingPointError("Per-task support gradient norm overflowed")
                    norm = (squared+torch.finfo(squared.dtype).tiny).sqrt()
                    factor = (maximum_gradient_norm/(norm+1e-6)).clamp(max=1.)
                    directions = [g*factor.reshape(tasks, *([1]*(g.ndim-1))) for g in directions]
                local = {n: local[n]-step_size*g for n, g in zip(names, directions, strict=True)}
                if not all(bool(torch.isfinite(p).all()) for p in local.values()):
                    raise FloatingPointError("Nonfinite adapted local parameter")
                if not differentiable:
                    local = {n: p.detach().requires_grad_() for n, p in local.items()}
    # An independent query forward preserves support/query derivative paths.
    with nullcontext() if differentiable else torch.no_grad():
        query_features = tuple(x[:, None] for x in _features(model, initial, query, j, branches))
        raw = _raw(query_features, local, branches)[:, 0]
        response = conditional.components(model, raw).sum(-1)
    if not bool(torch.isfinite(raw).all()) or not bool(torch.isfinite(response).all()):
        raise FloatingPointError("Nonfinite adapted query")
    if not differentiable:
        local = {n: p.detach() for n, p in local.items()}
    return BatchedAdaptedResponse(raw, response, local, names, counts)
