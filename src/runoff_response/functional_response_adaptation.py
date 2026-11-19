"""Functional head adaptation for original dense response models.

This is a numerical building block. It accepts already eligible support rows;
it does not choose rows, enforce label maturity, define meta-training tasks,
perform outer optimization, calibrate forecasts, or maintain an online state.
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import numbers

import torch
from torch.func import functional_call

from . import conditional, dense
from .gradient_adaptation import adapt_sgd


@dataclass
class AdaptedResponse:
    raw: torch.Tensor
    response: torch.Tensor
    parameters: dict[str, torch.Tensor]
    adaptation_names: tuple[str, ...]
    support_rows: int


def _model_contract(model, lead):
    if isinstance(lead, bool) or not isinstance(lead, numbers.Integral) or lead not in (1, 7):
        raise ValueError("Use the explicit day lead 1 or 7")
    supported = ((type(model) is dense.DenseConditional and model.kind in ("conditional", "product_mse"))
                 or (type(model) is dense.DenseResponse and model.kind in ("plain_mse", "plain_huber")
                     and model.architecture == "shared"))
    if not supported:
        raise ValueError("This interface accepts only original dense conditional or scalar point models")
    if any(m.training for m in model.modules()):
        raise ValueError("Use evaluation-mode forwards; evaluation mode does not disable parameter gradients")
    if any(True for _ in model.buffers()):
        raise ValueError("This verified model scope does not include mutable buffers")
    j = (1, 7).index(lead)
    prefixes = ("center_heads", "tail_heads") if isinstance(model, dense.DenseConditional) else ("heads",)
    names = []
    for prefix in prefixes:
        head = getattr(model, prefix)[j]
        layers = [(key, value) for key, value in head.named_children()
                  if isinstance(value, torch.nn.Linear)]
        if len(layers) != 3:
            raise ValueError("Expected the original three-linear-layer response head")
        for key, layer in layers[1:]:
            names += [f"{prefix}.{j}.{key}.{name}" for name, _ in layer.named_parameters()]
    return j, tuple(names)


def _inputs(model, values, reference, *, finite):
    if not isinstance(values, Sequence) or len(values) != 6:
        raise ValueError("Six original forecast input tensors are required")
    shapes = ((model.context_length, 6), (77,), (2, 4), (14,), (26,), (2, 3))
    if not all(isinstance(x, torch.Tensor) for x in values):
        raise TypeError("Forecast inputs must be tensors")
    n = values[0].shape[0] if values[0].ndim else -1
    for value, shape in zip(values, shapes, strict=True):
        if tuple(value.shape) != (n, *shape) or value.dtype != reference.dtype or value.device != reference.device:
            raise ValueError("Forecast inputs must preserve shapes and parameter dtype/device")
        if finite and not bool(torch.isfinite(value).all()):
            raise ValueError("Nonfinite forecast input")
    return tuple(values), n


def adapt_response(
    model,
    support_inputs: Sequence[torch.Tensor],
    support_residual: torch.Tensor,
    query_inputs: Sequence[torch.Tensor],
    *,
    lead: int,
    step_size: float,
    steps: int = 1,
    anchor_strength: float = 0.,
    maximum_gradient_norm: float | None = None,
    first_order: bool = False,
    parameters: Mapping[str, torch.Tensor] | None = None,
) -> AdaptedResponse:
    """Adapt the last two head layers using mean support point-MSE.

    Returns raw query channels and the complete standardized residual R. The
    caller converts R with its own B and positive scale, and defines the outer
    query loss. No query labels are accepted here. Query forwards are computed
    separately from support forwards, including in first-order mode.

    Each call resets from the supplied parameter mapping (or model parameters).
    Original parameter values and .grad fields are not assigned by this helper.
    The supported dense classes have no running-statistic buffers and must be
    in evaluation mode, so dropout is disabled in these inner/query forwards.
    A training study must disclose and match that condition in its controls.

    Empty support or zero updates produce the original query forward. The
    support loss, including support-label finiteness checks, is not evaluated
    for zero updates. Input shapes still have to describe the declared archive.
    """
    j, names = _model_contract(model, lead)
    if isinstance(steps, bool) or not isinstance(steps, numbers.Integral) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    initial = dict(model.named_parameters()) if parameters is None else dict(parameters)
    original = dict(model.named_parameters())
    if set(initial) != set(original):
        raise ValueError("A complete parameter mapping is required")
    for key, value in initial.items():
        ref = original[key]
        if (not isinstance(value, torch.Tensor) or value.shape != ref.shape
                or value.dtype != ref.dtype or value.device != ref.device):
            raise ValueError("Replacement parameters must retain shape, dtype and device")
    reference = next(iter(initial.values()))
    query, nq = _inputs(model, query_inputs, reference, finite=True)
    support, ns = _inputs(model, support_inputs, reference, finite=False)
    if nq < 1:
        raise ValueError("At least one query is required")

    def forward(p, x):
        return functional_call(model, (p, {}), x, strict=True, tie_weights=True)[:, j]

    def loss(p):
        _inputs(model, support, reference, finite=True)
        if (not isinstance(support_residual, torch.Tensor) or support_residual.shape != (ns,)
                or support_residual.dtype != reference.dtype or support_residual.device != reference.device
                or support_residual.requires_grad
                or not bool(torch.isfinite(support_residual).all())):
            raise ValueError("Use one finite standardized mature residual per support row and lead")
        raw = forward(p, support)
        response = conditional.components(model, raw).sum(dim=-1)
        return (response-support_residual).square().mean()

    adapted = adapt_sgd(initial, names, loss, step_size=step_size,
                        steps=steps if ns else 0, anchor_strength=anchor_strength,
                        maximum_gradient_norm=maximum_gradient_norm, first_order=first_order)
    raw = forward(adapted, query)
    response = conditional.components(model, raw).sum(dim=-1)
    if not bool(torch.isfinite(raw).all()) or not bool(torch.isfinite(response).all()):
        raise FloatingPointError("Nonfinite adapted query output")
    return AdaptedResponse(raw, response, adapted, names, ns)
