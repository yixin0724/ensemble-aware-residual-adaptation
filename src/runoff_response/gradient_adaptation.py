"""Functional support-set SGD for studying adaptation-aware training.

This is an update primitive, not a complete MAML/ANIL method or a causal data
protocol. The caller defines the support loss, eligible rows, model forwards,
parameter subset, and query objective. Existing models and replay are unchanged.
"""
from collections.abc import Callable, Mapping, Sequence
import math
import numbers

import torch


def _nonnegative(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


def adapt_sgd(
    parameters: Mapping[str, torch.Tensor],
    update_names: Sequence[str],
    support_loss: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    *,
    step_size: float,
    steps: int = 1,
    anchor_strength: float = 0.,
    maximum_gradient_norm: float | None = None,
    first_order: bool = False,
) -> dict[str, torch.Tensor]:
    """Return episode parameters without assigning to the input tensors.

    Only ``update_names`` change. The remaining parameters can still receive
    an outer gradient through the query and, in exact mode, the support update.
    Each call starts from ``parameters``; no optimizer or episode state persists.

    The inner direction is ``grad(support_loss) + anchor*(current-initial)``.
    Adding the anchor gradient explicitly treats the initial value as a fixed
    reference for the inner derivative while preserving its outer dependence.
    Optional clipping uses the norm across the complete selected parameter set,
    a 1e-6 denominator offset, and a safe norm at zero. Exact mode differentiates
    through the update, including the anchor and clipping. First-order mode
    detaches the complete direction and keeps the identity path from the initial
    selected parameters; forward values are the same in the two modes.

    A zero step count or step size returns the original tensor references and
    never evaluates ``support_loss``. For positive updates, the loss must be a
    finite scalar connected to every selected parameter. The loss callback must
    not mutate parameters or model buffers. Support/query time isolation and
    randomness are the caller's responsibility.
    """
    step_size = _nonnegative(step_size, "step_size")
    anchor_strength = _nonnegative(anchor_strength, "anchor_strength")
    if maximum_gradient_norm is not None:
        maximum_gradient_norm = _nonnegative(maximum_gradient_norm, "maximum_gradient_norm", positive=True)
    if isinstance(steps, bool) or not isinstance(steps, numbers.Integral) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if not isinstance(first_order, bool):
        raise ValueError("first_order must be an explicit boolean")
    if isinstance(update_names, str):
        raise ValueError("update_names must be a sequence of parameter names")
    names = tuple(update_names)
    if (not names or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Select at least one distinct parameter name")
    current = dict(parameters)
    for name in names:
        if name not in current:
            raise ValueError("Unknown adaptation parameter: " + str(name))
        value = current[name]
        if (not isinstance(value, torch.Tensor) or not value.is_floating_point()
                or not value.requires_grad or value.numel() == 0):
            raise ValueError("Selected parameters must be nonempty differentiable floating tensors")
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError("Nonfinite initial adaptation parameter")
    if len({(current[n].device, current[n].dtype) for n in names}) != 1:
        raise ValueError("Selected parameters must share a device and floating dtype")
    if len({id(current[n]) for n in names}) != len(names):
        raise ValueError("Do not give two adaptation names for the same tensor")
    selected_ids = {id(current[n]) for n in names}
    if any(name not in names and id(value) in selected_ids for name, value in current.items()):
        raise ValueError("Use a parameter mapping with shared tensors deduplicated")
    if steps == 0 or step_size == 0:
        return current

    reference = {name: current[name] for name in names}
    for _ in range(steps):
        loss = support_loss(current)
        if (not isinstance(loss, torch.Tensor) or loss.ndim != 0
                or not loss.is_floating_point() or not loss.requires_grad):
            raise ValueError("The support loss must be a differentiable floating scalar")
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite support loss")
        gradients = torch.autograd.grad(
            loss, tuple(current[name] for name in names),
            create_graph=not first_order, allow_unused=False,
        )
        directions = [g + anchor_strength*(current[name]-reference[name])
                      for name, g in zip(names, gradients, strict=True)]
        if not all(bool(torch.isfinite(g).all()) for g in directions):
            raise FloatingPointError("Nonfinite support update direction")
        if maximum_gradient_norm is not None:
            squared = torch.stack([g.square().sum() for g in directions]).sum()
            if not bool(torch.isfinite(squared)):
                raise FloatingPointError("The support gradient norm overflowed")
            norm = (squared + torch.finfo(squared.dtype).tiny).sqrt()
            multiplier = (maximum_gradient_norm/(norm+1e-6)).clamp(max=1.)
            directions = [g*multiplier for g in directions]
        if first_order:
            directions = [g.detach() for g in directions]
        changed = {name: current[name]-step_size*g
                   for name, g in zip(names, directions, strict=True)}
        if not all(bool(torch.isfinite(value).all()) for value in changed.values()):
            raise FloatingPointError("Nonfinite adapted parameter")
        current = {**current, **changed}
    return current
