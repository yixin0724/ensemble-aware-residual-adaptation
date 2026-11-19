"""Explicit source-point penalties for whole-core or middle-parameter tuning.

This is an adaptation of L2-SP, not a new optimizer. The penalty joins the
task gradient before the original common norm clipping and AdamW step.
"""
import math
import numpy as np
import torch

from . import output_aligned_components as core_api


def selected_names(model, mode):
    names = tuple(name for name, _ in model.named_parameters())
    if mode == "full":
        return names
    if mode != "select":
        raise ValueError("Declare full or select source retention")
    expected = {f"{head}.{lead}.2.{part}" for head in ("center_heads", "tail_heads")
                for lead in (0, 1) for part in ("weight", "bias")}
    if not expected.issubset(names) or not any(n.startswith("encoder.") for n in names):
        raise ValueError("Selective retention requires the declared history and three-linear heads")
    chosen = tuple(n for n in names if n.startswith("encoder.") or n in expected)
    if not chosen or len(chosen) == len(names):
        raise ValueError("The declared selective/free parameter partition is empty")
    return chosen


class SourceAnchor:
    """Fixed source tensors, detached from both parameters and the optimizer."""

    def __init__(self, model, mode, coefficient, *, values=None, provenance=None):
        if isinstance(coefficient, bool) or not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError("A finite nonnegative source coefficient is required")
        self.mode, self.coefficient = mode, float(coefficient)
        self.names = selected_names(model, mode)
        parameters = dict(model.named_parameters())
        original = parameters if values is None else values
        if set(original) != set(parameters):
            raise ValueError("Source and target named parameters differ")
        self.values = {}
        for name, current in parameters.items():
            value = original[name]
            if value.shape != current.shape or value.dtype != current.dtype or value.device != current.device:
                raise ValueError(f"Source tensor differs for {name}")
            if not bool(torch.isfinite(value).all()):
                raise FloatingPointError("Nonfinite source parameter")
            self.values[name] = value.detach().clone()
        self.provenance = dict(provenance or {})

    def penalty(self, model):
        parameters = dict(model.named_parameters())
        if set(parameters) != set(self.values):
            raise ValueError("Model parameters changed after source capture")
        terms = [(parameters[name] - self.values[name]).square().sum() for name in self.names]
        return (self.coefficient / 2.) * torch.stack(terms).sum()

    def displacement(self, model):
        selected = set(self.names)
        squared = {"selected": 0., "free": 0.}
        counts = {"selected": 0, "free": 0}
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                group = "selected" if name in selected else "free"
                squared[group] += float((parameter - self.values[name]).double().square().sum())
                counts[group] += parameter.numel()
        return dict(squared_distance=squared, parameter_counts=counts,
                    penalty_from_double_distance=self.coefficient * squared["selected"] / 2.)

    def export(self):
        return dict(mode=self.mode, coefficient=self.coefficient, names=list(self.names),
                    values={n: v.clone() for n, v in self.values.items()}, provenance=self.provenance)

    @classmethod
    def restore(cls, model, state):
        obj = cls(model, state["mode"], state["coefficient"], values=state["values"],
                  provenance=state["provenance"])
        if list(obj.names) != state["names"]:
            raise ValueError("Saved source scope differs from the current model")
        return obj


def train_epoch(model, optimizer, inputs, target, weight, rng, guard, anchor):
    if anchor.coefficient == 0:
        return core_api.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    model.train()
    order = rng.permutation(len(target))
    total, task_total, penalty_total = 0., 0., 0.
    clipped, batches, maximum_norm = 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start + 128])
        optimizer.zero_grad(set_to_none=True)
        sample = [x[take] for x in inputs]
        raw = model(*sample)
        task = (core_api.loss_elements(model, raw, target[take], sample[-1]) * weight[take, None]).mean()
        penalty = anchor.penalty(model)
        loss = task + penalty
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite source-regularized objective")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite source-regularized gradient")
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach()) * len(take)
        task_total += float(task.detach()) * len(take)
        penalty_total += float(penalty.detach()) * len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total / len(target), task_loss=task_total / len(target),
                source_penalty=penalty_total / len(target), clipped_batches=clipped,
                batches=batches, maximum_gradient_norm=maximum_norm)
