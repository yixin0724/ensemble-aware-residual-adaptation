"""Uniform post-step parameter means for a fixed CPU model without buffers.

The accumulator reads parameters and never writes to the training network.
Call reset before an epoch and update after each optimizer step. A snapshot
requires the exact declared batch count. This is a training utility, not a new
hydrological model or a reproduction of an entire SWA/EMA training recipe.
"""
import copy

import torch


class EpochParameterAverage:
    def __init__(self, model):
        self.model = model
        self.parameters = dict(model.named_parameters())
        if set(self.parameters) != set(model.state_dict()) or list(model.named_buffers()):
            raise ValueError("Parameter averaging requires a model without buffers")
        if not self.parameters or any(p.device.type != "cpu" or not p.is_floating_point() for p in self.parameters.values()):
            raise ValueError("Expected a nonempty floating-point CPU parameter set")
        self.sums = {name: torch.zeros_like(p, dtype=torch.float64) for name,p in self.parameters.items()}
        self.count = 0

    def reset(self):
        for value in self.sums.values():
            value.zero_()
        self.count = 0

    @torch.no_grad()
    def update(self):
        for name, parameter in self.parameters.items():
            self.sums[name].add_(parameter.detach())
        self.count += 1

    @torch.no_grad()
    def state(self, expected_steps):
        if isinstance(expected_steps, bool) or not isinstance(expected_steps, int) or expected_steps < 1 or self.count != expected_steps:
            raise ValueError("A complete, declared positive number of post-step states is required")
        current = dict(self.model.named_parameters())
        if current.keys() != self.parameters.keys() or any(current[k] is not p for k,p in self.parameters.items()):
            raise ValueError("The training model structure changed after binding")
        result = {name:(value/self.count).to(dtype=self.parameters[name].dtype) for name,value in self.sums.items()}
        if any(not bool(torch.isfinite(value).all()) for value in result.values()):
            raise FloatingPointError("Nonfinite averaged parameter")
        return result

    def model_copy(self, expected_steps):
        state = self.state(expected_steps)
        clone = copy.deepcopy(self.model)
        clone.load_state_dict(state)
        return clone
