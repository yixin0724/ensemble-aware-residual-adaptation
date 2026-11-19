"""Read common-update checkpoints from unchanged complete-epoch kernels.

A source epoch may be longer than a comparison unit. Snapshotting runs through
optimizer post-step hooks and must not change model mode or either RNG. The
kernel completes its last source epoch; the selected prefix and unused tail
are reported separately. This utility changes no loss or batch arithmetic.
"""
import copy
import math
import time

import torch

from .parameter_averaging import EpochParameterAverage


def shadow_model(model, state):
    before = torch.get_rng_state().clone()
    flags = tuple(layer.training for layer in model.modules())
    result = copy.deepcopy(model)
    result.load_state_dict(state)
    if not torch.equal(before, torch.get_rng_state()) or flags != tuple(layer.training for layer in model.modules()):
        raise ValueError("Model snapshot changed the live training context")
    return result


class CommonStepProgram:
    def __init__(self, model, optimizer, *, unit_steps, units, on_unit=None):
        if (isinstance(unit_steps,bool) or not isinstance(unit_steps,int) or unit_steps < 1
                or isinstance(units,bool) or not isinstance(units,int) or units < 0):
            raise ValueError("Declare a positive unit and a nonnegative number of units")
        self.model, self.optimizer = model, optimizer
        self.unit_steps, self.units, self.on_unit = unit_steps, units, on_unit
        self.average = EpochParameterAverage(model)
        self.steps = self.completed_units = 0
        self.raw_state = copy.deepcopy(model.state_dict())
        self.avg_state = copy.deepcopy(self.raw_state)
        self.checkpoints = []

    def _step(self, rng):
        self.steps += 1
        if self.steps > self.units*self.unit_steps:
            return
        self.average.update()
        if self.steps % self.unit_steps:
            return
        self.completed_units += 1
        self.raw_state = copy.deepcopy(self.model.state_dict())
        self.avg_state = self.average.state(self.unit_steps)
        record = dict(unit=self.completed_units,optimizer_steps=self.steps,average_steps=self.average.count)
        if self.on_unit is not None:
            torch_rng = torch.get_rng_state().clone()
            numpy_rng = copy.deepcopy(rng.bit_generator.state)
            flags = tuple(layer.training for layer in self.model.modules())
            extra = self.on_unit(record, self.raw_state, self.avg_state)
            if (not torch.equal(torch_rng,torch.get_rng_state()) or numpy_rng != rng.bit_generator.state
                    or flags != tuple(layer.training for layer in self.model.modules())):
                raise ValueError("Checkpoint evaluation changed training mode or random state")
            if extra:
                record.update(extra)
        self.checkpoints.append(record)
        self.average.reset()

    def run(self, api, inputs, target, weight, rng, guard):
        if self.steps:
            raise ValueError("A common-step program is single-use")
        source_steps = math.ceil(len(target)/128)
        epoch_count = math.ceil(self.units*self.unit_steps/source_steps)
        curve = []
        handle = self.optimizer.register_step_post_hook(lambda *_:self._step(rng))
        try:
            for epoch in range(1,epoch_count+1):
                start, before = time.monotonic(), self.steps
                detail = api.train_epoch(self.model,self.optimizer,inputs,target,weight,rng,guard)
                if detail["batches"] != source_steps or self.steps-before != source_steps:
                    raise ValueError("A source epoch did not execute every original batch exactly once")
                curve.append(dict(source_epoch=epoch,training=detail,seconds=time.monotonic()-start,
                    actual_steps=self.steps,adoptable_units=self.completed_units))
                if epoch % 4 == 0 or epoch == epoch_count:
                    print(dict(source_epoch=epoch,source_epochs=epoch_count,actual_steps=self.steps,
                        adopted_prefix_steps=self.completed_units*self.unit_steps,resources=guard.check()),flush=True)
        finally:
            handle.remove()
        if self.completed_units != self.units:
            raise ValueError("The common optimization budget was not reached")
        return dict(source_curve=curve,checkpoints=self.checkpoints,
            unit_steps=self.unit_steps,selected_units=self.units,
            adopted_prefix_steps=self.units*self.unit_steps,actual_steps=self.steps,
            unused_tail_steps=self.steps-self.units*self.unit_steps,
            source_epochs=epoch_count,steps_per_source_epoch=source_steps,
            raw_state=self.raw_state,avg_state=self.avg_state)
