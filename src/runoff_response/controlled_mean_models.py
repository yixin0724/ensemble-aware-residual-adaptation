"""Matched small static networks for the declared artificial mean study.

Only the supervised objective differs between conditional and product MSE.
This is not a replacement for the hydrological history encoder.
"""
import math

import numpy as np
import torch
from torch import nn

from . import conditional
from .controlled_residuals import BASE

KINDS = ("conditional", "product_mse", "scalar_mse")


class ControlledMeanModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError("Undeclared controlled-study objective")
        self.kind = kind
        self.hidden = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.output = nn.Linear(32, 1 if kind == "scalar_mse" else 6)
        with torch.no_grad():
            self.output.weight.zero_()
            self.output.bias.zero_()
            if kind != "scalar_mse":
                self.output.bias[1:4] = torch.tensor([math.log(.95), math.log(.025), math.log(.025)])
                self.output.bias[4:6] = math.log(math.expm1(1.))

    def forward(self, x):
        return self.output(self.hidden(x))

    def specification(self):
        return dict(family="controlled_mean", kind=self.kind, input_dimensions=8,
                    hidden=[64, 32], activation="relu", dropout=0., target_dtype="float64")


def build_model(specification):
    model = ControlledMeanModel(specification["kind"])
    if model.specification() != specification:
        raise ValueError("Changed the declared static representation")
    return model


def loss_elements(model, raw, target):
    if target.dtype != torch.float64:
        raise ValueError("Keep the unrounded generated labels in float64")
    if model.kind == "scalar_mse":
        return (raw[:, 0]-target).square()
    return conditional.loss_elements(raw, target, model.kind)


def decode_raw(raw):
    raw = torch.from_numpy(np.asarray(raw, dtype=np.float32))
    if raw.shape[1] == 1:
        z = raw[:, 0]
    elif raw.shape[1] == 6:
        center, _, _, tail = conditional.decode(raw)
        z = center+tail
    else:
        raise ValueError("Unexpected output dimension")
    return np.maximum(BASE+z.numpy().astype(np.float64), 0.)


def raw_predictions(model, inputs, batch=2048):
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(inputs[0]), batch):
            values.append(model(inputs[0][start:start+batch]).numpy())
    result = np.concatenate(values)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite controlled-study prediction")
    return result


def predict(model, inputs, ds=None):
    # ds exists for the common-step protocol; prediction has no label access.
    return decode_raw(raw_predictions(model, inputs))


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    model.train()
    total, clipped, maximum_norm, batches = 0., 0, 0., 0
    order = rng.permutation(len(target))
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        loss = (loss_elements(model, model(inputs[0][take]), target[take])*weight[take]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite controlled-study loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite controlled-study gradient")
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach())*len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/len(target), clipped_batches=clipped,
                maximum_gradient_norm=maximum_norm, batches=batches)
