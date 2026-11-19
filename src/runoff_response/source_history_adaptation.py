"""Source-history adaptation controls informed by Side-Tuning and LP-FT.

This is a declared adaptation, not an implementation of a new fusion primitive.
Keep the original heads and their explicit frozen-scale inference contract.
"""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from . import output_aligned_components as original
from . import scaled_components as scaled

MODES = ("head", "staged", "static", "conditional")


class SourceHistoryAdaptation(scaled.ScaleInputs, nn.Module):
    """A scale-aware wrapper whose heads are called exactly once per forward."""

    def __init__(self, core, *, mode, warmup_epochs=4, gate_width=16):
        # ScaleInputs.__init__ constructs new heads. The fitted core already
        # owns them, so only nn.Module initialization belongs here.
        nn.Module.__init__(self)
        if not isinstance(core, scaled.ScaledConditional) or mode not in MODES:
            raise ValueError("Use an existing scaled component/point core and declared mode")
        if warmup_epochs != 4 or gate_width != 16:
            raise ValueError("This version fixes the stage length and gate width")
        self.core = core
        self.mode, self.warmup_epochs, self.gate_width = mode, warmup_epochs, gate_width
        self.normalizer, self.scale_risk = core.normalizer, core.scale_risk
        self.context_length = core.context_length
        self._epoch = 0
        if mode in ("static", "conditional"):
            self.source_encoder = deepcopy(core.encoder)
            self.source_encoder.requires_grad_(False)
            self.source_encoder.eval()
            if mode == "static":
                self.source_logits = nn.Parameter(torch.zeros(2))
            else:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(torch.initial_seed() + 1101001)
                    self.source_gates = nn.ModuleList([
                        nn.Sequential(nn.Linear(head[0].in_features + 2, gate_width),
                                      nn.SiLU(), nn.Linear(gate_width, 1))
                        for head in core.center_heads])
                    for gate in self.source_gates:
                        nn.init.zeros_(gate[-1].weight)
                        nn.init.zeros_(gate[-1].bias)
        self.set_epoch(0)

    @property
    def center_heads(self):
        return self.core.center_heads

    @property
    def tail_heads(self):
        return self.core.tail_heads

    @property
    def encoder(self):
        return self.core.encoder

    def threshold(self, scales):
        return self.core.threshold(scales)

    def set_epoch(self, epoch):
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("A nonnegative integer F epoch is required")
        self._epoch = epoch
        train_encoder = self.mode != "head" and (self.mode != "staged" or epoch > self.warmup_epochs)
        self.core.encoder.requires_grad_(train_encoder)
        self.train(self.training)
        return train_encoder

    def train(self, mode=True):
        nn.Module.train(self, mode)
        if hasattr(self, "source_encoder"):
            self.source_encoder.eval()
        if not any(p.requires_grad for p in self.core.encoder.parameters()):
            self.core.encoder.eval()
        return self

    def source_weights(self, fixed_hidden, state, season, path1, path7, base_state, scales):
        if self.mode not in ("static", "conditional"):
            raise ValueError("Single-encoder controls have no mixture coefficient")
        if self.mode == "static":
            return torch.sigmoid(self.source_logits).expand(len(fixed_hidden), -1)
        values = []
        log_scale = torch.log(scales.detach())
        for j, weather in enumerate((path1, path7)):
            available = torch.cat((fixed_hidden, state, season[:, j], base_state[:, j],
                                   weather, log_scale[:, j]), dim=1)
            values.append(torch.sigmoid(self.source_gates[j](available)))
        return torch.cat(values, dim=1)

    def forward(self, sequence, state, season, path1, path7, base_state, scales):
        if self.mode in ("head", "staged"):
            return self.core(sequence, state, season, path1, path7, base_state, scales)
        self.threshold(scales)
        with torch.no_grad():
            fixed_hidden = self.source_encoder.embedding(sequence)
        adapted_hidden = self.core.encoder.embedding(sequence)
        weights = self.source_weights(fixed_hidden, state, season, path1, path7, base_state, scales)
        log_scale = torch.log(scales.detach())
        values = []
        for j, weather in enumerate((path1, path7)):
            a = weights[:, j:j + 1]
            hidden = a * fixed_hidden + (1. - a) * adapted_hidden
            x = torch.cat((hidden, state, season[:, j], base_state[:, j], weather), dim=1)
            center = self.core._head(self.core.center_heads[j], x, log_scale[:, j], j)
            tail = self.core._head(self.core.tail_heads[j], x, log_scale[:, j], j + 2)
            values.append(torch.cat((center, tail), dim=-1))
        return torch.stack(values, dim=1)

    def specification(self):
        return dict(family="source_history_adaptation", core=self.core.specification(), mode=self.mode,
                    warmup_epochs=self.warmup_epochs, gate_width=self.gate_width)

    def parameter_counts(self):
        params = list(self.named_parameters())
        if len(params) != len({id(p) for _, p in params}):
            raise AssertionError("A parameter is registered more than once")
        return dict(total=sum(p.numel() for _, p in params),
                    currently_trainable=sum(p.numel() for _, p in params if p.requires_grad),
                    original_core=sum(p.numel() for p in self.core.parameters()),
                    source_encoder=sum(p.numel() for p in self.source_encoder.parameters())
                    if hasattr(self, "source_encoder") else 0,
                    gate=sum(p.numel() for n, p in params if n.startswith(("source_logits", "source_gates."))))


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != "source_history_adaptation":
        return original.build_model(spec)
    spec.pop("family")
    core = original.build_model(spec.pop("core"))
    return SourceHistoryAdaptation(core, **spec)


def training_targets(ds, model):
    return original.training_targets(ds, model.core if isinstance(model, SourceHistoryAdaptation) else model)


def loss_elements(model, raw, target, scales):
    return original.loss_elements(model.core if isinstance(model, SourceHistoryAdaptation) else model,
                                  raw, target, scales)


def predict(model, inputs, ds, batch=256):
    if not isinstance(model, SourceHistoryAdaptation):
        return original.predict(model, inputs, ds, batch)
    model.eval()
    pieces = []
    with torch.inference_mode():
        for start in range(0, len(ds["base"]), batch):
            sample = [x[start:start + batch] for x in inputs]
            z = scaled.normalized_prediction(model.core, model(*sample)).numpy().astype(np.float64)
            tau = model.threshold(sample[-1]).numpy().astype(np.float64)
            pieces.append(z * tau)
    result = np.maximum(ds["base"] + ds["scale"] * np.concatenate(pieces), 0.)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite source-history prediction")
    return result


def verify_inference_contract(model, inputs, ds):
    sample = [x[:128].clone() for x in inputs]
    small = {k: v[:128] for k, v in ds.items()}
    model.eval()
    with torch.inference_mode():
        original_raw = model(*sample)
        altered = [x.clone() for x in sample]
        altered[2][:, 1] += 19.
        altered[4] *= -9.
        altered[5][:, 1] += 13.
        altered[6][:, 1] *= 7.
        torch.testing.assert_close(original_raw[:, 0], model(*altered)[:, 0], rtol=0, atol=0)
        if hasattr(model, "source_encoder"):
            hidden = model.source_encoder.embedding(sample[0])
            old_w = model.source_weights(hidden, *sample[1:])
            new_w = model.source_weights(hidden, *altered[1:])
            torch.testing.assert_close(old_w[:, 0], new_w[:, 0], rtol=0, atol=0)
    before = predict(model, sample, small)
    other = dict(small, y=np.full_like(small["y"], np.nan), q90=np.full_like(small["q90"], -99.))
    np.testing.assert_array_equal(before, predict(model, sample, other))
    return dict(d1_private_inputs_and_scales_isolated=True, labels_and_q90_not_used=True,
                forecast_only_signature=True, explicit_scale_interface=True,
                frozen_branch_eval=not getattr(model, "source_encoder", model.core.encoder).training)


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    model.train()
    total, clipped, batches, maximum = 0., 0, 0, 0.
    order = rng.permutation(len(target))
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start + 128])
        sample = [x[take] for x in inputs]
        optimizer.zero_grad(set_to_none=True)
        raw = model(*sample)
        loss = (loss_elements(model, raw, target[take], sample[-1]) * weight[take, None]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite source-history objective")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite source-history gradient")
        clipped += int(norm > 1.)
        maximum = max(maximum, norm)
        optimizer.step()
        total += float(loss.detach()) * len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total / len(target), clipped_batches=clipped, batches=batches,
                maximum_gradient_norm=maximum, encoder_trainable=any(p.requires_grad for p in model.encoder.parameters()))
