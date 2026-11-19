"""Train-only paired reference forcing, with an unchanged forecast core.

Reference days stop at the Q endpoint. The final weather storage position is
an artificial physical-zero placeholder, transformed by the original scaler.
Only the historical encoder is shared with the auxiliary private readouts.
"""
from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn

from . import output_aligned_components as core_api
from .forecast_perturbations import path_features
from .raw_inputs import standardize

LEADS = (1, 7)
PATH_KEYS = ("path1", "path7")


def endpoint_path(precipitation, scaler):
    """Append a fixed placeholder after three/nine genuinely supplied days."""
    rain = np.asarray(precipitation, dtype=np.float64)
    if rain.ndim != 2 or rain.shape[1] not in (3, 9) or not len(rain):
        raise ValueError("Supply exactly three or nine endpoint-bounded days")
    if not np.isfinite(rain).all() or (rain < 0).any():
        raise ValueError("Missing reference rain must be masked before encoding")
    padded = np.column_stack((rain, np.zeros(len(rain))))
    return standardize(path_features(padded), scaler)


def forecast_auxiliary_paths(ds, scalers):
    """A deterministic function of the forecast values actually exposed."""
    result = {}
    for key, count in zip(PATH_KEYS, (3, 9)):
        encoded = np.asarray(ds[key])
        mean = np.asarray(scalers[key]["mean"], dtype=np.float64)
        std = np.asarray(scalers[key]["std"], dtype=np.float64)
        expected = 6+2*(count+1)
        if (encoded.ndim != 2 or encoded.shape[1] != expected or mean.shape != (expected,)
                or std.shape != mean.shape or not np.isfinite(encoded).all()
                or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()):
            raise ValueError("Forecast columns and frozen scales must match")
        columns = np.arange(6, 6+2*count, 2)
        rain = np.maximum(0., encoded[:, columns].astype(np.float64)*std[columns]+mean[columns])
        result[key] = endpoint_path(rain, scalers[key])
    return result


def reference_auxiliary_paths(issues, reference_days, precipitation, scalers, cutoff, *, delay_days=2):
    """One basin's fixed training reference, bounded before any value lookup."""
    issue = np.asarray(issues, dtype="datetime64[D]")
    days = np.asarray(reference_days, dtype="datetime64[D]")
    rain = np.asarray(precipitation, dtype=np.float64)
    boundary = np.datetime64(cutoff, "D")
    if (issue.ndim != 1 or not len(issue) or np.isnat(issue).any()
            or days.ndim != 1 or not len(days) or np.isnat(days).any()
            or (np.diff(days).astype(int) <= 0).any() or rain.shape != days.shape
            or np.isnat(boundary) or isinstance(delay_days, bool) or not isinstance(delay_days, int)
            or delay_days < 0):
        raise ValueError("Declare explicit ordered reference days and a mature cutoff")
    if (days+np.timedelta64(delay_days, "D") > boundary).any():
        raise ValueError("Reference reader must not parse values after this phase's cutoff")
    result, valid, last_day = {}, [], []
    for key, h in zip(PATH_KEYS, LEADS):
        wanted = issue[:, None]+np.arange(-1, h+1).astype("timedelta64[D]")
        where = np.searchsorted(days, wanted)
        safe = np.minimum(where, len(days)-1)
        present = (where < len(days)) & (days[safe] == wanted)
        values = rain[safe]
        usable = present & np.isfinite(values) & (values >= 0)
        end = issue+np.timedelta64(h, "D")
        admitted = usable.all(axis=1) & (end+np.timedelta64(delay_days, "D") <= boundary)
        finite = np.where(admitted[:, None], values, 0.)
        result[key] = endpoint_path(finite, scalers[key])
        valid.append(admitted)
        last_day.append(end)
    return result, np.column_stack(valid), np.column_stack(last_day)


def auxiliary_weights(site_index, valid, basin_count):
    site, mask = np.asarray(site_index), np.asarray(valid)
    if (site.ndim != 1 or site.dtype.kind not in "iu" or mask.shape != (len(site), 2)
            or mask.dtype != bool or set(np.unique(site)) != set(range(basin_count))):
        raise ValueError("Keep every declared basin and the two endpoint masks")
    weight = np.zeros(mask.shape, dtype=np.float32)
    for j in range(2):
        counts = np.bincount(site[mask[:, j]], minlength=basin_count)
        if (counts == 0).any():
            raise ValueError("An auxiliary basin/endpoint has no mature support")
        keep = mask[:, j]
        weight[keep, j] = len(site)/(basin_count*counts[site[keep]])
        np.testing.assert_allclose(np.bincount(site, weights=weight[:, j], minlength=basin_count)/len(site),
                                   np.full(basin_count, 1/basin_count), rtol=2e-7, atol=1e-9)
    return weight


def replace_paths(inputs, paths):
    if len(inputs) != 7 or len(paths) != 2:
        raise ValueError("Use the original seven forecast inputs and two replacement paths")
    if paths[0].shape != inputs[3].shape or paths[1].shape != inputs[4].shape:
        raise ValueError("Auxiliary paths must preserve the two original feature widths")
    return [*inputs[:3], *paths, *inputs[5:]]


class AuxiliaryReadouts(nn.Module):
    """Private endpoint heads; the original core's encoder is never copied."""
    def __init__(self, core):
        super().__init__()
        for name in ("center_heads", "tail_heads", "scale_readouts"):
            if not hasattr(core, name):
                raise ValueError("Use the C/R/Z core with explicit matched readouts")
            setattr(self, name, deepcopy(getattr(core, name)))
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.

    def _head(self, head, x, scales, index):
        value = head[0](x)+self.scale_readouts[index](scales)
        for layer in head[1:]:
            value = layer(value)
        return value

    def forward(self, hidden, inputs, paths):
        if hidden.ndim != 2 or hidden.shape[1] != 32:
            raise ValueError("The original historical encoder must yield 32 values")
        sample = replace_paths(inputs, paths)
        history = torch.cat((hidden, sample[1]), dim=1)
        scale = torch.log(sample[-1].detach())
        values = []
        for j, weather in enumerate(paths):
            x = torch.cat((history, sample[2][:, j], sample[5][:, j], weather), dim=1)
            center = self._head(self.center_heads[j], x, scale[:, j], j)
            tail = self._head(self.tail_heads[j], x, scale[:, j], j+2)
            values.append(torch.cat((center, tail), dim=-1))
        return torch.stack(values, dim=1)


class PairedReference(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
        self.auxiliary = AuxiliaryReadouts(core)

    def forward(self, *inputs):
        return self.core(*inputs)

    def forward_training(self, inputs, paths):
        hidden = []
        def capture(module, args, result):
            hidden.append(result[1][0][-1])
        handle = self.core.encoder.register_forward_hook(capture)
        try:
            raw = self.core(*inputs)
        finally:
            handle.remove()
        if len(hidden) != 1:
            raise ValueError("Run the forecast encoder exactly once")
        return raw, self.auxiliary(hidden[0], inputs, paths)

    def training_specification(self):
        return dict(core=self.core.specification(), auxiliary="same-family private endpoint readouts",
            shared="historical encoder only", auxiliary_dropout=0., lead_days=LEADS,
            reference_positions=[3, 9], last_position="physical-zero placeholder",
            inference="unmodified original core")


def train_paired_epoch(model, optimizer, inputs, target, weight, paths, aux_weight, rng, guard, *, coefficient=1.):
    if not isinstance(model, PairedReference) or not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("Require a paired model and nonnegative auxiliary coefficient")
    if coefficient == 0:
        return core_api.train_epoch(model.core, optimizer, inputs, target, weight, rng, guard)
    n = len(target)
    if aux_weight.shape != (n, 2) or any(len(p) != n for p in paths):
        raise ValueError("Auxiliary support cannot change main training rows")
    if not bool(torch.isfinite(aux_weight).all()) or bool((aux_weight < 0).any()):
        raise ValueError("Use finite nonnegative auxiliary weights")
    model.train()
    order = rng.permutation(n)
    totals = np.zeros(3)
    clipped = aux_clipped = batches = 0
    max_norm = max_aux_norm = 0.
    for start in range(0, n, 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        sample = [x[take] for x in inputs]
        raw, other = model.forward_training(sample, [p[take] for p in paths])
        main = (core_api.loss_elements(model.core, raw, target[take], sample[-1])*weight[take, None]).mean()
        extra = (core_api.loss_elements(model.core, other, target[take], sample[-1])*aux_weight[take]).mean()
        loss = main+coefficient*extra
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite paired-forcing training loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.core.parameters(), 1.))
        aux_norm = float(torch.nn.utils.clip_grad_norm_(model.auxiliary.parameters(), 1.))
        if not np.isfinite(norm+aux_norm):
            raise FloatingPointError("Nonfinite paired-forcing gradient")
        optimizer.step()
        totals += np.asarray([float(loss.detach()), float(main.detach()), float(extra.detach())])*len(take)
        clipped += int(norm > 1.); aux_clipped += int(aux_norm > 1.)
        max_norm = max(max_norm, norm); max_aux_norm = max(max_aux_norm, aux_norm); batches += 1
        if start % 1024 == 0:
            guard.check()
    total, main, extra = totals/n
    return dict(loss=float(total), main_loss=float(main), auxiliary_loss=float(extra), coefficient=coefficient,
        clipped_batches=clipped, auxiliary_clipped_batches=aux_clipped, batches=batches,
        maximum_gradient_norm=max_norm, maximum_auxiliary_gradient_norm=max_aux_norm)


def train_reference_epoch(core, optimizer, inputs, target, paths, weight, rng, guard):
    """Ordinary whole-core pretraining; only available reference losses count."""
    n = len(target)
    if weight.shape != (n, 2) or not bool(torch.isfinite(weight).all()) or bool((weight < 0).any()):
        raise ValueError("Reference pretraining requires two explicit finite weight columns")
    core.train()
    order = rng.permutation(n)
    total = 0.; clipped = batches = skipped = 0; maximum = 0.
    for start in range(0, n, 128):
        take = torch.as_tensor(order[start:start+128])
        if not bool((weight[take] > 0).any()):
            skipped += 1
            continue
        optimizer.zero_grad(set_to_none=True)
        sample = replace_paths([x[take] for x in inputs], [p[take] for p in paths])
        raw = core(*sample)
        loss = (core_api.loss_elements(core, raw, target[take], sample[-1])*weight[take]).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite reference pretraining loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(core.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite reference pretraining gradient")
        optimizer.step()
        total += float(loss.detach())*len(take)
        clipped += int(norm > 1.); maximum = max(maximum, norm); batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/n, clipped_batches=clipped, batches=batches, skipped_zero_support_batches=skipped,
                maximum_gradient_norm=maximum)
