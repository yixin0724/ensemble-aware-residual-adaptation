"""Independent member graphs with complete-Q ensemble risk (revision 2).

The I/J interpolation is established negative-correlation/ensemble training,
adapted here to the complete nonnegative runoff prediction and optional signed
component supervision. See the joint-forecast-training protocol for attribution.
Inference checkpoints exclude transient dropout streams; those are exposed
separately and are not a claim of a resumable within-epoch training checkpoint.
"""
import copy

import numpy as np
import torch
from torch import nn

from . import conditional, scaled_components as base


# Coefficients of mean component loss, mean individual point risk, joint risk.
OBJECTIVES = {
    "C": (1., 0., 0.),
    "CI": (.5, .5, 0.),
    "CJ": (.5, .25, .25),
    "I": (0., 1., 0.),
    "IJ": (0., .5, .5),
}


class IndependentForecastGroup(nn.Module):
    def __init__(self, *, member_specification, objective, member_seeds):
        super().__init__()
        if objective not in OBJECTIVES:
            raise ValueError("Undeclared individual/ensemble risk mixture")
        if (len(member_seeds) != 3 or len(set(member_seeds)) != 3
                or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in member_seeds)):
            raise ValueError("Declare three distinct nonnegative member seeds")
        spec = copy.deepcopy(member_specification)
        if (spec.get("family") != "scale_conditional" or spec.get("kind") != "conditional"
                or spec.get("normalizer") != "conditional" or spec.get("scale_risk") != "component_Z"):
            raise ValueError("Retain the original conditional-scale six-output member")
        self.member_specification = spec
        self.objective = objective
        self.member_seeds = tuple(member_seeds)
        networks, streams = [], []
        for seed in self.member_seeds:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                networks.append(base.build_model(spec))
                streams.append(torch.get_rng_state().clone())
        self.networks = nn.ModuleList(networks)
        self._dropout_streams = streams

    def specification(self):
        return dict(family="independent_joint_forecast", objective=self.objective,
                    member_specification=copy.deepcopy(self.member_specification),
                    member_seeds=list(self.member_seeds))

    def training_runtime_state(self):
        return [s.clone() for s in self._dropout_streams]

    def forward(self, *inputs):
        values = []
        for index, network in enumerate(self.networks):
            if self.training:
                with torch.random.fork_rng(devices=[]):
                    torch.set_rng_state(self._dropout_streams[index])
                    values.append(network(*inputs))
                    self._dropout_streams[index] = torch.get_rng_state().clone()
            else:
                values.append(network(*inputs))
        return torch.stack(values, dim=1)


def build_model(specification):
    spec = copy.deepcopy(specification)
    if spec.pop("family", None) != "independent_joint_forecast":
        raise ValueError("Expected the declared independent forecast group")
    return IndependentForecastGroup(**spec)


def training_targets(ds, model):
    y, anchor, scale = (ds[k].astype(np.float64) for k in ("y", "base", "scale"))
    if (y.shape != anchor.shape or y.shape != scale.shape or y.ndim != 2 or y.shape[1] != 2
            or not all(np.isfinite(a).all() for a in (y, anchor, scale))
            or (y < 0).any() or (anchor < 0).any() or (scale <= 0).any()):
        raise ValueError("Finite nonnegative targets/anchors and positive per-lead scales are required")
    residual = ((y-anchor)/scale).astype(np.float32).astype(np.float64)
    return torch.from_numpy(np.stack((residual, y, anchor, scale), axis=-1))


def tensor_mean(points):
    """Arithmetic mean of complete member points, anchored for constant identity."""
    first = points[:, 0]
    return first + (points-first[:, None]).sum(dim=1)/points.shape[1]


def point_mean(points):
    first = points[:, 0]
    return first + (points-first[:, None]).sum(axis=1)/points.shape[1]


def loss_terms(model, raw, target, scales):
    if raw.ndim != 4 or tuple(raw.shape[1:]) != (3, 2, 6):
        raise ValueError("Expected batch, three members, two leads, six raw outputs")
    if target.ndim != 3 or tuple(target.shape[1:]) != (2, 4) or target.dtype != torch.float64:
        raise ValueError("Targets must retain R32, y64, B64 and s64")
    residual = target[..., 0].to(dtype=torch.float32)
    y, anchor, scale = (target[..., i] for i in (1, 2, 3))
    tau = model.networks[0].threshold(scales).to(dtype=torch.float64)
    unit = scale*tau
    component, member_points, member_errors = [], [], []
    for index, member in enumerate(model.networks):
        value = raw[:, index].contiguous()
        component.append(base.loss_elements(member, value, residual, scales))
        z = base.normalized_prediction(member, value).to(dtype=torch.float64)
        # Preserve the established inference order s * (tau * z). Compute each
        # individual risk in its own 2-D graph before the ensemble operations.
        unconstrained = anchor+scale*(tau*z)
        point = torch.where(unconstrained < 0., torch.zeros_like(unconstrained), unconstrained)
        member_points.append(point)
        member_errors.append((point-y)/unit)
    points = torch.stack(member_points, dim=1)
    mean = tensor_mean(points)
    error = torch.stack(member_errors, dim=1)
    individual = error.square().mean(dim=1)
    joint = ((mean-y)/unit).square()
    disagreement = ((points-mean[:, None])/unit[:, None]).square().mean(dim=1)
    return dict(component=torch.stack(component, dim=1), member_error=error,
                individual=individual, joint=joint, disagreement=disagreement,
                member_points=points, prediction=mean,
                _component_parts=component, _error_parts=member_errors)


def loss_elements(model, raw, target, scales):
    terms = loss_terms(model, raw, target, scales)
    c, i, j = OBJECTIVES[model.objective]
    return c*terms["component"].mean(dim=1) + i*terms["individual"] + j*terms["joint"]


def training_loss(model, raw, target, scales, weight):
    """Return K times the mean-member objective without scaling individual grads.

For C/I-only, summing each member's own mean loss before backpropagation
preserves the original per-member loss reduction and gradient magnitude.
"""
    terms = loss_terms(model, raw, target, scales)
    c, i, j = OBJECTIVES[model.objective]
    pieces = []
    for member in range(3):
        if c:
            pieces.append(c*(terms["_component_parts"][member]*weight[:, None]).mean())
        if i:
            pieces.append(i*(terms["_error_parts"][member].square()*weight[:, None]).mean())
    if j:
        pieces.append(3*j*(terms["joint"]*weight[:, None]).mean())
    return sum(pieces), terms


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    model.train()
    order = rng.permutation(len(target))
    total, batches = 0., 0
    clipped = [0, 0, 0]
    maximum = [0., 0., 0.]
    risks = dict(component=0., individual=0., joint=0., disagreement=0.)
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        sample = [x[take] for x in inputs]
        optimizer.zero_grad(set_to_none=True)
        raw = model(*sample)
        loss, terms = training_loss(model, raw, target[take], sample[-1], weight[take])
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite joint training objective")
        loss.backward()
        for index, member in enumerate(model.networks):
            norm = float(torch.nn.utils.clip_grad_norm_(member.parameters(), 1.))
            if not np.isfinite(norm):
                raise FloatingPointError("Nonfinite member gradient")
            clipped[index] += int(norm > 1.)
            maximum[index] = max(maximum[index], norm)
        optimizer.step()
        total += float(loss.detach())/3*len(take)
        for key in risks:
            value = terms[key].detach()
            if key == "component":
                value = value.mean(dim=1)
            risks[key] += float((value*weight[take, None]).mean())*len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/len(target), batches=batches,
                clipped_member_batches=clipped, maximum_member_gradient_norm=maximum,
                weighted_batch_risks={k:v/len(target) for k,v in risks.items()})


def predict_members(model, inputs, ds, batch=256):
    model.eval()
    # Decode each complete member using the established float32/float64 path.
    points = np.stack([base.predict(member, inputs, ds, batch) for member in model.networks], axis=1)
    if not np.isfinite(points).all() or (points < 0).any():
        raise FloatingPointError("Invalid member runoff prediction")
    return points


def predict(model, inputs, ds, batch=256):
    result = point_mean(predict_members(model, inputs, ds, batch))
    if not np.isfinite(result).all() or (result < 0).any():
        raise FloatingPointError("Invalid ensemble runoff prediction")
    return result


def verify_inference_contract(model, inputs, ds):
    sample = [x[:128].clone() for x in inputs]
    small = {k:v[:128] for k,v in ds.items()}
    model.eval()
    streams = model.training_runtime_state()
    global_state = torch.get_rng_state().clone()
    with torch.inference_mode():
        raw = model(*sample)
        changed = [x.clone() for x in sample]
        changed[2][:, 1] += 19.
        changed[4] *= -9.
        changed[5][:, 1] += 13.
        changed[6][:, 1] *= 7.
        torch.testing.assert_close(raw[:, :, 0], model(*changed)[:, :, 0], rtol=0, atol=0)
    first = predict(model, sample, small)
    poisoned = dict(small, y=np.full_like(small["y"], np.nan), q90=np.full_like(small["q90"], -999.))
    np.testing.assert_array_equal(first, predict(model, sample, poisoned))
    if any(not torch.equal(a,b) for a,b in zip(streams, model.training_runtime_state())):
        raise AssertionError("Inference changed a member dropout stream")
    torch.testing.assert_close(global_state, torch.get_rng_state(), rtol=0, atol=0)
    addresses = [{p.data_ptr() for p in member.parameters()} for member in model.networks]
    if any(addresses[a]&addresses[b] for a in range(3) for b in range(a)):
        raise AssertionError("Member parameters are shared")
    return dict(d1_prefix_and_scale_isolated=True, inference_independent_of_labels=True,
                independent_parameters=True, inference_preserves_dropout_streams=True,
                members=3, objective=model.objective, final_prediction="mean of nonnegative member Q")
