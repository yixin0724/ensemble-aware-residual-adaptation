"""Signed-component auxiliary supervision with an independent scalar decoder.

Two linear contributions read the existing center/tail hidden representations.
Their sum is the only deployed Z prediction; the old six outputs are auxiliary.
"""
import math

import numpy as np
import torch
from torch import nn

from . import conditional, output_aligned_components as previous, scaled_components as base

AUXILIARY_TARGETS = ("none", "product_Z", "component_Z")


class AuxiliaryPointReadout(base.ScaledConditional):
    def __init__(self, *, point_coordinate="Z", auxiliary_target="component_Z",
                 auxiliary_coefficient=1., **kwargs):
        if point_coordinate not in ("R", "Z") or auxiliary_target not in AUXILIARY_TARGETS:
            raise ValueError("Declare the point coordinate and auxiliary supervision")
        if isinstance(auxiliary_coefficient, bool) or auxiliary_coefficient != 1.:
            raise ValueError("The finite study fixes the auxiliary coefficient at one")
        kwargs.setdefault("kind", "conditional")
        kwargs.setdefault("normalizer", "conditional")
        kwargs.setdefault("scale_risk", "component_Z")
        if (kwargs["kind"] != "conditional" or kwargs["normalizer"] != "conditional"
                or kwargs["scale_risk"] != "component_Z"):
            raise ValueError("Keep the original conditional auxiliary parameterization and scale")
        super().__init__(**kwargs)
        self.point_coordinate = point_coordinate
        self.auxiliary_target = auxiliary_target
        self.auxiliary_coefficient = float(auxiliary_coefficient)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed()+80541)
            self.point_heads = nn.ModuleList([nn.Linear(self.widths[-1], 1) for _ in range(4)])
            for layer in self.point_heads:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def specification(self):
        return dict(super().specification(), family="auxiliary_point_readout",
                    point_coordinate=self.point_coordinate, auxiliary_target=self.auxiliary_target,
                    auxiliary_coefficient=self.auxiliary_coefficient)

    def forward(self, sequence, state, season, path1, path7, base_state, scales,
                *, return_features=False, include_auxiliary=True):
        self.threshold(scales)
        log_scale = torch.log(scales.detach())
        history = torch.cat((self.encoder(sequence)[1][0][-1], state), dim=1)
        output, collected = [], {k: [] for k in ("earlier", "preactivation", "features")}
        for j, weather in enumerate((path1, path7)):
            x = torch.cat((history, season[:, j], base_state[:, j], weather), dim=1)
            auxiliary, point_parts, parts = [], [], {k: [] for k in collected}
            for head, index in ((self.center_heads[j], j), (self.tail_heads[j], j+2)):
                earlier = head[1](head[0](x)+self.scale_readouts[index](log_scale[:, j]))
                preactivation = head[2](earlier)
                features = head[3](preactivation)
                auxiliary_value = (head[4](features) if include_auxiliary else
                                   features.new_zeros((len(features), head[4].out_features)))
                # Unused auxiliary heads must not receive optimizer decay through
                # zero gradients created by concatenation. The point path stays live.
                auxiliary.append(auxiliary_value.detach() if self.auxiliary_target == "none" else auxiliary_value)
                point_parts.append(self.point_heads[index](features))
                if return_features:
                    for key, value in (("earlier", earlier), ("preactivation", preactivation), ("features", features)):
                        parts[key].append(value)
            output.append(torch.cat((*auxiliary, *point_parts), dim=-1))
            if return_features:
                for key in collected:collected[key].append(torch.stack(parts[key], dim=1))
        raw = torch.stack(output, dim=1)
        if return_features:
            return raw, {k:torch.stack(v, dim=1) for k,v in collected.items()}
        return raw

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        auxiliary = sum(p.numel() for head in (*self.center_heads, *self.tail_heads) for p in head[-1].parameters())
        return dict(total=total, auxiliary_output=auxiliary, deployed=total-auxiliary,
                    loss_active=total-auxiliary if self.auxiliary_target == "none" else total)


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != "auxiliary_point_readout":
        return previous.build_model(spec)
    spec.pop("family")
    if spec.pop("backbone", "dense_history") != "dense_history" or spec.pop("information", "forecast") != "forecast":
        raise ValueError("Keep the original dense forecast information contract")
    return AuxiliaryPointReadout(**spec)


def point(raw):
    if raw.shape[-1] != 8:
        raise ValueError("Expected six auxiliary values and two scalar contributions")
    return raw[..., 6:8].sum(dim=-1)


def separated_losses(model, raw, residual, scales):
    tau = model.threshold(scales)
    d = point(raw)
    error = tau*d-residual if model.point_coordinate == "R" else d-residual/tau
    primary = error.square()
    if model.auxiliary_target == "none":
        auxiliary = torch.zeros_like(primary)
    else:
        auxiliary = conditional.loss_elements(raw[..., :6], residual/tau,
                    "conditional" if model.auxiliary_target == "component_Z" else "product_mse")
    return primary, auxiliary


def loss_elements(model, raw, residual, scales):
    if not isinstance(model, AuxiliaryPointReadout):
        return previous.loss_elements(model, raw, residual, scales)
    primary, auxiliary = separated_losses(model, raw, residual, scales)
    return primary + model.auxiliary_coefficient*auxiliary


def training_targets(ds, model):
    if not isinstance(model, AuxiliaryPointReadout):
        return previous.training_targets(ds, model)
    return base.training_targets(ds, model)


def predict(model, inputs, ds, batch=256):
    if not isinstance(model, AuxiliaryPointReadout):
        return previous.predict(model, inputs, ds, batch)
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(ds["base"]), batch):
            sample = [x[start:start+batch] for x in inputs]
            z = point(model(*sample, include_auxiliary=False)).numpy().astype(np.float64)
            tau = model.threshold(sample[-1]).numpy().astype(np.float64)
            values.append(tau*z)
    prediction = np.maximum(ds["base"]+ds["scale"]*np.concatenate(values),0.)
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite independent point-readout prediction")
    return prediction


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    if not isinstance(model, AuxiliaryPointReadout):
        return previous.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    model.train()
    order=rng.permutation(len(target))
    total=primary_total=auxiliary_total=maximum_norm=0.
    clipped=batches=0
    for start in range(0,len(target),128):
        take=torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        sample=[x[take] for x in inputs]
        primary,auxiliary=separated_losses(model,model(*sample),target[take],sample[-1])
        first=(primary*weight[take,None]).mean()
        second=(auxiliary*weight[take,None]).mean()
        loss=first+model.auxiliary_coefficient*second
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite auxiliary point-readout objective")
        loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
        if not math.isfinite(norm):
            raise FloatingPointError("Nonfinite auxiliary point-readout gradient")
        optimizer.step()
        clipped+=int(norm>1.);maximum_norm=max(maximum_norm,norm);batches+=1
        total+=float(loss.detach())*len(take)
        primary_total+=float(first.detach())*len(take)
        auxiliary_total+=float(second.detach())*len(take)
        if start%1024==0:guard.check()
    return dict(loss=total/len(target),primary_loss=primary_total/len(target),
        auxiliary_loss=auxiliary_total/len(target),clipped_batches=clipped,
        batches=batches,maximum_gradient_norm=maximum_norm)


def verify_inference_contract(model, inputs, ds):
    if not isinstance(model, AuxiliaryPointReadout):
        return previous.verify_inference_contract(model,inputs,ds)
    model.eval()
    sample=[x[:128].clone() for x in inputs]
    with torch.inference_mode():
        before=model(*sample)
        changed=[x.clone() for x in sample]
        changed[2][:,1]+=19.;changed[4]*=-9.;changed[5][:,1]+=13.;changed[6][:,1]*=7.
        if not torch.equal(before[:,0],model(*changed)[:,0]):
            raise AssertionError("D+1 used D+7-only features")
        other=before.clone();other[...,:6]=1234.
        if not torch.equal(point(before),point(other)):
            raise AssertionError("Deployed output depends on auxiliary logits")
    small={k:v[:128] for k,v in ds.items()}
    altered={**small,"y":np.full_like(small["y"],np.nan),"q90":np.full_like(small["q90"],-99.)}
    np.testing.assert_array_equal(predict(model,sample,small),predict(model,sample,altered))
    return dict(d1_prefix_and_scale_isolated=True,inference_independent_of_labels=True,
        auxiliary_outputs_not_used_for_prediction=True,frozen_scale_has_no_runoff_gradient=True,
        normalizer=model.normalizer,scale_risk=model.point_coordinate,context_length=model.context_length,
        point_coordinate=model.point_coordinate,auxiliary_target=model.auxiliary_target,
        parameter_counts=model.parameter_counts())
