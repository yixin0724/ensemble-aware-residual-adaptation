"""Unadopted shared-member prototype for the existing daily response models.

Inspired by the input adapters and private outputs of TabM-mini. This retains
our residual/LayerNorm history encoder and separate forecast branches; it is
not the authors' TabM implementation. See shared-members-design-v1.md.
"""
import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import conditional, dense, distribution, mean_distribution, models


def signs(shape, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, 2, shape, generator=generator).to(torch.float32) * 2 - 1


class MemberOutput(nn.Module):
    def __init__(self, original, members):
        super().__init__()
        if not isinstance(original, nn.Linear) or original.bias is None:
            raise ValueError("Require the original affine output layer")
        self.in_features, self.out_features = original.in_features, original.out_features
        self.weight = nn.Parameter(original.weight.detach().unsqueeze(0).repeat(members, 1, 1))
        self.bias = nn.Parameter(original.bias.detach().unsqueeze(0).repeat(members, 1))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != len(self.weight) or x.shape[2] != self.in_features:
            raise ValueError("Expected batch, member, hidden feature axes")
        return torch.einsum("bkd,kod->bko", x, self.weight) + self.bias

    def one(self, x, member):
        return F.linear(x, self.weight[member], self.bias[member])


class ScaledInputLinear(nn.Linear):
    """Keep input multiplication order when making a frozen member view."""
    def __init__(self, original, scale):
        super().__init__(original.in_features, original.out_features,
            bias=original.bias is not None, dtype=original.weight.dtype)
        with torch.no_grad():
            self.weight.copy_(original.weight)
            if self.bias is not None: self.bias.copy_(original.bias)
        self.register_buffer("input_scale", scale.detach().clone())

    def forward(self, x):
        return F.linear(x * self.input_scale, self.weight, self.bias)


class ScaledHistory(nn.Module):
    def __init__(self, encoder, scale):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("input_scale", scale.detach().clone())

    def forward(self, sequence):
        return self.encoder(sequence * self.input_scale)


class MemberView(nn.Module):
    """Ephemeral copy for the original ordinary delayed-readout interface.

Persist the shared parent checkpoint and member number. The original dense
loader alone does not reconstruct this view's explicit input adapters.
"""
    def __init__(self, network, owner_specification, member):
        super().__init__()
        self.network = network
        self.owner_specification = copy.deepcopy(owner_specification)
        self.member = member
        for name in ("kind", "density", "components", "epsilon", "context_length", "target_noise"):
            if hasattr(network, name): setattr(self, name, getattr(network, name))

    @property
    def heads(self):
        return self.network.heads

    @property
    def center_heads(self):
        return self.network.center_heads

    @property
    def tail_heads(self):
        return self.network.tail_heads

    def forward(self, *inputs):
        return self.network(*inputs)

    def specification(self):
        return dict(family="shared_dense_member_view", parent=self.owner_specification,
            member=self.member, storage="shared parent checkpoint and member identity")


class SharedDenseMembers(nn.Module):
    def __init__(self, base_model, members=3):
        super().__init__()
        if isinstance(members, bool) or not isinstance(members, int) or members < 1:
            raise ValueError("Positive integer member count required")
        self.base = dense.build_model(base_model)
        self.base_model = self.base.specification()
        # The established plain response specification omits this default.
        self.base_model.setdefault("family", "response")
        self.members = members
        self.context_length = self.base.context_length
        self.family = self.base_model["family"]
        if self.family == "conditional" and self.base.kind not in ("conditional", "product_mse"):
            raise ValueError("This prototype keeps C or its same-structure point control")
        if self.family == "response" and self.base.kind not in ("plain_mse", "plain_huber"):
            raise ValueError("Plain point controls required")
        if self.family == "mean_distribution" and (self.base.density != "cmal" or self.base.components != 3):
            raise ValueError("Preserve the ordinary three-component CMAL")
        seed = torch.initial_seed()
        self.history_scale = nn.Parameter(signs((members, self.context_length, 6), seed + 17831))
        self.lead_scales = nn.ParameterList()
        for lead in range(2):
            heads = self._heads(lead)
            width = heads[0][0].in_features
            if any(h[0].in_features != width for h in heads):
                raise ValueError("Branches must share the same physical input fields")
            self.lead_scales.append(nn.Parameter(signs((members, width), seed + 17837 + lead)))
            for head in heads: head[-1] = MemberOutput(head[-1], members)

    def _heads(self, lead):
        return ([self.base.center_heads[lead], self.base.tail_heads[lead]]
            if self.family == "conditional" else [self.base.heads[lead]])

    def specification(self):
        return dict(family="shared_dense_members", base_model=copy.deepcopy(self.base_model),
            members=self.members, initialization="random_signs", shared_layer_norm_affine=True,
            canonical_inference="serial member, batch 256")

    def _validate(self, sequence):
        if sequence.ndim != 3 or sequence.shape[1:] != (self.context_length, 6):
            raise ValueError("Expected the declared six-channel history window")

    def forward(self, sequence, state, season, path1, path7, base_state):
        """Training forward with member-batched encoder and private outputs."""
        self._validate(sequence)
        batch = len(sequence)
        adapted = sequence[:, None] * self.history_scale[None]
        history = self.base.encoder.embedding(adapted.reshape(batch * self.members, self.context_length, 6))
        history = history.reshape(batch, self.members, 32)
        state = state[:, None].expand(-1, self.members, -1)
        output = []
        for lead, weather in enumerate((path1, path7)):
            fields = [history, state] + [x[:, None].expand(-1, self.members, -1)
                for x in (season[:, lead], base_state[:, lead], weather)]
            x = torch.cat(fields, -1) * self.lead_scales[lead]
            output.append(torch.cat([h[-1](h[:-1](x)) for h in self._heads(lead)], -1))
        return torch.stack(output, dim=2)

    def forward_member(self, inputs, member):
        if isinstance(member, bool) or not isinstance(member, int) or not 0 <= member < self.members:
            raise ValueError("Unknown ensemble member")
        sequence, state, season, path1, path7, base_state = inputs
        self._validate(sequence)
        history = self.base.encoder.embedding(sequence * self.history_scale[member])
        history = torch.cat((history, state), -1)
        output = []
        for lead, weather in enumerate((path1, path7)):
            x = torch.cat((history, season[:, lead], base_state[:, lead], weather), -1)
            x = x * self.lead_scales[lead][member]
            output.append(torch.cat([h[-1].one(h[:-1](x), member) for h in self._heads(lead)], -1))
        return torch.stack(output, dim=1)

    def member_view(self, member):
        """Copy a member, preserve function order and isolate later local state."""
        if isinstance(member, bool) or not isinstance(member, int) or not 0 <= member < self.members:
            raise ValueError("Unknown ensemble member")
        with torch.random.fork_rng(devices=[]):
            view = copy.deepcopy(self.base)
            view.encoder = ScaledHistory(view.encoder, self.history_scale[member])
            for lead in (0, 1):
                heads = ([view.center_heads[lead], view.tail_heads[lead]]
                    if self.family == "conditional" else [view.heads[lead]])
                for head in heads:
                    head[0] = ScaledInputLinear(head[0], self.lead_scales[lead][member])
                    saved = head[-1]
                    head[-1] = nn.Linear(saved.in_features, saved.out_features)
                    with torch.no_grad():
                        head[-1].weight.copy_(saved.weight[member])
                        head[-1].bias.copy_(saved.bias[member])
            return MemberView(view, self.specification(), member).eval()


def build_model(specification):
    spec = copy.deepcopy(specification)
    if spec.pop("family", None) != "shared_dense_members":
        raise ValueError("Expected the shared-member prototype specification")
    if spec.pop("initialization", "random_signs") != "random_signs":
        raise ValueError("Undeclared initialization")
    if spec.pop("shared_layer_norm_affine", True) is not True:
        raise ValueError("Keep the shared LayerNorm affine parameters")
    if spec.pop("canonical_inference", "serial member, batch 256") != "serial member, batch 256":
        raise ValueError("Preserve the declared member inference order")
    return SharedDenseMembers(**spec)


def point(model, output):
    if model.family == "conditional":
        center, _, _, tail = conditional.decode(output)
        return center + tail
    if model.family == "mean_distribution":
        return mean_distribution.mixture_mean(output, "cmal", 3, model.base.epsilon)
    return output.sum(-1)


def training_targets(ds, model):
    return dense.training_targets(ds, model.base)


def loss_elements(model, output, target):
    """Explicitly expand event labels: gather does not broadcast member axes."""
    if output.ndim != 4 or output.shape[1:3] != (model.members, 2):
        raise ValueError("Expected batch, member, lead, raw output axes")
    if model.family == "mean_distribution":
        expanded = target[:, None].expand(-1, model.members, -1, -1)
        residual = distribution.noisy_target(expanded, model.base.target_noise)
        return mean_distribution.loss_elements(output, residual, "cmal", 3, model.base.epsilon)
    residual = target[:, None].expand(-1, model.members, -1)
    if model.family == "conditional":
        return conditional.loss_elements(output, residual, model.base.kind)
    return models.loss_elements(output, residual, model.base.kind)


def predict_members(model, inputs, ds, batch=256):
    if batch != 256:
        raise ValueError("Canonical inference uses the original 256-row batch size")
    model.eval()
    predictions = []
    with torch.inference_mode():
        for member in range(model.members):
            pieces = []
            for start in range(0, len(ds["base"]), batch):
                raw = model.forward_member([x[start:start+batch] for x in inputs], member)
                pieces.append(point(model, raw).numpy().astype(np.float64))
            q = np.maximum(ds["base"] + ds["scale"] * np.concatenate(pieces), 0.)
            if not np.isfinite(q).all(): raise FloatingPointError("Nonfinite member point prediction")
            predictions.append(q)
    return np.stack(predictions)


def predict(model, inputs, ds, batch=256):
    return predict_members(model, inputs, ds, batch).mean(axis=0)


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    model.train(); order = rng.permutation(len(target))
    total, clipped, batches, maximum = 0., 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        raw = model(*[x[take] for x in inputs])
        elements = loss_elements(model, raw, target[take])
        if elements.shape != (len(take), model.members, 2):
            raise AssertionError("Every member and lead needs its own supervised loss")
        loss = (elements * weight[take, None, None]).mean()
        if not bool(torch.isfinite(loss)): raise FloatingPointError("Nonfinite shared loss")
        loss.backward()
        norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not math.isfinite(norm): raise FloatingPointError("Nonfinite shared gradient")
        optimizer.step()
        total += float(loss.detach()) * len(take); clipped += norm > 1
        maximum = max(maximum, norm); batches += 1
        if start % 1024 == 0: guard.check()
    return dict(loss=total/len(target), clipped_batches=int(clipped), batches=batches,
        maximum_gradient_norm=maximum, loss_averaged_over_members=True)


def verify_inference_contract(model, inputs, ds):
    sample = [x[:128].clone() for x in inputs]
    model.eval()
    with torch.inference_mode():
        changed = [x.clone() for x in sample]
        changed[2][:, 1] += 19.; changed[4] *= -9.; changed[5][:, 1] += 13.
        for member in range(model.members):
            before = model.forward_member(sample, member)
            if not torch.equal(before[:, 0], model.forward_member(changed, member)[:, 0]):
                raise AssertionError("D+1 reads a D+7-only feature")
    small = {k: v[:128] for k, v in ds.items()}
    prediction = predict_members(model, sample, small)
    without_labels = {k: v for k, v in small.items() if k not in ("y", "q90")}
    if not np.array_equal(prediction, predict_members(model, sample, without_labels)):
        raise AssertionError("Member inference depends on scoring labels")
    return dict(d1_prefix_isolated=True, inference_independent_of_labels=True,
        member_count=model.members, canonical_serial_member_inference=True,
        complete_Q_decoded_and_clipped_before_averaging=True)
