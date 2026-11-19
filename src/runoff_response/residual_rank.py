"""Joint residual-relation supervision on the existing dense conditional heads.

The ranking objective is independently implemented from Eq. (2) of Zha et al.,
Rank-N-Contrast, NeurIPS 2023. No author repository code is incorporated.
This is a single-view joint regularizer, not their two-stage visual experiment.
"""
import math
import numbers

import numpy as np
import torch

from . import conditional, dense
from .conditional import predict, training_targets


def finite_scalar(value, name, positive=False):
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or (value <= 0 if positive else value < 0)):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


def rank_anchor_losses(features, labels, temperature=2.):
    """Exact ordered-pair RNC, with equal label distances sharing a denominator.

    features: [N, D]; labels: scalar standardized residuals [N]. Return [N]
    anchor means. Sorting plus cumulative logsumexp avoids a cubic pair mask.
    No feature normalization, clipping, binning, or target reweighting is used.
    The caller may weight anchors; reference samples remain uniformly sampled.
    """
    temperature = finite_scalar(temperature, "temperature", positive=True)
    if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels):
        raise ValueError("Expected [N,D] features and [N] scalar labels")
    n = len(labels)
    if n < 2:
        return features.sum(dim=1) * 0.
    distance = (labels[:, None] - labels[None, :]).abs()
    similarity = -torch.cdist(features, features, p=2,
        compute_mode="donot_use_mm_for_euclid_dist") / temperature
    keep = ~torch.eye(n, dtype=torch.bool, device=features.device)
    distance = distance[keep].reshape(n, n-1)
    similarity = similarity[keep].reshape(n, n-1)
    ordered_distance, order = distance.sort(dim=1, stable=True)
    ordered_similarity = similarity.gather(1, order)
    suffix = torch.logcumsumexp(ordered_similarity.flip(1), dim=1).flip(1)
    new_group = torch.cat((torch.ones((n, 1), dtype=torch.bool, device=features.device),
                           ordered_distance[:, 1:] != ordered_distance[:, :-1]), dim=1)
    columns = torch.arange(n-1, device=features.device).expand(n, -1)
    group_start = torch.where(new_group, columns, torch.zeros_like(columns)).cummax(dim=1).values
    denominator = suffix.gather(1, group_start)
    return (denominator - ordered_similarity).mean(dim=1)


class ResidualRankDense(dense.DenseConditional):
    def __init__(self, coefficient=.1, temperature=2., kind="conditional", **kwargs):
        if kind not in ("conditional", "product_mse"):
            raise ValueError("Compare component supervision with the same-head point MSE")
        self.coefficient = finite_scalar(coefficient, "coefficient")
        self.temperature = finite_scalar(temperature, "temperature", positive=True)
        super().__init__(kind=kind, **kwargs)

    def forward_with_representation(self, sequence, state, season, path1, path7, base_state):
        if sequence.shape[1] != self.context_length:
            raise ValueError(f"Expected {self.context_length} historical days")
        hidden = self.encoder(sequence)[1][0][-1]
        history = torch.cat((hidden, state), dim=1)
        outputs, representations = [], []
        for j, weather in enumerate((path1, path7)):
            x = torch.cat((history, season[:, j], base_state[:, j], weather), dim=1)
            center, tail = x, x
            for layer in list(self.center_heads[j].children())[:-1]:
                center = layer(center)
            for layer in list(self.tail_heads[j].children())[:-1]:
                tail = layer(tail)
            outputs.append(torch.cat((self.center_heads[j][-1](center),
                                      self.tail_heads[j][-1](tail)), dim=-1))
            representations.append(torch.cat((center, tail), dim=-1))
        return torch.stack(outputs, dim=1), torch.stack(representations, dim=1)

    def specification(self):
        return {**super().specification(), "family": "residual_rank_dense",
                "information": "forecast", "coefficient": self.coefficient,
                "temperature": self.temperature}


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != "residual_rank_dense":
        return dense.build_model(spec)
    spec.pop("family")
    if spec.pop("backbone", "dense_history") != "dense_history":
        raise ValueError("Expected dense history backbone")
    if spec.pop("information", "forecast") != "forecast":
        raise ValueError("This implementation declares forecast inputs")
    if "initial_forget_bias" in spec:
        raise ValueError("Dense encoders have no forget gate")
    return ResidualRankDense(**spec)


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    # Preserve old operation order, RNG, and optimizer trajectory at zero.
    if not isinstance(model, ResidualRankDense) or model.coefficient == 0.:
        return dense.train_epoch(model, optimizer, inputs, target, weight, rng, guard)
    model.train()
    order = rng.permutation(len(target))
    total, task_total, rank_total = 0., 0., 0.
    clipped, batches, maximum_norm = 0, 0, 0.
    for start in range(0, len(target), 128):
        take = torch.as_tensor(order[start:start+128])
        optimizer.zero_grad(set_to_none=True)
        output, representation = model.forward_with_representation(*[x[take] for x in inputs])
        task = (conditional.loss_elements(output, target[take], model.kind)*weight[take, None]).mean()
        anchors = torch.stack([rank_anchor_losses(representation[:, j], target[take, j],
                              model.temperature) for j in (0, 1)], dim=1)
        rank = (anchors*weight[take, None]).mean()
        loss = task + model.coefficient*rank
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite residual-rank loss")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite residual-rank gradient")
        clipped += int(norm > 1.)
        maximum_norm = max(maximum_norm, norm)
        optimizer.step()
        total += float(loss.detach())*len(take)
        task_total += float(task.detach())*len(take)
        rank_total += float(rank.detach())*len(take)
        batches += 1
        if start % 1024 == 0:
            guard.check()
    return dict(loss=total/len(target), task_loss=task_total/len(target),
                rank_loss=rank_total/len(target), clipped_batches=clipped,
                batches=batches, maximum_gradient_norm=maximum_norm)


def verify_inference_contract(model, inputs, ds):
    checks = dense.verify_inference_contract(model, inputs, ds)
    if isinstance(model, ResidualRankDense):
        sample = [x[:128].clone() for x in inputs]
        model.eval()
        with torch.inference_mode():
            output, representation = model.forward_with_representation(*sample)
            assert torch.equal(output, model(*sample))
            changed = [x.clone() for x in sample]
            changed[2][:, 1] += 19.
            changed[4] *= -9.
            changed[5][:, 1] += 13.
            other_output, other_representation = model.forward_with_representation(*changed)
            assert torch.equal(output[:, 0], other_output[:, 0])
            assert torch.equal(representation[:, 0], other_representation[:, 0])
        checks.update(coefficient=model.coefficient, temperature=model.temperature,
                      representation_d1_prefix_isolated=True, representation_has_no_new_parameters=True,
                      label_distances_used_only_during_training=True)
    return checks
