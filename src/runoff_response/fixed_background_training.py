"""Finite three-member regional continuation against a fixed background.

The caller binds legal early data, selected source models, and run resources.
This kernel uses fresh same-batch frozen initial predictions, preserving a
zero function-change penalty independently of cached inference batch sizes.
"""
from copy import deepcopy
import math
import re

import numpy as np
import torch

from .fixed_background_continuation import configure_trainable, decoded_members, risk_terms
from .reproduction_comparison import exact_tree


class FixedBackgroundTrainer:
    """Train three existing members jointly; no background model is optimized."""

    def __init__(self, models, *, family, data_fingerprint, objective, scope,
                 learning_rate, weight_decay=0.0001, rho=1., seed=20261028):
        if (len(models) != 3 or len({id(m) for m in models}) != 3
                or family not in {"conditional_C", "projected_point_R", "projected_point_Z"}
                or objective not in {"full", "isolated"} or scope not in {"all", "readout"}
                or not isinstance(data_fingerprint, str) or re.fullmatch(r"[0-9a-f]{64}", data_fingerprint) is None
                or type(seed) is not int):
            raise ValueError("Declare three distinct members, legal family, objective, scope, fingerprint and seed")
        for name, value, positive in (("learning_rate", learning_rate, True),
                                      ("weight_decay", weight_decay, False), ("rho", rho, False)):
            if isinstance(value, bool) or not math.isfinite(value) or (value <= 0 if positive else value < 0):
                raise ValueError(f"Invalid {name}")
        ids = [id(p) for m in models for p in m.parameters()]
        if len(ids) != len(set(ids)) or any(p.device.type != "cpu" for m in models for p in m.parameters()):
            raise ValueError("The three CPU member models must not share parameters")
        self.models = list(models)
        self.initial_models = [deepcopy(m).eval().requires_grad_(False) for m in models]
        self.trainable_names = [configure_trainable(m, scope) for m in self.models]
        self.trainable = [[p for p in m.parameters() if p.requires_grad] for m in self.models]
        self.optimizers = [torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
                           for parameters in self.trainable]
        self.contract = dict(format="fixed_background_continuation_state_v1", family=family,
            data_fingerprint=data_fingerprint, objective=objective, scope=scope,
            learning_rate=learning_rate, weight_decay=weight_decay, rho=rho, seed=seed,
            batch_size=128, member_clip_norm=1., training_dropout=False,
            initial_reference="same_batch_frozen_models", trainable_names=self.trainable_names,
            specifications=[m.specification() for m in self.models])
        self.rng = np.random.default_rng(seed)
        self.completed_epochs = 0
        self.optimizer_steps_per_member = 0

    def step_batch(self, inputs, base, scale, target, background, weights):
        """Take one matched update of the three members, with separate clipping."""
        if (any(m.training for m in (*self.models, *self.initial_models))
                or weights.shape != target.shape or weights.dtype != torch.float64
                or weights.device.type != "cpu" or not bool(torch.isfinite(weights).all())
                or bool((weights < 0).any()) or not bool(weights.any())):
            raise ValueError("Use deterministic eval-mode models and finite nonnegative loss weights")
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            initial_points = decoded_members(self.initial_models, inputs, base, scale)
        points = decoded_members(self.models, inputs, base, scale)
        terms = risk_terms(points, initial_points, background, target, scale,
                           objective=self.contract["objective"], rho=self.contract["rho"])
        weights = weights.detach()
        loss = (terms["loss_elements"] * weights).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Continuation loss is nonfinite")
        loss.backward()
        norms = [float(torch.nn.utils.clip_grad_norm_(parameters, 1.)) for parameters in self.trainable]
        if not all(math.isfinite(value) for value in norms):
            raise FloatingPointError("A continuation member gradient is nonfinite")
        for optimizer in self.optimizers:
            optimizer.step()
        self.optimizer_steps_per_member += 1
        result = {name: float((terms[name].detach() * weights).mean()) for name in
                  ("loss_elements", "point_risk", "full_risk", "anchor_penalty",
                   "cross_term", "output_change_square", "member_change_disagreement")}
        result.update(rows=len(target), member_gradient_norms=norms,
                      member_clipped=[value > 1. for value in norms])
        return result

    def train_epoch(self, prepared, background, weights, guard):
        if prepared.phase != "train" or prepared.family != self.contract["family"]:
            raise ValueError("This finite kernel fits only its declared early training family")
        ds = prepared.dataset
        n = len(ds["y"])
        if (not n or background.shape != (2, n, 2) or weights.shape != (n, 2)
                or not np.isfinite(ds["y"]).all() or (ds["y"] < 0).any()):
            raise ValueError("Use aligned, complete, nonnegative early training targets")
        order = self.rng.permutation(n)
        sums, clipped, maximum_norm = {}, np.zeros(3, dtype=np.int64), np.zeros(3)
        batch_count = 0
        for start in range(0, n, 128):
            take = order[start:start + 128]
            result = self.step_batch([x[take] for x in prepared.inputs],
                torch.from_numpy(ds["base"][take]), torch.from_numpy(ds["scale"][take]),
                torch.from_numpy(ds["y"][take]), torch.from_numpy(background[:, take]),
                torch.from_numpy(weights[take]))
            for key in ("loss_elements", "point_risk", "full_risk", "anchor_penalty",
                        "cross_term", "output_change_square", "member_change_disagreement"):
                sums[key] = sums.get(key, 0.) + result[key] * len(take)
            clipped += result["member_clipped"]
            maximum_norm = np.maximum(maximum_norm, result["member_gradient_norms"])
            batch_count += 1
            if start % 1024 == 0:
                guard.check()
        self.completed_epochs += 1
        if any(p.grad is not None for m in self.initial_models for p in m.parameters()):
            raise AssertionError("Frozen initial member parameters received gradients")
        guard.check()
        return dict(completed_epoch=self.completed_epochs, rows=n, batches=batch_count,
            optimizer_steps_per_member=self.optimizer_steps_per_member,
            trajectory_average={k: v / n for k, v in sums.items()},
            member_clipped_batches=clipped.tolist(), member_maximum_gradient_norm=maximum_norm.tolist(),
            scope="Batch-trajectory averages during updates, not the final epoch model's full-training risk")

    def state(self):
        """Return an independent complete state for an epoch-boundary checkpoint."""
        return deepcopy(dict(contract=self.contract, completed_epochs=self.completed_epochs,
            optimizer_steps_per_member=self.optimizer_steps_per_member,
            model_states=[m.state_dict() for m in self.models],
            initial_states=[m.state_dict() for m in self.initial_models],
            optimizer_states=[o.state_dict() for o in self.optimizers],
            numpy_rng=self.rng.bit_generator.state, torch_rng=torch.get_rng_state()))

    def restore(self, state):
        """Restore only the same initial functions, data, scope and optimizer rule."""
        exact_tree(self.contract, state["contract"], location="continuation_contract")
        if (type(state["completed_epochs"]) is not int or state["completed_epochs"] < 0
                or type(state["optimizer_steps_per_member"]) is not int or state["optimizer_steps_per_member"] < 0):
            raise ValueError("Only completed epoch-boundary state is restorable")
        exact_tree([m.state_dict() for m in self.initial_models], state["initial_states"], location="frozen_initial_models")
        if len(state["model_states"]) != 3 or len(state["optimizer_states"]) != 3:
            raise ValueError("All three learned member states are required")
        for model, values in zip(self.models, state["model_states"], strict=True):
            model.load_state_dict(values, strict=True)
        for optimizer, values in zip(self.optimizers, state["optimizer_states"], strict=True):
            optimizer.load_state_dict(values)
            optimizer.zero_grad(set_to_none=True)
        self.rng.bit_generator.state = deepcopy(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        self.completed_epochs = state["completed_epochs"]
        self.optimizer_steps_per_member = state["optimizer_steps_per_member"]
