"""Restore a model, then explicitly restart AdamW and the training RNGs.

This is ordinary continued training, not a new transfer-learning algorithm.
The caller supplies the authorized dataset and records the source checkpoint.
No architecture, parameter subset, loss or inference rule is changed here.
"""
from pathlib import Path
import math

import numpy as np
import torch


def restore_model(api, path):
    """Load a CPU checkpoint without advancing the caller's torch RNG."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if set(payload) != {"model", "state"}:
        raise ValueError("Expected the declared model/state checkpoint schema")
    with torch.random.fork_rng(devices=[]):
        model = api.build_model(payload["model"])
        model.load_state_dict(payload["state"], strict=True)
    if model.specification() != payload["model"]:
        raise ValueError("Restored model specification differs")
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Nonfinite checkpoint parameter")
    return model


def restart_training(model, *, learning_rate, seed, weight_decay=1e-4):
    """Use fresh optimizer moments and explicit, separate training RNGs.

    The torch RNG is intentionally set here, after model construction. NumPy
    sampling uses its returned generator. A caller needing the previous RNG
    must preserve it externally; this function starts a new training stage.
    """
    if (not math.isfinite(learning_rate) or learning_rate <= 0
            or not math.isfinite(weight_decay) or weight_decay < 0):
        raise ValueError("Declare finite positive learning rate and nonnegative decay")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Declare a nonnegative integer seed")
    if not all(p.device.type == "cpu" and p.requires_grad for p in model.parameters()):
        raise ValueError("This continuation updates all CPU model parameters")
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if optimizer.state:
        raise AssertionError("Restarted AdamW must have empty moment state")
    return optimizer, np.random.default_rng(seed)
