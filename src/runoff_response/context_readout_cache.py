"""Capture issued mature-context features for ordinary local head updates.

The support encoder, matching and first response layer stay fixed. Historical
replay uses the context that was legal at that row's original issue, not a
context rebuilt at the later update date. This module does not fit or select.
"""
import numpy as np
import torch
from torch import nn

from .mature_context import MatureContextInputs
from .mature_context_data import SparseMatureContext
from .online_readout import channel_layout, point
from .scaled_nonlinear_readout import decode_Q, validate


def extract(model, inputs, ds, family, reference_prediction, *, latest_fit_maturity, guard=None):
    """Capture the actual support-conditioned path and replay the complete Q.

    The caller must check the model, phase and support-array source records.
    The declared fitting cutoff covers every fitted part of the region model.
    It does not certify historical delivery of the external weather product.
    """
    if not isinstance(model, MatureContextInputs):
        raise TypeError("Use this interface only for a mature-context model")
    expected_kind = {"C": "conditional", "product": "product_mse", "huber": "plain_huber"}
    if family not in expected_kind or model.kind != expected_kind[family]:
        raise ValueError("Preserve the actual context model's response family")
    if len(inputs) != 7 or not isinstance(inputs[-1], SparseMatureContext):
        raise ValueError("Six original inputs and the original sparse mature archive are required")
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    cutoff = np.datetime64(latest_fit_maturity, "D")
    if not len(issue) or np.isnat(cutoff) or cutoff > issue.min():
        raise ValueError("All fitting targets must be mature before the first supplied issue")
    bank = inputs[-1]
    if (any(len(value) != len(issue) for value in inputs)
            or bank.max_points != model.support_points
            or bank.window_days != model.support_window_days
            or not np.array_equal(bank.issue.numpy(), issue.astype(np.int64))):
        raise ValueError("The issued support archive and frozen model do not align")
    layout = channel_layout(family)
    captured, output_weights, handles = {}, {}, []
    widths = None
    was_training = model.training

    def hook(key):
        def receive(module, args):
            if key in captured:
                raise ValueError("A response layer was invoked twice in a forward pass")
            captured[key] = args[0]
        return receive

    try:
        for lead in (0, 1):
            heads = ([model.center_heads[lead], model.tail_heads[lead]]
                     if len(layout) == 2 else [model.heads[lead]])
            for branch, (head, channels) in enumerate(zip(heads, layout, strict=True)):
                if not (len(head) == 5 and isinstance(head[-3], nn.Linear)
                        and isinstance(head[-2], nn.SiLU) and isinstance(head[-1], nn.Linear)
                        and head[-1].out_features == channels
                        and head[-1].in_features == head[-3].out_features):
                    raise ValueError("Expected the original two-hidden-layer SiLU response head")
                current = (head[-3].in_features, head[-3].out_features)
                if widths is None:
                    widths = current
                elif widths != current:
                    raise ValueError("The shared cache needs common response-layer widths")
                # head[-3] receives SiLU(W1*x + support_readout(context)).
                # Calling head[:2](features) would silently omit the support.
                for offset, name in ((-3, "earlier"), (-2, "preactivation"), (-1, "features")):
                    handles.append(head[offset].register_forward_pre_hook(hook((lead, branch, name))))
                output_weights[f"{lead}_{branch}"] = head[-1].weight.detach().cpu().numpy().copy()
        n, branches = len(issue), len(layout)
        result = dict(
            earlier=np.empty((n, 2, branches, widths[0]), dtype=np.float32),
            preactivation=np.empty((n, 2, branches, widths[1]), dtype=np.float32),
            features=np.empty((n, 2, branches, widths[1]), dtype=np.float32),
            logits=np.empty((n, 2, sum(layout)), dtype=np.float32),
            raw=np.empty((n, 2), dtype=np.float64),
            threshold=np.ones((n, 2), dtype=np.float32),
            output_weights=output_weights, raw_units="Z", threshold_frozen=True,
            threshold_mode="unit", family=family, mature_context_conditioned=True,
            support_at="original_issue", support_points=bank.max_points,
            support_window_days=bank.window_days, latest_fit_maturity=str(cutoff),
            first_issue=str(issue.min()), last_issue=str(issue.max()),
        )
        model.eval()
        with torch.inference_mode():
            for start in range(0, n, 256):
                stop = min(start + 256, n)
                captured.clear()
                output = model(*[value[start:stop] for value in inputs])
                result["logits"][start:stop] = output.cpu().numpy()
                result["raw"][start:stop] = point(output, family).cpu().numpy().astype(np.float64)
                for lead in (0, 1):
                    for branch in range(branches):
                        for name in ("earlier", "preactivation", "features"):
                            value = captured[lead, branch, name]
                            if value.dtype != torch.float32:
                                raise ValueError("Keep the original float32 issued representations")
                            result[name][start:stop, lead, branch] = value.cpu().numpy()
                if guard is not None:
                    guard.check()
        validate(ds, result, family)
        np.testing.assert_array_equal(decode_Q(ds, result["raw"], result["threshold"]),
                                      np.asarray(reference_prediction))
        result["original_prediction_bitwise_replayed"] = True
        result["array_bytes"] = sum(value.nbytes for value in result.values() if isinstance(value, np.ndarray))
        return result
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
