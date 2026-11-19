"""Capture the actual region model path for frozen-threshold adaptation.

This utility does not fit a model, choose a checkpoint, or write a cache. The
study caller must retain the checkpoint and dataset provenance alongside the
returned arrays and declare the latest maturity of all fitting targets.
"""
import numpy as np
import torch
from torch import nn

from .online_readout import channel_layout, point
from .scaled_components import ScaleInputs
from .entity_sharing import EntityInputs
from .scaled_nonlinear_readout import decode_Q, validate


def extract(model, inputs, ds, family, reference_prediction, *, latest_fit_maturity, guard=None):
    """Extract at the original 256-row batch size and replay the saved Q output.

    ``latest_fit_maturity`` must cover both region and auxiliary fitting data.
    It is a caller-verified provenance fact, not inferred from a filename.
    """
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    cutoff = np.datetime64(latest_fit_maturity, "D")
    if not len(issue) or np.isnat(cutoff) or cutoff > issue.min():
        raise ValueError("Fitting targets must be available by the first supplied issue")
    if any(len(x) != len(issue) for x in inputs):
        raise ValueError("All model inputs must align with the supplied issue rows")
    layout = channel_layout(family)
    if family == "cmal" and (getattr(model, "density", None) != "cmal"
        or model.components != 3 or model.epsilon != 1e-5):
        raise ValueError("Preserve the ordinary three-component CMAL mean definition")
    scaled = isinstance(model, ScaleInputs)
    entity = isinstance(model, EntityInputs)
    if scaled and entity:
        raise ValueError("A combined scale/entity model needs an explicit separate input contract")
    if len(inputs) != (7 if scaled or entity else 6):
        raise ValueError("Require exactly the original model's explicit scale or basin input")
    captured, weights, handles = {}, {}, []
    widths = None

    def hook(key):
        def receive(module, args):
            if key in captured:
                raise ValueError("A response layer was invoked more than once in one forward pass")
            captured[key] = args[0]
        return receive

    try:
        for j in (0, 1):
            heads = [model.center_heads[j], model.tail_heads[j]] if len(layout) == 2 else [model.heads[j]]
            for b, (head, channels) in enumerate(zip(heads, layout)):
                if not (len(head) == 5 and isinstance(head[-3], nn.Linear)
                    and isinstance(head[-2], nn.SiLU) and isinstance(head[-1], nn.Linear)
                    and head[-1].out_features == channels
                    and head[-1].in_features == head[-3].out_features):
                    raise ValueError("Expected the original two-hidden-layer SiLU response head")
                current = (head[-3].in_features, head[-3].out_features)
                if widths is None:
                    widths = current
                elif current != widths:
                    raise ValueError("A single cache requires common response-layer widths")
                handles.append(head[-3].register_forward_pre_hook(hook((j, b, "earlier"))))
                handles.append(head[-2].register_forward_pre_hook(hook((j, b, "preactivation"))))
                handles.append(head[-1].register_forward_pre_hook(hook((j, b, "features"))))
                weights[f"{j}_{b}"] = head[-1].weight.detach().cpu().numpy().copy()
        n, branches = len(issue), len(layout)
        result = dict(
            earlier=np.empty((n, 2, branches, widths[0]), dtype=np.float32),
            preactivation=np.empty((n, 2, branches, widths[1]), dtype=np.float32),
            features=np.empty((n, 2, branches, widths[1]), dtype=np.float32),
            logits=np.empty((n, 2, sum(layout)), dtype=np.float32),
            raw=np.empty((n, 2), dtype=np.float64),
            threshold=np.empty((n, 2), dtype=np.float32),
            output_weights=weights, raw_units="Z", threshold_frozen=True,
            family=family, latest_fit_maturity=str(cutoff),
            first_issue=str(issue.min()), last_issue=str(issue.max()),
            threshold_mode=model.normalizer if scaled else "unit",
            entity_conditioned=entity,
        )
        model.eval()
        with torch.inference_mode():
            for start in range(0, n, 256):
                stop = min(start+256, n)
                batch = [x[start:stop] for x in inputs]
                captured.clear()
                output = model(*batch)
                result["logits"][start:stop] = output.cpu().numpy()
                result["raw"][start:stop] = point(output, family).cpu().numpy().astype(np.float64)
                if scaled:
                    result["threshold"][start:stop] = model.threshold(batch[-1]).cpu().numpy()
                else:
                    result["threshold"][start:stop] = 1.
                for j in (0, 1):
                    for b in range(branches):
                        for name in ("earlier", "preactivation", "features"):
                            value = captured[j, b, name]
                            if value.dtype != torch.float32:
                                raise ValueError("Keep the original float32 response representations")
                            result[name][start:stop, j, b] = value.cpu().numpy()
                if guard is not None:
                    guard.check()
        validate(ds, result, family)
        prediction = decode_Q(ds, result["raw"], result["threshold"])
        np.testing.assert_array_equal(prediction, np.asarray(reference_prediction))
        result["original_prediction_bitwise_replayed"] = True
        result["array_bytes"] = sum(v.nbytes for v in result.values() if isinstance(v, np.ndarray))
        return result
    finally:
        for handle in handles:
            handle.remove()
