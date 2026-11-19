"""Capture independent-grid forecasts while preserving legacy batch boundaries.

The hook and decoding contract follows scaled_readout_cache. The old common
rows and the additional rows form separate contiguous batches; all validation
uses the real full station set, with no invented observations or dummy basins.
"""
import numpy as np
import torch
from torch import nn

from .entity_sharing import EntityInputs
from .online_readout import channel_layout, point
from .scaled_components import ScaleInputs
from .scaled_nonlinear_readout import decode_Q, validate


def extract(model, inputs, ds, family, expected, *, common_count, latest_fit_maturity, guard=None):
    issue = np.asarray(ds["issue"], dtype="datetime64[D]")
    cutoff = np.datetime64(latest_fit_maturity, "D")
    n = len(issue)
    if (not n or np.isnat(cutoff) or cutoff > issue.min()
            or not isinstance(common_count, int) or not 0 < common_count <= n):
        raise ValueError("A mature checkpoint and a nonempty common prefix are required")
    if any(len(x) != n for x in inputs):
        raise ValueError("Inputs and full grid must align")
    layout = channel_layout(family)
    scaled, entity = isinstance(model, ScaleInputs), isinstance(model, EntityInputs)
    if scaled and entity or len(inputs) != (7 if scaled or entity else 6):
        raise ValueError("Preserve the original explicit scale or basin input contract")
    if family == "cmal" and (getattr(model, "density", None) != "cmal" or model.components != 3 or model.epsilon != 1e-5):
        raise ValueError("Keep the original three-component CMAL mean")
    captured, weights, handles = {}, {}, []
    widths = None

    def hook(key):
        def receive(module, args):
            if key in captured:
                raise ValueError("A response layer was invoked twice in one pass")
            captured[key] = args[0]
        return receive

    try:
        for j in (0, 1):
            heads = [model.center_heads[j], model.tail_heads[j]] if len(layout) == 2 else [model.heads[j]]
            for b, (head, channels) in enumerate(zip(heads, layout)):
                if not (len(head) == 5 and isinstance(head[-3], nn.Linear)
                        and isinstance(head[-2], nn.SiLU) and isinstance(head[-1], nn.Linear)
                        and head[-1].out_features == channels and head[-1].in_features == head[-3].out_features):
                    raise ValueError("Expected the original response-layer architecture")
                current = (head[-3].in_features, head[-3].out_features)
                if widths is None:
                    widths = current
                elif widths != current:
                    raise ValueError("Common response widths required")
                for name, layer in (("earlier", head[-3]), ("preactivation", head[-2]), ("features", head[-1])):
                    handles.append(layer.register_forward_pre_hook(hook((j, b, name))))
                weights[f"{j}_{b}"] = head[-1].weight.detach().cpu().numpy().copy()
        branches = len(layout)
        result = dict(earlier=np.empty((n, 2, branches, widths[0]), np.float32),
            preactivation=np.empty((n, 2, branches, widths[1]), np.float32),
            features=np.empty((n, 2, branches, widths[1]), np.float32),
            logits=np.empty((n, 2, sum(layout)), np.float32), raw=np.empty((n, 2), np.float64),
            threshold=np.empty((n, 2), np.float32), output_weights=weights,
            raw_units="Z", threshold_frozen=True, family=family, latest_fit_maturity=str(cutoff),
            common_count=common_count, threshold_mode=model.normalizer if scaled else "unit",
            entity_conditioned=entity, batch_sections=[common_count, n-common_count])
        model.eval()
        with torch.inference_mode():
            for first, last in ((0, common_count), (common_count, n)):
                for start in range(first, last, 256):
                    stop = min(start + 256, last)
                    batch = [x[start:stop] for x in inputs]
                    captured.clear()
                    output = model(*batch)
                    result["logits"][start:stop] = output.cpu().numpy()
                    result["raw"][start:stop] = point(output, family).cpu().numpy().astype(np.float64)
                    result["threshold"][start:stop] = model.threshold(batch[-1]).cpu().numpy() if scaled else 1.
                    for j in (0, 1):
                        for b in range(branches):
                            for name in ("earlier", "preactivation", "features"):
                                value = captured[j, b, name]
                                if value.dtype != torch.float32:
                                    raise ValueError("Keep original float32 representations")
                                result[name][start:stop, j, b] = value.cpu().numpy()
                    if guard is not None:
                        guard.check()
        validate(ds, result, family)
        prediction = decode_Q(ds, result["raw"], result["threshold"])
        np.testing.assert_array_equal(prediction, expected)
        result["original_common_prediction_bitwise_replayed"] = True
        result["extra_forward_prediction_bitwise_replayed"] = True
        return result
    finally:
        for handle in handles:
            handle.remove()
