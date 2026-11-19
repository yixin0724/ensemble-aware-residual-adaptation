"""Per-lead frozen component coordinates; the original scale API is unchanged.

Both heads retain the same auxiliary scale features. Only the coordinate used
by the component labels and decoder can differ between the two forecast leads.
No scale estimator is fitted here, and no auxiliary scale receives a gradient.
"""
import torch

from . import scaled_components as original
from .scaled_components import (
    loss_elements,
    normalized_prediction,
    predict,
    train_epoch,
    training_targets,
    verify_inference_contract,
)


FAMILY = "lead_scale_conditional"


class LeadScaledConditional(original.ScaledConditional):
    def __init__(self, *args, lead_normalizers, **kwargs):
        values = tuple(lead_normalizers)
        if len(values) != 2 or any(v not in original.NORMALIZERS for v in values):
            raise ValueError("Declare one supported normalizer for each of D+1 and D+7")
        if "normalizer" in kwargs:
            raise ValueError("Use lead_normalizers, not a second common normalizer")
        super().__init__(*args, normalizer="conditional", **kwargs)
        self.lead_normalizers = values
        # This label is recorded by the existing readout-cache interface.
        self.normalizer = "lead_specific:" + ",".join(values)

    def threshold(self, scales):
        scales = scales.detach()
        if scales.ndim != 3 or tuple(scales.shape[1:]) != (2, 2):
            raise ValueError("Expected two positive auxiliary scales per lead")
        if not bool(torch.isfinite(scales).all()) or not bool((scales > 0).all()):
            raise ValueError("Frozen scales must be finite and positive")
        columns = []
        for lead, mode in enumerate(self.lead_normalizers):
            if mode == "unit":
                columns.append(torch.ones_like(scales[:, lead, 0]))
            else:
                columns.append(scales[:, lead, 1 if mode == "station" else 0])
        return torch.stack(columns, dim=1)

    def specification(self):
        spec = super().specification()
        spec.pop("normalizer")
        spec.update(family=FAMILY, lead_normalizers=list(self.lead_normalizers))
        return spec


def build_model(specification):
    spec = dict(specification)
    if spec.get("family") != FAMILY:
        return original.build_model(spec)
    spec.pop("family")
    if (spec.pop("backbone", "dense_history") != "dense_history"
            or spec.pop("information", "forecast") != "forecast"):
        raise ValueError("Retain the original dense history and issued-weather inputs")
    return LeadScaledConditional(**spec)
