"""Unadopted response-basis controls for the existing case-value prototype.

Keys, legal cases and query-dependent differences are inherited unchanged.
Components describe decoded stored residuals, not new observations or a
guarantee of better conditional-mean estimation.
"""
import torch
from torch import nn

from . import case_value_context, mature_context
from .case_value_context import CaseValueInputs


RESPONSE_BASES = {"asinh_scalar": 1, "raw_scalar": 1, "signed_components": 5}


def response_features(encoded_response, basis):
    if basis not in RESPONSE_BASES:
        raise ValueError("Undeclared response basis")
    if encoded_response.shape[-1] != 1:
        raise ValueError("Expect one stored asinh residual per legal case")
    if basis == "asinh_scalar":
        return encoded_response
    residual = torch.sinh(encoded_response)
    if not torch.isfinite(residual).all():
        raise FloatingPointError("Decoded support residual overflowed; do not silently clip it")
    if basis == "raw_scalar":
        return residual
    return torch.cat((
        residual.clamp(-1, 1),
        (residual > 1).to(residual.dtype),
        (residual < -1).to(residual.dtype),
        (residual - 1).clamp_min(0),
        (-residual - 1).clamp_min(0),
    ), dim=-1)


class ResponseBasisProjection(nn.Linear):
    def __init__(self, basis, output_width):
        if basis not in RESPONSE_BASES:
            raise ValueError("Undeclared response basis")
        super().__init__(RESPONSE_BASES[basis], output_width, bias=False)
        self.basis = basis

    def forward(self, encoded_response):
        return super().forward(response_features(encoded_response, self.basis))


class BasisCaseInputs(CaseValueInputs):
    def __init__(self, *args, response_basis, **kwargs):
        if response_basis not in RESPONSE_BASES:
            raise ValueError("Explicitly choose an available response basis")
        if kwargs.get("case_value", "label_difference") != "label_difference":
            raise ValueError("Response-basis controls require the explicit value map")
        super().__init__(*args, **kwargs)
        self.response_basis = response_basis
        # Preserve the regional path, matching and difference initialization.
        # The two scalar controls also preserve the original projection weights.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed() + 40703)
            projected = nn.ModuleList([
                ResponseBasisProjection(response_basis, self.support_width) for _ in range(2)])
        if RESPONSE_BASES[response_basis] == 1:
            for source, target in zip(self.support_responses, projected, strict=True):
                target.load_state_dict(source.state_dict())
        self.support_responses = projected

    def specification(self):
        spec = super().specification()
        return {**spec, "family": spec["family"].replace("case_value_", "basis_case_", 1),
                "response_basis": self.response_basis}


class BasisCaseConditional(BasisCaseInputs, mature_context.MatureConditional):
    pass


class BasisCasePoint(BasisCaseInputs, mature_context.MaturePoint):
    pass


def build_model(specification):
    spec = dict(specification)
    cls = {"basis_case_conditional": BasisCaseConditional,
           "basis_case_response": BasisCasePoint}.get(spec.get("family"))
    if cls is None:
        return case_value_context.build_model(spec)
    spec.pop("family")
    if spec.pop("backbone", "dense_history") != "dense_history":
        raise ValueError("Retain the existing dense history backbone")
    if spec.pop("information", "forecast_and_within_phase_mature_B_residual_context") != "forecast_and_within_phase_mature_B_residual_context":
        raise ValueError("Retain the existing mature-support information condition")
    return cls(**spec)


predict = mature_context.predict
training_targets = mature_context.training_targets
train_epoch = mature_context.train_epoch
verify_inference_contract = mature_context.verify_inference_contract
