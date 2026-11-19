"""Unadopted TabR-inspired matching and value maps for mature runoff cases.

This changes only how the existing legal support is represented and pooled.
It does not reproduce TabR's candidate retrieval, backbone, or full training.
See the dated prototype note for attribution and the required comparisons.
"""
import math

import torch
from torch import nn

from . import mature_context
from .mature_context import MatureContextInputs
from .mature_context_data import FEATURE_WIDTH


MATCHING = ("separate_dot", "shared_dot", "shared_l2", "shared_l2_unscaled")
VALUES = ("pair_mlp", "label_difference")


class CaseValueInputs(MatureContextInputs):
    def __init__(self, *args, case_matching="shared_l2", case_value="label_difference", **kwargs):
        if case_matching not in MATCHING or case_value not in VALUES:
            raise ValueError("Undeclared case matching or value representation")
        if kwargs.pop("support_mode", "attention") != "attention":
            raise ValueError("Case-value prototypes require declared attention matching")
        super().__init__(*args, support_mode="attention", **kwargs)
        self.case_matching, self.case_value = case_matching, case_value
        # Removing the unused modules matters for parameter/capacity accounting.
        # The retained key map has identical initialization across matching rules.
        if case_matching != "separate_dot":
            del self.support_queries
        if case_value == "label_difference":
            del self.support_values
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(torch.initial_seed()+40702)
                self.support_responses = nn.ModuleList([
                    nn.Linear(1, self.support_width, bias=False) for _ in range(2)])
                self.support_differences = nn.ModuleList([nn.Sequential(
                    nn.Linear(self.support_key_width, self.support_width), nn.SiLU(),
                    nn.Linear(self.support_width, self.support_width), nn.SiLU())
                    for _ in range(2)])

    def matching(self, query, support, lead):
        valid = support[..., -1] > .5
        keys = torch.cat((support[..., :FEATURE_WIDTH],
                          support[..., FEATURE_WIDTH+1:FEATURE_WIDTH+2]), dim=-1)
        current = torch.cat((query, torch.zeros_like(query[..., :1])), dim=-1)
        key = self.support_keys[lead](keys)
        mapper = self.support_queries if self.case_matching == "separate_dot" else self.support_keys
        q = mapper[lead](current)
        difference = q[:, None]-key
        if self.case_matching in ("separate_dot", "shared_dot"):
            logits = (key*q[:, None]).sum(dim=-1)
        else:
            logits = -difference.square().sum(dim=-1)
        if self.case_matching != "shared_l2_unscaled":
            logits = logits/math.sqrt(self.support_key_width)
        masked = logits.masked_fill(~valid, -torch.inf)
        masked = torch.where(valid.any(dim=-1, keepdim=True), masked, torch.zeros_like(masked))
        weights = torch.where(valid, torch.softmax(masked, dim=-1), torch.zeros_like(masked))
        return weights, difference

    def context(self, query, support, lead):
        weights, difference = self.matching(query, support, lead)
        if self.case_value == "pair_mlp":
            value = self.support_values[lead](support[..., :FEATURE_WIDTH+2])
        else:
            response = support[..., FEATURE_WIDTH:FEATURE_WIDTH+1]
            value = self.support_responses[lead](response)+self.support_differences[lead](difference)
        return (weights[..., None]*value).sum(dim=-2)

    def specification(self):
        spec = super().specification()
        if not spec["family"].startswith("mature_"):
            raise ValueError("Expected a mature-context parent")
        return {**spec, "family":"case_value_"+spec["family"].removeprefix("mature_"),
                "case_matching":self.case_matching, "case_value":self.case_value}


class CaseValueConditional(CaseValueInputs, mature_context.MatureConditional):
    pass


class CaseValuePoint(CaseValueInputs, mature_context.MaturePoint):
    pass


def build_model(specification):
    spec = dict(specification)
    cls = {"case_value_conditional":CaseValueConditional,
           "case_value_response":CaseValuePoint}.get(spec.get("family"))
    if cls is None:
        return mature_context.build_model(spec)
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
