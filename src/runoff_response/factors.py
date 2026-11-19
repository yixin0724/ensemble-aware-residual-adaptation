"""Separate occurrence/magnitude heads and an unrestricted shared-tail control."""
import math

import torch
from torch import nn

from .conditional import ConditionalResponseModel, KINDS
from .feedback import build_model as previous_build_model
from .feedback import predict, train_epoch, training_targets, verify_inference_contract
from .models import make_head


class FactorResponseModel(ConditionalResponseModel):
    """Keep the conditional targets, while varying how their tail features are shared.

    The dense tail has twice both hidden widths. It can express separate heads
    through block-diagonal weights, with additional cross-factor connections.
    Neither layout makes the shared historical encoder factor independent.
    """

    def __init__(self, kind, layout='separate', widths=(96, 32)):
        nn.Module.__init__(self)
        if kind not in KINDS or layout not in ('separate', 'dense'):
            raise ValueError((kind, layout))
        self.kind, self.layout, self.widths = kind, layout, tuple(widths)
        self.encoder = nn.LSTM(6, 32, batch_first=True)
        self.center_heads = nn.ModuleList([make_head(w, 1, widths) for w in (14, 26)])
        if layout == 'separate':
            self.occurrence_heads = nn.ModuleList([make_head(w, 3, widths) for w in (14, 26)])
            self.amplitude_heads = nn.ModuleList([make_head(w, 2, widths) for w in (14, 26)])
            with torch.no_grad():
                for head in self.occurrence_heads:
                    head[-1].bias.copy_(torch.tensor([math.log(.95), math.log(.025), math.log(.025)]))
                for head in self.amplitude_heads:
                    head[-1].bias.fill_(math.log(math.expm1(1.)))
        else:
            dense_widths = tuple(2 * w for w in widths)
            self.tail_heads = nn.ModuleList([make_head(w, 5, dense_widths) for w in (14, 26)])
            with torch.no_grad():
                for head in self.tail_heads:
                    head[-1].bias[:3] = torch.tensor([math.log(.95), math.log(.025), math.log(.025)])
                    head[-1].bias[3:] = math.log(math.expm1(1.))

    def forward(self, sequence, state, season, path1, path7, base_state):
        hidden = self.encoder(sequence)[1][0][-1]
        history = torch.cat((hidden, state), dim=1)
        output = []
        for j, weather in enumerate((path1, path7)):
            x = torch.cat((history, season[:, j], base_state[:, j], weather), dim=1)
            if self.layout == 'separate':
                tail = torch.cat((self.occurrence_heads[j](x), self.amplitude_heads[j](x)), dim=-1)
            else:
                tail = self.tail_heads[j](x)
            output.append(torch.cat((self.center_heads[j](x), tail), dim=-1))
        return torch.stack(output, dim=1)

    def specification(self):
        return dict(family='factors', kind=self.kind, layout=self.layout, widths=list(self.widths))


def build_model(specification):
    spec = dict(specification)
    if spec.get('family') == 'factors':
        spec.pop('family')
        return FactorResponseModel(**spec)
    return previous_build_model(spec)
