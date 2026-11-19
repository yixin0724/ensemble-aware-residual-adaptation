"""Refitted historical-information controls with an explicit, serializable mask."""
import torch

from . import conditional
from .conditional import ConditionalResponseModel
from .conditional import predict, train_epoch, training_targets
from .models import ResponseModel


class HistoricalInputs:
    """Exclude forecast paths at both fitting and prediction; retain known season.

    Matrix shapes, parameter registration, and initialization match the weather
    model. Columns multiplying the constant zero paths have no predictive role.
    They are retained for a controlled information comparison, not counted as
    independently active history features.
    """

    def forward(self, sequence, state, season, path1, path7, base_state):
        return super().forward(sequence, state, season, torch.zeros_like(path1),
                               torch.zeros_like(path7), base_state)

    def specification(self):
        return {**super().specification(), 'information': 'history'}


class HistoricalConditional(HistoricalInputs, ConditionalResponseModel):
    pass


class HistoricalResponse(HistoricalInputs, ResponseModel):
    pass


def build_model(specification):
    spec = dict(specification)
    information = spec.pop('information', 'forecast')
    if information == 'forecast':
        return conditional.build_model(spec)
    if information != 'history':
        raise ValueError(information)
    family = spec.pop('family', 'response')
    if family == 'conditional':
        return HistoricalConditional(**spec)
    if family == 'response':
        return HistoricalResponse(**spec)
    raise ValueError(family)


def verify_inference_contract(model, inputs, ds):
    result = conditional.verify_inference_contract(model, inputs, ds)
    if isinstance(model, HistoricalInputs):
        sample = [x[:128].clone() for x in inputs]
        model.eval()
        with torch.inference_mode():
            before = model(*sample)
            sample[3].fill_(float('nan'))
            sample[4].fill_(float('inf'))
            after = model(*sample)
            if not torch.equal(before, after):
                raise AssertionError('History model depends on forecast paths')
        result.update(forecast_paths_excluded=True, information='history')
    else:
        result.update(information='forecast')
    return result
