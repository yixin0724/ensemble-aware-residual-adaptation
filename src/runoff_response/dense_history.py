"""Matched historical-information controls for the existing dense backbone."""
import torch

from . import dense
from .dense import predict, train_epoch, training_targets
from .history import HistoricalInputs


class HistoricalDenseConditional(HistoricalInputs, dense.DenseConditional):
    pass


class HistoricalDenseResponse(HistoricalInputs, dense.DenseResponse):
    pass


class HistoricalDenseMeanDistribution(HistoricalInputs, dense.DenseMeanDistribution):
    pass


def build_model(specification):
    spec = dict(specification)
    information = spec.pop("information", "forecast")
    if information == "forecast":
        return dense.build_model(spec)
    if information != "history":
        raise ValueError("Unknown dense information condition")
    if spec.pop("backbone", "dense_history") != "dense_history":
        raise ValueError("Expected the dense history backbone")
    if "initial_forget_bias" in spec:
        raise ValueError("Forget gates do not exist in the dense backbone")
    family = spec.pop("family", "response")
    classes = dict(conditional=HistoricalDenseConditional, response=HistoricalDenseResponse,
                   mean_distribution=HistoricalDenseMeanDistribution)
    if family not in classes:
        raise ValueError(family)
    if family == "response" and spec.get("architecture", "shared") != "shared":
        raise ValueError("This information control requires the shared dense encoder")
    return classes[family](**spec)


def verify_inference_contract(model, inputs, ds):
    checks = dense.verify_inference_contract(model, inputs, ds)
    if isinstance(model, HistoricalInputs):
        sample = [x[:128].clone() for x in inputs]
        model.eval()
        with torch.inference_mode():
            before = model(*sample)
            sample[3].fill_(float("nan"))
            sample[4].fill_(float("inf"))
            after = model(*sample)
            if not torch.equal(before, after):
                raise AssertionError("Historical dense model reads a forecast path")
        checks.update(information="history", forecast_paths_excluded=True)
    else:
        checks.update(information="forecast")
    return checks
