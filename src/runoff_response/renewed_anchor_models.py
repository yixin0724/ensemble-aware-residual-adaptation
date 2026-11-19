"""Dispatch unchanged dense, scaled, and entity models on one versioned dataset.

The extra input slots contain frozen residual scales and known basin indices.
Each original model receives exactly its established six- or seven-input API.
No architecture, objective, optimizer, or decoding arithmetic is changed here.
"""
from . import dense, entity_sharing, scaled_components


def build_model(specification):
    family = specification.get("family", "response")
    if family.startswith("scale_"):
        return scaled_components.build_model(specification)
    if family.startswith("entity_"):
        return entity_sharing.build_model(specification)
    return dense.build_model(specification)


def model_inputs(model, inputs):
    if len(inputs) != 8 or any(len(value) != len(inputs[0]) for value in inputs):
        raise ValueError("Expected six common inputs, frozen scales, and basin indices")
    if isinstance(model, scaled_components.ScaleInputs):
        return inputs[:7]
    if isinstance(model, entity_sharing.EntityInputs):
        return [*inputs[:6], inputs[7]]
    return inputs[:6]


def numerical_api(model):
    return scaled_components if isinstance(model, scaled_components.ScaleInputs) else dense


def predict(model, inputs, ds, batch=256):
    return numerical_api(model).predict(model, model_inputs(model, inputs), ds, batch)


def training_targets(ds, model):
    return numerical_api(model).training_targets(ds, model)


def train_epoch(model, optimizer, inputs, target, weight, rng, guard):
    return numerical_api(model).train_epoch(model, optimizer, model_inputs(model, inputs), target, weight, rng, guard)


def verify_inference_contract(model, inputs, ds):
    return numerical_api(model).verify_inference_contract(model, model_inputs(model, inputs), ds)
