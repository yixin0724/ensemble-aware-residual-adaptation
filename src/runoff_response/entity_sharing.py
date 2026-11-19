"""Known-basin partial sharing with an ordinary identity-input control.

FiLM and entity-conditioned parameters are established architectural ideas.
This module tests a bounded, rank-limited adjustment of the existing historical
representation. It neither infers physical basin parameters nor predicts for
unseen basin identities without fitting their permitted historical data.
"""
import numpy as np
import torch
from torch import nn

from . import dense
from .dense import predict, train_epoch, training_targets


MODES = ("film", "concat", "none")


def validate_basin_ids(basin_ids):
    if not isinstance(basin_ids, (list, tuple)) or not basin_ids:
        raise ValueError("A nonempty ordered list of basin string identifiers is required")
    if any(not isinstance(value, str) or not value or value.strip() != value for value in basin_ids):
        raise ValueError("Basin identifiers must preserve their original nonempty strings")
    if len(set(basin_ids)) != len(basin_ids):
        raise ValueError("Duplicate basin identifiers")
    return tuple(basin_ids)


def append_basin_indices(inputs, site_index, data_basin_ids, model_basin_ids):
    """Map dataset row indices to a saved model's explicit string-ID order."""
    data_ids = validate_basin_ids(data_basin_ids)
    model_ids = validate_basin_ids(model_basin_ids)
    indices = np.asarray(site_index)
    if len(inputs) != 6 or indices.ndim != 1 or len(indices) != len(inputs[0]):
        raise ValueError("Expected six row-aligned inputs and one basin index per row")
    if indices.dtype.kind not in "iu" or not len(indices):
        raise ValueError("Basin row indices must be a nonempty integer array")
    if int(indices.min()) < 0 or int(indices.max()) >= len(data_ids):
        raise ValueError("Basin row index is outside its dataset manifest")
    lookup = {label: i for i, label in enumerate(model_ids)}
    mapping = np.array([lookup.get(label, -1) for label in data_ids], dtype=np.int64)
    result = mapping[indices]
    if np.any(result < 0):
        raise ValueError("The model has no fitted parameters for an input basin identity")
    return list(inputs) + [torch.from_numpy(result)]


class EntityInputs:
    def __init__(self, *args, basin_ids, entity_mode="film", entity_rank=8, **kwargs):
        ids = validate_basin_ids(basin_ids)
        if entity_mode not in MODES:
            raise ValueError("Unknown entity representation")
        if isinstance(entity_rank, bool) or not isinstance(entity_rank, int) or entity_rank < 1:
            raise ValueError("Entity rank must be a positive integer")
        super().__init__(*args, **kwargs)
        self.basin_ids, self.entity_mode, self.entity_rank = ids, entity_mode, entity_rank
        if entity_mode == "none":
            return
        # Preserve every pre-existing parameter and its random-number stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed()+40501)
            self.basin_embedding = nn.Embedding(len(ids), entity_rank)
            nn.init.normal_(self.basin_embedding.weight, std=.1)
            if entity_mode == "film":
                self.entity_affine = nn.Linear(entity_rank, 64, bias=False)
                nn.init.zeros_(self.entity_affine.weight)
            else:
                count = 4 if hasattr(self, "center_heads") else 2
                self.identity_readouts = nn.ModuleList([
                    nn.Linear(entity_rank, self.widths[0], bias=False) for _ in range(count)])
                for layer in self.identity_readouts:
                    nn.init.zeros_(layer.weight)

    def _readout(self, head, features, embedding, index):
        if self.entity_mode != "concat":
            return head(features)
        # Exactly the same function family as concatenating the identity vector
        # into the first affine layer. Split matmuls keep zero adjustment bitwise
        # compatible with the original, even after its shared heads are trained.
        value = head[0](features) + self.identity_readouts[index](embedding)
        for layer in head[1:]:
            value = layer(value)
        return value

    def forward(self, sequence, state, season, path1, path7, base_state, basin_index):
        if (basin_index.ndim != 1 or len(basin_index) != len(sequence)
                or basin_index.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
            raise ValueError("Expected one integer basin identity per row")
        index = basin_index.to(dtype=torch.int64)
        if not len(index) or int(index.min()) < 0 or int(index.max()) >= len(self.basin_ids):
            raise ValueError("Unknown model basin index")
        if self.entity_mode == "none":
            return super().forward(sequence, state, season, path1, path7, base_state)
        hidden = self.encoder(sequence)[1][0][-1]
        embedding = self.basin_embedding(index)
        if self.entity_mode == "film":
            scale, shift = self.entity_affine(embedding).chunk(2, dim=-1)
            hidden = hidden * (1. + torch.tanh(scale)) + torch.tanh(shift)
        history = torch.cat((hidden, state), dim=1)
        output = []
        for j, weather in enumerate((path1, path7)):
            features = torch.cat((history, season[:, j], base_state[:, j], weather), dim=1)
            if hasattr(self, "center_heads"):
                center = self._readout(self.center_heads[j], features, embedding, j)
                tail = self._readout(self.tail_heads[j], features, embedding, j+2)
                output.append(torch.cat((center, tail), dim=-1))
            else:
                output.append(self._readout(self.heads[j], features, embedding, j))
        return torch.stack(output, dim=1)

    def specification(self):
        spec = super().specification()
        return {**spec, "family": "entity_"+spec.get("family", "response"),
                "basin_ids": list(self.basin_ids), "entity_mode": self.entity_mode,
                "entity_rank": self.entity_rank, "information": "forecast"}


class EntityConditional(EntityInputs, dense.DenseConditional):
    pass


class EntityPoint(EntityInputs, dense.DenseResponse):
    pass


class EntityDensity(EntityInputs, dense.DenseMeanDistribution):
    pass


def build_model(specification):
    spec = dict(specification)
    classes = dict(entity_conditional=EntityConditional, entity_response=EntityPoint,
                   entity_mean_distribution=EntityDensity)
    if spec.get("family") not in classes:
        return dense.build_model(spec)
    cls = classes[spec.pop("family")]
    if spec.pop("backbone", "dense_history") != "dense_history" or spec.pop("information", "forecast") != "forecast":
        raise ValueError("Expected the historical dense backbone and issued forecast information")
    if cls is EntityPoint and spec.get("architecture", "shared") != "shared":
        raise ValueError("The ordinary control uses the shared point head")
    return cls(**spec)


def verify_inference_contract(model, inputs, ds):
    checks = dense.verify_inference_contract(model, inputs, ds)
    if isinstance(model, EntityInputs):
        checks.update(entity_mode=model.entity_mode, entity_rank=model.entity_rank,
                      known_basins=len(model.basin_ids), unseen_basin_transfer_claim=False)
    return checks
