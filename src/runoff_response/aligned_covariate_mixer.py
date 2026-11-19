"""A fixed, horizon-separated adaptation of TSMixer-Ext's alignment idea.

Chen et al., TMLR 09/2023, Appendix B.3:
https://arxiv.org/abs/2303.06053v5

This is an independent PyTorch task adaptation, not the unpublished official
Ext implementation. It retains our existing signed/component and point heads,
auxiliary scales, raw weather summaries, and point decoding. Static CFM, RevIN,
new weather variables, and intermediate forecast targets are not introduced.
See covariate-mixer-exploration-2026-11-05/docs/prototype-design-v1.md.
"""

import torch
from torch import nn

from . import scaled_components as scaled


HISTORY_LENGTH = 128
PREFIX_POSITIONS = (4, 10)
WIDTH = 32
BLOCKS = 2
DROPOUT = 0.1
BACKBONE = "aligned_covariate_mixer"


def mixer_specification():
    """The one proposed architecture, without an unmeasured tuning menu."""
    return dict(version=1, history_length=HISTORY_LENGTH,
        prefix_positions=list(PREFIX_POSITIONS), width=WIDTH, blocks=BLOCKS,
        dropout=DROPOUT, activation="relu", normalization="post_residual_2d",
        readout="flatten_linear_layernorm", history_channels=6,
        weather_position_channels="precipitation_raw_and_log1p",
        horizon_parameter_sharing=False, static_CFM=False, RevIN=False)


class PositionFeatures(nn.Module):
    """Share a feature map across positions, with a residual width mapping."""

    def __init__(self, positions, inputs, outputs):
        super().__init__()
        self.skip = nn.Identity() if inputs == outputs else nn.Linear(inputs, outputs)
        self.transform = nn.Sequential(
            nn.Linear(inputs, WIDTH), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(WIDTH, outputs), nn.Dropout(DROPOUT),
        )
        self.norm = nn.LayerNorm((positions, outputs))

    def forward(self, values):
        return self.norm(self.skip(values) + self.transform(values))


class PositionMixing(nn.Module):
    """Share a temporal map across channels of one horizon's own tensor."""

    def __init__(self, positions, features):
        super().__init__()
        self.transform = nn.Sequential(
            nn.Linear(positions, positions), nn.ReLU(), nn.Dropout(DROPOUT))
        self.norm = nn.LayerNorm((positions, features))

    def forward(self, values):
        mixed = self.transform(values.transpose(1, 2)).transpose(1, 2)
        return self.norm(values + mixed)


class AlignedHistoryWeather(nn.Module):
    """Project history to a short position axis before mixing with weather.

The axis is a learned computation axis. It does not certify physical alignment
of runoff-day boundaries or the retrospective weather archive's valid times.
"""

    def __init__(self, positions):
        super().__init__()
        if positions not in PREFIX_POSITIONS:
            raise ValueError("Only the existing four/ten-position weather prefixes are defined")
        self.positions = positions
        self.history_projection = nn.Linear(HISTORY_LENGTH, positions)
        self.history_features = PositionFeatures(positions, 6, WIDTH)
        self.weather_features = PositionFeatures(positions, 2, WIDTH)
        blocks = [nn.Sequential(
            PositionMixing(positions, 2 * WIDTH),
            PositionFeatures(positions, 2 * WIDTH, WIDTH),
        )]
        blocks.extend(nn.Sequential(
            PositionMixing(positions, WIDTH), PositionFeatures(positions, WIDTH, WIDTH))
            for _ in range(BLOCKS - 1))
        self.joint = nn.Sequential(*blocks)
        self.readout = nn.Sequential(
            nn.Flatten(1), nn.Linear(positions * WIDTH, 32), nn.LayerNorm(32))

    def forward(self, sequence, weather):
        if sequence.ndim != 3 or tuple(sequence.shape[1:]) != (HISTORY_LENGTH, 6):
            raise ValueError("Expected the unchanged 128-by-6 historical input")
        if (weather.ndim != 2 or weather.shape[0] != sequence.shape[0]
                or weather.shape[1] != 6 + 2 * self.positions):
            raise ValueError("Expected this horizon's original weather vector")
        past = self.history_projection(sequence.transpose(1, 2)).transpose(1, 2)
        # The first six fields are retained in the original final head. The
        # remaining pairs are standardized P and log1p(P), not P and T.
        future = weather[:, 6:].reshape(-1, self.positions, 2)
        aligned = torch.cat((self.history_features(past), self.weather_features(future)), dim=2)
        return self.readout(self.joint(aligned))


class AlignedInputs:
    """Replace only the active history path; preserve the existing head API."""

    def __init__(self, *args, context_length=HISTORY_LENGTH, **kwargs):
        if context_length != HISTORY_LENGTH:
            raise ValueError("This prototype fixes the existing 128-day context")
        if any(key in kwargs for key in ("dense_hidden", "dense_dropout", "dense_layer_norm")):
            raise ValueError("The replaced dense encoder has no active configuration here")
        super().__init__(*args, context_length=context_length, **kwargs)
        # Parent construction preserves its established head initialization.
        # Remove the old encoder's parameters instead of counting dead weights.
        self.encoder = nn.Identity()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed() + 40718)
            self.aligned_encoders = nn.ModuleList(
                AlignedHistoryWeather(positions) for positions in PREFIX_POSITIONS)

    def forward(self, sequence, state, season, path1, path7, base_state, scales):
        self.threshold(scales)
        log_scale = torch.log(scales.detach())
        output = []
        for j, weather in enumerate((path1, path7)):
            # Each horizon is separated before any temporal mixing or norm.
            # The other horizon's weather, season, B-state and scales cannot
            # enter this representation or this head.
            hidden = self.aligned_encoders[j](sequence, weather)
            x = torch.cat((hidden, state, season[:, j], base_state[:, j], weather), dim=1)
            if hasattr(self, "center_heads"):
                center = self._head(self.center_heads[j], x, log_scale[:, j], j)
                tail = self._head(self.tail_heads[j], x, log_scale[:, j], j + 2)
                output.append(torch.cat((center, tail), dim=-1))
            else:
                output.append(self._head(self.heads[j], x, log_scale[:, j], j))
        return torch.stack(output, dim=1)

    def specification(self):
        specification = super().specification()
        for key in ("dense_hidden", "dense_dropout", "dense_layer_norm"):
            specification.pop(key)
        specification.update(
            family="aligned_conditional" if hasattr(self, "center_heads") else "aligned_response",
            backbone=BACKBONE, mixer=mixer_specification())
        return specification


class AlignedConditional(AlignedInputs, scaled.ScaledConditional):
    pass


class AlignedPoint(AlignedInputs, scaled.ScaledPoint):
    pass


def build_model(specification):
    """Reconstruct the fixed adaptation or delegate an existing scale model."""
    spec = dict(specification)
    family = spec.get("family")
    if family not in ("aligned_conditional", "aligned_response"):
        return scaled.build_model(spec)
    spec.pop("family")
    if (spec.pop("backbone") != BACKBONE or spec.pop("mixer") != mixer_specification()
            or spec.pop("information") != "forecast"):
        raise ValueError("Preserve the fixed mixer and forecast information condition")
    cls = AlignedConditional if family == "aligned_conditional" else AlignedPoint
    return cls(**spec)


# The losses, physical-unit point decoder and training loop are unchanged.
loss_elements = scaled.loss_elements
training_targets = scaled.training_targets
predict = scaled.predict
train_epoch = scaled.train_epoch
