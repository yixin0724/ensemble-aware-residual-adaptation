"""Past-only multiscale views and optional lead-specific context weighting.

The coarse-history idea follows MF-LSTM, not its hourly task or recurrence.
This module aggregates standardized model features, not physical water volumes.
See accuracy-frontier-2026-10-28/docs/multiscale-history-source-reading.md.
"""
import numpy as np
import torch
from torch import nn

from . import conditional, dense


def compressed_history(ds, bank, widths=(1, 4, 13), bins=28):
    """Return overlapping chronological views ending at each origin's D-2.

    Each view contains ``bins`` adjacent blocks of ``width`` days. Values are
    averaged over available entries; mask channels become available fractions.
    Prefix sums avoid materializing every full daily window simultaneously.
    """
    widths = tuple(widths)
    if (isinstance(bins, bool) or not isinstance(bins, int) or bins < 1
            or not widths or any(isinstance(w, bool) or not isinstance(w, int) or w < 1 for w in widths)):
        raise ValueError('Positive integer bin counts and widths are required')
    dates = bank['dates']; sequence = bank['sequence']
    if not np.all(np.diff(dates) == np.timedelta64(1, 'D')):
        raise ValueError('History requires a contiguous daily calendar')
    if sequence.shape != (len(bank['sites']), len(dates), 6):
        raise ValueError('Expected Q/P/T and three availability channels')
    context = np.asarray(ds['context']); site = np.asarray(ds['site_index'])
    if context.ndim != 1 or not len(context) or site.shape != context.shape:
        raise ValueError('Expected nonempty aligned site and context indexes')
    if (np.any(context < bins * max(widths) - 1) or np.any(context >= len(dates))
            or np.any(site < 0) or np.any(site >= len(bank['sites']))):
        raise ValueError('Insufficient history or invalid site/context index')
    if not np.array_equal(dates[context], ds['issue'] - np.timedelta64(2, 'D')):
        raise ValueError('Historical windows must end at issue D-2')
    if not np.isfinite(sequence).all():
        raise ValueError('Nonfinite standardized historical bank')
    mask = sequence[..., 3:]
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError('Source availability must be binary')
    shape = (len(bank['sites']), len(dates) + 1, 3)
    sums = np.zeros(shape, dtype=np.float64)
    counts = np.zeros(shape, dtype=np.float64)
    np.cumsum(sequence[..., :3].astype(np.float64) * mask, axis=1, out=sums[:, 1:])
    np.cumsum(mask, axis=1, dtype=np.float64, out=counts[:, 1:])
    output = np.empty((len(context), len(widths) * bins, 6), dtype=np.float32)
    for j, width in enumerate(widths):
        end = context[:, None] + 1 - np.arange(bins - 1, -1, -1) * width
        start = end - width
        count = counts[site[:, None], end] - counts[site[:, None], start]
        total = sums[site[:, None], end] - sums[site[:, None], start]
        values = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        output[:, j * bins:(j + 1) * bins, :3] = values
        output[:, j * bins:(j + 1) * bins, 3:] = count / width
    return output


class SharedScaleEncoder(nn.Module):
    """The same dense map is used for every declared scale view."""

    def __init__(self, bins, scales, hidden, dropout, layer_norm):
        super().__init__()
        self.bins, self.scales = bins, scales
        self.mapping = dense.DenseHistoryEncoder(bins, hidden, dropout, layer_norm)

    def embedding(self, sequence):
        if sequence.ndim != 3 or tuple(sequence.shape[1:]) != (self.bins * self.scales, 6):
            raise ValueError('Input does not match the declared scale layout')
        n = sequence.shape[0]
        return self.mapping.embedding(sequence.reshape(n * self.scales, self.bins, 6)).reshape(n, self.scales, 32)


class MultiscaleInputs:
    def __init__(self, *args, scale_widths=(1, 4, 13), scale_bins=28,
                 fusion='concatenate', **kwargs):
        if fusion not in ('concatenate', 'state_gate', 'weather_gate'):
            raise ValueError('Unknown multiscale fusion')
        scale_widths = tuple(scale_widths)
        if (isinstance(scale_bins, bool) or not isinstance(scale_bins, int) or scale_bins < 1
                or not scale_widths or any(isinstance(w, bool) or not isinstance(w, int) or w < 1 for w in scale_widths)):
            raise ValueError('Invalid scale layout')
        tokens = scale_bins * len(scale_widths)
        if kwargs.get('context_length', tokens) != tokens:
            raise ValueError('Context length must equal the number of compressed tokens')
        kwargs['context_length'] = tokens
        super().__init__(*args, **kwargs)
        if getattr(self, 'architecture', 'shared') != 'shared':
            raise ValueError('This study uses shared response representations')
        self.scale_widths, self.scale_bins, self.fusion = scale_widths, scale_bins, fusion
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed())
            self.encoder = SharedScaleEncoder(scale_bins, len(scale_widths), self.dense_hidden,
                self.dense_dropout, self.dense_layer_norm)
            self.fusion_layer = dense.DenseResidual(len(scale_widths) * 32, self.dense_hidden,
                32, self.dense_dropout, self.dense_layer_norm)
            if fusion != 'concatenate':
                self.gates = nn.ModuleList([
                    nn.Sequential(nn.Linear(len(scale_widths) * 32 + 77 + 4 + 3
                        + (weather if fusion == 'weather_gate' else 0), 32),
                        nn.SiLU(), nn.Linear(32, len(scale_widths))) for weather in (14, 26)
                ])
                for gate in self.gates:
                    nn.init.zeros_(gate[-1].weight)
                    nn.init.zeros_(gate[-1].bias)

    def history_for_lead(self, encoded, state, season, weather, base_state, lead_index, common=None):
        if common is None:
            common = self.fusion_layer(encoded.flatten(1))
        if self.fusion == 'concatenate':
            return common, None
        fields = [encoded.flatten(1), state, season, base_state]
        if self.fusion == 'weather_gate':
            fields.append(weather)
        weights = torch.softmax(self.gates[lead_index](torch.cat(fields, dim=1)), dim=-1)
        # Uniform weights recover the ordinary nonlinear concatenation exactly.
        adjustment = (encoded * (weights - 1. / len(self.scale_widths))[..., None]).sum(dim=1)
        return common + adjustment, weights

    def forward(self, sequence, state, season, path1, path7, base_state):
        encoded = self.encoder.embedding(sequence)
        common = self.fusion_layer(encoded.flatten(1))
        output = []
        for j, weather in enumerate((path1, path7)):
            hidden, _ = self.history_for_lead(encoded, state, season[:, j], weather, base_state[:, j], j, common)
            x = torch.cat((hidden, state, season[:, j], base_state[:, j], weather), dim=1)
            if isinstance(self, conditional.ConditionalResponseModel):
                output.append(torch.cat((self.center_heads[j](x), self.tail_heads[j](x)), dim=-1))
            else:
                output.append(self.heads[j](x))
        return torch.stack(output, dim=1)

    def specification(self):
        return {**super().specification(), 'backbone': 'multiscale_history',
            'scale_widths': list(self.scale_widths), 'scale_bins': self.scale_bins, 'fusion': self.fusion}


class MultiscaleConditional(MultiscaleInputs, dense.DenseConditional):
    pass


class MultiscaleResponse(MultiscaleInputs, dense.DenseResponse):
    pass


class MultiscaleDistribution(MultiscaleInputs, dense.DenseMeanDistribution):
    pass


def build_model(specification):
    spec = dict(specification)
    if spec.pop('backbone', 'multiscale_history') != 'multiscale_history':
        raise ValueError('Expected the multiscale history backbone')
    if spec.pop('information', 'forecast') != 'forecast':
        raise ValueError('Expected the declared forecast information condition')
    family = spec.pop('family', 'response')
    classes = dict(conditional=MultiscaleConditional, response=MultiscaleResponse,
        mean_distribution=MultiscaleDistribution)
    if family not in classes:
        raise ValueError(family)
    return classes[family](**spec)
