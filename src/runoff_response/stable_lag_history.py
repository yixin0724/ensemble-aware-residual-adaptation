"""Matched causal history filters with stable poles or free lag coefficients.

The stable kernel follows the diagonal state-space representation and S4D-Lin
initialization idea of Gu et al. (2022), arXiv:2206.11893. This is an independent,
discrete-pole implementation, not a reproduction of S4D or S4D-FT. Its input and
output coefficients are combined, a fixed initial time scale sets the frequency
coordinate, and the initial finite-window kernel has unit energy. No third-party source is
embedded. See the R40 stable-memory protocol for attribution and comparisons.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import dense
from .dense import predict, train_epoch, training_targets


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def causal_filter(sequence, kernel):
    """Convolve (batch, time, channel) inputs with (channel, lag) kernels.

    Zero padding implements linear convolution; lag zero multiplies the current
    input. The returned prefix contains no circular wrap-around from the end.
    """
    if sequence.ndim != 3 or kernel.ndim != 2 or sequence.shape[-1] != kernel.shape[0]:
        raise ValueError("Expected channel-matched sequence and kernel")
    length, support = sequence.shape[1], kernel.shape[1]
    if length < 1 or support < 1:
        raise ValueError("Nonempty sequence and kernel required")
    transform_length = 2 * max(length, support)
    inputs = torch.fft.rfft(sequence.transpose(1, 2), n=transform_length)
    weights = torch.fft.rfft(kernel, n=transform_length)
    return torch.fft.irfft(inputs * weights[None], n=transform_length)[..., :length].transpose(1, 2)


class StablePoleKernel(nn.Module):
    """Sum of damped sinusoids; each pair is one real 2-D stable state.

    Four real parameters per pair control decay, phase, cosine and sine gain.
    A positive rate floor prevents a discrete pole from reaching unit modulus.
    Stability of these linear states is not a guarantee for the whole network.
    """

    rate_floor = 1e-4

    def __init__(self, channels=32, length=128, pairs=32):
        super().__init__()
        for value, name in ((channels, "channels"), (length, "length"), (pairs, "pairs")):
            _positive_integer(value, name)
        self.channels, self.length, self.pairs = channels, length, pairs
        delta = torch.exp(torch.empty(channels).uniform_(math.log(.001), math.log(.1)))
        rates = (delta[:, None] / 2).expand(channels, pairs).clone()
        self.raw_rate = nn.Parameter(torch.log(torch.expm1(rates - self.rate_floor)))
        self.frequency = nn.Parameter((math.pi * torch.arange(pairs))[None].expand(channels, pairs).clone())
        self.cosine = nn.Parameter(torch.randn(channels, pairs))
        self.sine = nn.Parameter(torch.randn(channels, pairs))
        # Keep the initial time scale as the frequency coordinate. Directly
        # learning the small discrete phase with the common Adam step would
        # change the intended update scale, particularly in slow channels.
        # This fixed buffer adds no independently learned pole parameter.
        self.register_buffer("initial_delta", delta)
        self.register_buffer("lags", torch.arange(length, dtype=torch.float32))
        with torch.no_grad():
            energy = self().square().sum(dim=-1).sqrt().clamp_min(1e-6)
            self.cosine.div_(energy[:, None])
            self.sine.div_(energy[:, None])

    def rates(self):
        return F.softplus(self.raw_rate) + self.rate_floor

    def phases(self):
        return self.initial_delta[:, None] * self.frequency

    def forward(self):
        angle = self.phases()[..., None] * self.lags
        envelope = torch.exp(-self.rates()[..., None] * self.lags)
        return (envelope * (self.cosine[..., None] * torch.cos(angle)
                            + self.sine[..., None] * torch.sin(angle))).sum(dim=1)


class FreeLagKernel(nn.Module):
    """An unrestricted FIR kernel initialized to the matched stable function."""

    def __init__(self, initial):
        super().__init__()
        if initial.ndim != 2 or min(initial.shape) < 1:
            raise ValueError("A channel by lag initializer is required")
        self.coefficients = nn.Parameter(initial.detach().clone())

    def forward(self):
        return self.coefficients


class CausalLagBlock(nn.Module):
    def __init__(self, channels, length, pairs, mode, dropout):
        super().__init__()
        if mode not in ("stable", "free"):
            raise ValueError("Expected stable or free lag parameterization")
        self.norm = nn.LayerNorm(channels)
        initial = StablePoleKernel(channels, length, pairs)
        self.kernel = initial if mode == "stable" else FreeLagKernel(initial())
        self.direct = nn.Parameter(torch.ones(channels))
        self.mixing = nn.Linear(channels, 2 * channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, sequence):
        normalized = self.norm(sequence)
        filtered = causal_filter(normalized, self.kernel()) + normalized * self.direct
        transformed = F.glu(self.mixing(F.gelu(filtered)), dim=-1)
        return sequence + self.dropout(transformed)


class StableLagEncoder(nn.Module):
    def __init__(self, length=128, channels=32, pairs=32, depth=2, mode="stable",
                 hidden=128, dropout=.1, layer_norm=True):
        super().__init__()
        for value, name in ((length, "length"), (channels, "channels"),
                            (pairs, "pairs"), (depth, "depth"), (hidden, "hidden")):
            _positive_integer(value, name)
        if mode not in ("stable", "free"):
            raise ValueError("Expected stable or free lag parameterization")
        if 4 * pairs != length:
            raise ValueError("Matched study requires four real pole parameters per lag")
        if isinstance(dropout, bool) or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must be finite and in [0, 1)")
        if not isinstance(layer_norm, bool):
            raise ValueError("layer_norm must be boolean")
        self.length, self.mode = length, mode
        self.projection = nn.Linear(6, channels)
        self.blocks = nn.ModuleList([CausalLagBlock(channels, length, pairs, mode, dropout)
                                     for _ in range(depth)])
        self.readout = dense.DenseResidual(2 * channels, hidden, 32, dropout, layer_norm)

    def temporal_outputs(self, sequence):
        if sequence.ndim != 3 or tuple(sequence.shape[1:]) != (self.length, 6):
            raise ValueError(f"Expected (batch, {self.length}, 6) history")
        values, masks = sequence[..., :3], sequence[..., 3:]
        if not bool(((masks == 0) | (masks == 1)).all()):
            raise ValueError("History masks must be binary")
        valid = masks.bool()
        if not bool(torch.isfinite(values[valid]).all()):
            raise ValueError("Valid historical observations must be finite")
        clean = torch.cat((torch.where(valid, values, torch.zeros_like(values)), masks), dim=-1)
        encoded = self.projection(clean)
        for block in self.blocks:
            encoded = block(encoded)
        return encoded

    def embedding(self, sequence):
        encoded = self.temporal_outputs(sequence)
        return self.readout(torch.cat((encoded[:, -1], encoded.mean(dim=1)), dim=-1))

    def forward(self, sequence):
        return None, (self.embedding(sequence).unsqueeze(0), None)


class LagInputs:
    def __init__(self, *args, lag_mode="stable", lag_channels=32, lag_pairs=32,
                 lag_depth=2, **kwargs):
        super().__init__(*args, **kwargs)
        self.lag_mode, self.lag_channels = lag_mode, lag_channels
        self.lag_pairs, self.lag_depth = lag_pairs, lag_depth
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed())
            self.encoder = StableLagEncoder(self.context_length, lag_channels, lag_pairs,
                lag_depth, lag_mode, self.dense_hidden, self.dense_dropout, self.dense_layer_norm)

    def specification(self):
        spec = super().specification()
        return {**spec, "backbone": "stable_lag_history", "family": "lag_"+spec.get("family", "response"),
                "lag_mode": self.lag_mode, "lag_channels": self.lag_channels,
                "lag_pairs": self.lag_pairs, "lag_depth": self.lag_depth,
                "information": "forecast"}


class LagConditional(LagInputs, dense.DenseConditional):
    pass


class LagPoint(LagInputs, dense.DenseResponse):
    pass


class LagDensity(LagInputs, dense.DenseMeanDistribution):
    pass


def build_model(specification):
    spec = dict(specification)
    classes = dict(lag_conditional=LagConditional, lag_response=LagPoint,
                   lag_mean_distribution=LagDensity)
    if spec.get("family") not in classes:
        return dense.build_model(spec)
    cls = classes[spec.pop("family")]
    if spec.pop("backbone", "stable_lag_history") != "stable_lag_history":
        raise ValueError("Expected the lag-history backbone")
    if spec.pop("information", "forecast") != "forecast":
        raise ValueError("Expected the issued forecast information condition")
    if cls is LagPoint and spec.get("architecture", "shared") != "shared":
        raise ValueError("The matched point model uses shared history")
    return cls(**spec)


def verify_inference_contract(model, inputs, ds):
    result = dense.verify_inference_contract(model, inputs, ds)
    if isinstance(model, LagInputs):
        result.update(backbone="stable_lag_history", lag_mode=model.lag_mode,
                      finite_history_only=True, no_physical_state_identification=True)
    return result
