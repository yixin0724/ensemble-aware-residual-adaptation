"""Forecast-aware direct-Q LSTM with explicitly indexed sparse endpoints.

This is a task adaptation of the separate historical and forecast LSTMs in
Nearing et al. (Nature 2024), not a reproduction of that study. Decoder steps
are stored forecast positions, not an asserted alignment of physical days.
The two permitted views share parameters and the history-only handoff state.
"""
import math

from torch import nn
import torch

from .tide_endpoint import decode_q


class EndpointReadout(nn.Module):
    """Only first and second are allowed to adapt after offline fitting."""

    def __init__(self, hidden, width, dropout):
        super().__init__()
        self.compress = nn.Linear(hidden + 90, width)
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(width, 1)
        self.dropout = nn.Dropout(dropout)

    def capture(self, final, state, season, base_state, summary):
        earlier = torch.relu(self.compress(torch.cat((final, state, season, base_state, summary), -1)))
        preactivation = self.first(earlier)
        features = torch.relu(preactivation)
        result = self.second(self.dropout(features))
        return result, earlier, preactivation, features


class ForecastLSTMEndpoints(nn.Module):
    """Predict Q/s after 128 historical days and independent 4/10-position views."""

    def __init__(self, hidden=128, readout=32, static_width=8, dropout=.1, forget_bias=3.):
        super().__init__()
        if hidden not in (64, 128) or readout != 32 or static_width != 8:
            raise ValueError("Use the documented LSTM capacity and readout dimensions")
        if not math.isfinite(dropout) or not 0 <= dropout < 1 or forget_bias != 3.:
            raise ValueError("Invalid declared initialization or dropout")
        self.config = dict(hidden=hidden, readout=readout, static_width=static_width,
                           dropout=float(dropout), forget_bias=float(forget_bias))
        self.static = nn.Linear(7, static_width)
        self.history = nn.LSTM(6 + static_width, hidden, batch_first=True)
        self.weather = nn.LSTM(3 + static_width, hidden, batch_first=True)
        self.hidden_handoff = nn.Linear(hidden, hidden)
        self.cell_handoff = nn.Linear(hidden, hidden)
        self.endpoints = nn.ModuleList([EndpointReadout(hidden, readout, dropout) for _ in (1, 7)])
        for lstm in (self.history, self.weather):
            with torch.no_grad():
                # PyTorch adds the two biases. Set the forget bias once only.
                lstm.bias_ih_l0.zero_()
                lstm.bias_hh_l0.zero_()
                lstm.bias_hh_l0[hidden:2 * hidden].fill_(forget_bias)

    def specification(self):
        return dict(family="forecast_lstm_direct_q_endpoints_v1", **self.config)

    def capture(self, sequence, state, season, path1, path7, base_state, scale):
        if sequence.ndim != 3 or tuple(sequence.shape[1:]) != (128, 6):
            raise ValueError("Expected 128 historical positions and six channels")
        n = sequence.shape[0]
        for value, shape in ((state, (n, 77)), (season, (n, 2, 4)), (path1, (n, 14)),
                             (path7, (n, 26)), (base_state, (n, 2, 3)), (scale, (n, 2))):
            if tuple(value.shape) != shape:
                raise ValueError(f"Unexpected forecast LSTM input shape: {tuple(value.shape)}")
        static = torch.relu(self.static(state[:, 70:77]))
        historical = torch.cat((sequence, static[:, None].expand(-1, 128, -1)), -1)
        _, (hidden, cell) = self.history(historical)
        handoff = (torch.tanh(self.hidden_handoff(hidden)), self.cell_handoff(cell))
        raw, earlier, preactivation, features = [], [], [], []
        for j, (head, path, prefix) in enumerate(zip(self.endpoints, (path1, path7), (4, 10))):
            position = (torch.arange(prefix, dtype=sequence.dtype, device=sequence.device) / 9.)
            weather = torch.cat((path[:, 6:].reshape(n, prefix, 2),
                                 position[None, :, None].expand(n, -1, -1),
                                 static[:, None].expand(-1, prefix, -1)), -1)
            # Each call starts from history only, with its own frozen path scale.
            _, (last, _) = self.weather(weather, handoff)
            result, previous, before, after = head.capture(last[0], state, season[:, j],
                                                          base_state[:, j], path[:, :6])
            raw.append(result[:, 0])
            earlier.append(previous[:, None])
            preactivation.append(before[:, None])
            features.append(after[:, None])
        return dict(raw=torch.stack(raw, 1), earlier=torch.stack(earlier, 1),
                    preactivation=torch.stack(preactivation, 1), features=torch.stack(features, 1))

    def forward(self, *inputs):
        return self.capture(*inputs)["raw"]


def build_model(specification):
    spec = dict(specification)
    if spec.pop("family") != "forecast_lstm_direct_q_endpoints_v1":
        raise ValueError("Wrong forecast LSTM specification")
    return ForecastLSTMEndpoints(**spec)
