"""Continue three existing members against two frozen family means.

The objective is ordinary complete-point squared risk plus a per-member
function-change penalty. It is not a new negative-correlation principle.
The caller owns checkpoint provenance, legal phases, caches, and admission.
All functions use the regional F state; they do not represent mature S updates.
"""
import math

import numpy as np
import torch
from torch import nn

from . import scaled_components


def _point_array(value, shape, name, *, positive=False):
    if (not torch.is_tensor(value) or value.dtype != torch.float64
            or value.device.type != "cpu" or tuple(value.shape) != tuple(shape)):
        raise ValueError(f"{name} must be an aligned CPU float64 tensor")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")
    if bool((value <= 0 if positive else value < 0).any()):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")


def mean_three(values):
    """Use the stored NumPy three-member addition order, in original units."""
    if values.ndim != 3 or values.shape[0] != 3 or values.shape[2] != 2:
        raise ValueError("Expected three members, rows, and two leads")
    return ((values[0] + values[1]) + values[2]) / 3.


def decoded_point(model, inputs, anchor, scale):
    """Differentiable version of the existing C/R/Z nonnegative Q decoder.

    The float32 network and threshold are promoted separately. Retaining
    s * (tau * z) matters for agreement with saved inference predictions.
    At exactly zero, use the model derivative, as in the existing R/Z control.
    """
    if not isinstance(model, scaled_components.ScaledConditional):
        raise ValueError("Use an existing scaled conditional-head C/R/Z model")
    if model.training:
        raise ValueError("This continuation requires deterministic eval-mode dropout")
    if len(inputs) != 7 or not len(inputs[0]):
        raise ValueError("Declare the original seven model inputs")
    shape = (len(inputs[0]), 2)
    _point_array(anchor, shape, "historical prediction")
    _point_array(scale, shape, "historical loss scale", positive=True)
    raw = model(*inputs)
    z = scaled_components.normalized_prediction(model, raw).to(torch.float64)
    tau = model.threshold(inputs[-1]).to(torch.float64)
    unprojected = anchor.detach() + scale.detach() * (tau * z)
    point = torch.where(unprojected < 0., torch.zeros_like(unprojected), unprojected)
    if not bool(torch.isfinite(point).all()):
        raise FloatingPointError("Nonfinite complete member prediction")
    return point


def decoded_members(models, inputs, anchor, scale):
    if len(models) != 3 or len({id(model) for model in models}) != 3:
        raise ValueError("Use three distinct existing member models")
    return torch.stack([decoded_point(model, inputs, anchor, scale) for model in models])


def risk_terms(points, initial_points, background, target, scale, *,
               objective="full", rho=1.):
    """Pointwise losses in the fixed historical NMSE coordinate.

    points/initial_points: (3, rows, 2), nonnegative complete member Q.
    background: (2, rows, 2), ordered FiLM-Huber and CMAL family means.
    target/scale: (rows, 2), original units and the floored historical s.
    All fixed arrays are detached; only current member points get gradients.
    """
    if (objective not in ("full", "isolated") or isinstance(rho, bool)
            or not math.isfinite(rho) or rho < 0):
        raise ValueError("Declare the full/isolated objective and nonnegative rho")
    if not torch.is_tensor(target) or target.ndim != 2 or target.shape[1] != 2 or not len(target):
        raise ValueError("Expected a nonempty two-lead target")
    shape = tuple(target.shape)
    _point_array(points, (3, *shape), "member points")
    _point_array(initial_points, (3, *shape), "initial member points")
    _point_array(background, (2, *shape), "background family means")
    _point_array(target, shape, "target")
    _point_array(scale, shape, "historical loss scale", positive=True)
    initial_points, background = initial_points.detach(), background.detach()
    target, scale = target.detach(), scale.detach()
    family = mean_three(points)
    initial_family = mean_three(initial_points)
    prediction = ((family + background[0]) + background[1]) / 3.
    initial_prediction = ((initial_family + background[0]) + background[1]) / 3.
    member_change = (points - initial_points) / (3. * scale[None])
    change = (prediction - initial_prediction) / scale
    initial_error = (initial_prediction - target) / scale
    penalty = mean_three(member_change.square())
    full_risk = ((prediction - target) / scale).square()
    point_risk = (full_risk if objective == "full"
                  else ((family - target) / scale).square() / 9.)
    return dict(
        loss_elements=point_risk + rho * penalty,
        point_risk=point_risk, full_risk=full_risk,
        initial_full_risk=initial_error.square(),
        anchor_penalty=penalty,
        cross_term=2. * initial_error * change,
        output_change_square=change.square(),
        member_change_disagreement=mean_three((member_change - change[None]).square()),
        prediction=prediction, initial_prediction=initial_prediction,
        member_change=member_change,
    )


def basin_lead_weights(site_index, valid):
    """Weights whose all-row/all-lead mean is the equal-basin/lead mean.

    Each basin has its own valid target count for each lead. A shorter basin
    must not receive less weight. Invalid rows have zero weight; callers must
    avoid evaluating losses on NaN labels before applying these weights.
    """
    site_index, valid = np.asarray(site_index), np.asarray(valid)
    if (site_index.ndim != 1 or site_index.dtype.kind not in "iu" or not len(site_index)
            or valid.shape != (len(site_index), 2) or valid.dtype != bool):
        raise ValueError("Use aligned basin indices and a two-lead validity mask")
    sites = np.unique(site_index)
    if not np.array_equal(sites, np.arange(len(sites))):
        raise ValueError("Keep complete consecutive basin indices")
    result = np.zeros(valid.shape, dtype=np.float64)
    for site in sites:
        for lead in (0, 1):
            take = (site_index == site) & valid[:, lead]
            count = int(take.sum())
            if not count:
                raise ValueError("Every basin and lead needs valid support")
            result[take, lead] = len(site_index) / (len(sites) * count)
    return result


def configure_trainable(model, scope):
    """Select all parameters or only the original four output linear layers."""
    if not isinstance(model, scaled_components.ScaledConditional) or scope not in ("all", "readout"):
        raise ValueError("Declare a C/R/Z model and all/readout scope")
    for parameter in model.parameters():
        parameter.requires_grad_(scope == "all")
        parameter.grad = None
    if scope == "readout":
        for head in (*model.center_heads, *model.tail_heads):
            if not isinstance(head[-1], nn.Linear):
                raise ValueError("The original output layer must be linear")
            for parameter in head[-1].parameters():
                parameter.requires_grad_(True)
    model.eval()
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]
