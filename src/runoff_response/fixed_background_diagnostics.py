"""Bounded diagnostics for existing regional members, without optimization."""
import numpy as np
import torch

from .fixed_background_continuation import configure_trainable, decoded_members, risk_terms
from .zero_safe_basin_score import joint_basin_score


def balanced_probe_indices(site_index, size=128):
    """Choose a small, deterministic, label-free sample covering every basin."""
    site_index = np.asarray(site_index)
    sites = np.unique(site_index)
    if (site_index.ndim != 1 or site_index.dtype.kind not in "iu" or type(size) is not int
            or not len(sites) or not np.array_equal(sites, np.arange(len(sites))) or size < len(sites)):
        raise ValueError("Use consecutive basin indices and enough slots for every basin")
    chosen = []
    for site in sites:
        rows = np.flatnonzero(site_index == site)
        count = size // len(sites) + int(site < size % len(sites))
        if len(rows) < count:
            raise ValueError("A basin has insufficient distinct diagnostic rows")
        positions = np.rint(np.linspace(0, len(rows) - 1, count)).astype(np.int64)
        chosen.extend(rows[positions].tolist())
    result = np.asarray(chosen, dtype=np.int64)
    if len(result) != size or len(np.unique(result)) != size:
        raise ValueError("Diagnostic rows must be distinct and have the declared count")
    return result


def point_metrics(dataset, prediction, valid, minimum_per_basin=1):
    """NMSE and original-unit MSE/MAE on exactly the same basin/lead support."""
    score = joint_basin_score(dataset, prediction, valid, minimum_per_basin=minimum_per_basin)
    rows, leads = [], []
    for j, lead in enumerate((1, 7)):
        block = []
        for site in np.unique(dataset["site_index"]):
            take = valid[:, j] & (dataset["site_index"] == site)
            error = prediction[take, j] - dataset["y"][take, j]
            row = dict(site_index=int(site), lead=lead, count=int(take.sum()),
                       mse=float(np.mean(error * error)), mae=float(np.mean(np.abs(error))))
            rows.append(row)
            block.append(row)
        leads.append(dict(lead=lead, macro_nmse=score["by_lead"][j],
            macro_mse=float(np.mean([r["mse"] for r in block])),
            macro_mae=float(np.mean([r["mae"] for r in block])),
            targets=sum(r["count"] for r in block), basins=len(block)))
    return dict(criterion=score["criterion"], joint_nmse=score["joint"], by_lead=leads, by_basin=rows)


def projection_lower_bound(dataset, background, valid, minimum_per_basin=1):
    """Describe the unavoidable error if all three learned outputs are >= 0.

    The target-clipped bound is a label-using diagnostic, not a forecast, model,
    or achievable accuracy claim. No actual trained prediction is replaced.
    """
    background = np.asarray(background)
    shape = dataset["y"].shape
    if (background.shape != (2, *shape) or not np.isfinite(background).all()
            or (background < 0).any()):
        raise ValueError("Use the two aligned nonnegative frozen family means")
    lower = (background[0] + background[1]) / 3.
    target = np.where(valid, dataset["y"], 0.)
    oracle = np.maximum(target, lower)
    metrics = point_metrics(dataset, oracle, valid, minimum_per_basin)
    by_lead = []
    for j, lead in enumerate((1, 7)):
        fractions = []
        for site in np.unique(dataset["site_index"]):
            take = valid[:, j] & (dataset["site_index"] == site)
            fractions.append(float(np.mean(dataset["y"][take, j] < lower[take, j])))
        by_lead.append(dict(lead=lead, basin_mean_fraction_target_below_bound=float(np.mean(fractions)),
            targets_below_bound=int(np.sum(valid[:, j] & (target[:, j] < lower[:, j])))))
    return dict(label_using_diagnostic_not_forecast=True, lower_bound_formula="(U+V)/3",
                optimistic_nonnegative_member_error=metrics, by_lead=by_lead)


def _gradient_summary(first, second):
    a, b = first.to(torch.float64), second.to(torch.float64)
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise FloatingPointError("A diagnostic gradient is nonfinite")
    na, nb = float(torch.linalg.vector_norm(a)), float(torch.linalg.vector_norm(b))
    dot = float(torch.dot(a, b))
    return dict(parameters=a.numel(), full_norm=na, isolated_norm=nb,
                difference_norm=float(torch.linalg.vector_norm(a - b)),
                cosine=None if na == 0. or nb == 0. else dot / (na * nb),
                exact_same=torch.equal(a, b))


def gradient_probe(models, inputs, base, scale, target, background, weights):
    """Compare two initial loss gradients without taking an optimizer step.

    Initial member values use the same batch and evaluation function as the
    current members. A separate reader compares these values with full-grid
    caches, where a different BLAS batch shape can change rounding.
    """
    if len(models) != 3 or weights.shape != target.shape:
        raise ValueError("Use three members and aligned equal-basin/lead weights")
    named, readouts, before = [], set(), []
    for i, model in enumerate(models):
        readout_names = set(configure_trainable(model, "readout"))
        configure_trainable(model, "all")
        named.extend((f"member{i}.{name}", p) for name, p in model.named_parameters())
        readouts.update(f"member{i}.{name}" for name in readout_names)
        before.append({name: value.detach().clone() for name, value in model.state_dict().items()})
    rng_before = torch.get_rng_state().clone()
    points = decoded_members(models, inputs, base, scale)
    initial = points.detach().clone()
    full = risk_terms(points, initial, background, target, scale, objective="full", rho=1.)
    isolated = risk_terms(points, initial, background, target, scale, objective="isolated", rho=1.)
    if bool(full["anchor_penalty"].any()) or bool(isolated["anchor_penalty"].any()):
        raise AssertionError("The function-change penalty must be exactly zero at initialization")
    lf = (full["loss_elements"] * weights).mean()
    li = (isolated["loss_elements"] * weights).mean()
    output_gradient = torch.autograd.grad(lf, points, retain_graph=True)[0]
    expected = (2. * (full["prediction"].detach() - target) / (9. * scale.square())
                * weights / target.numel()).expand_as(points)
    torch.testing.assert_close(output_gradient, expected, rtol=1e-12, atol=1e-14)
    parameters = [p for _, p in named]
    gf = torch.autograd.grad(lf, parameters, retain_graph=True, allow_unused=True)
    gi = torch.autograd.grad(li, parameters, allow_unused=True)
    parts = [(name, torch.zeros_like(p).reshape(-1) if a is None else a.detach().reshape(-1),
              torch.zeros_like(p).reshape(-1) if b is None else b.detach().reshape(-1))
             for (name, p), a, b in zip(named, gf, gi, strict=True)]
    summaries = {}
    for group in ("all", "readout", "non_readout"):
        keep = [(a, b) for name, a, b in parts if group == "all"
                or (name in readouts) == (group == "readout")]
        summaries[group] = _gradient_summary(torch.cat([a for a, _ in keep]), torch.cat([b for _, b in keep]))
    for model, state in zip(models, before, strict=True):
        for name, value in model.state_dict().items():
            if not torch.equal(value, state[name]):
                raise AssertionError("Gradient inspection changed an existing model value")
        if any(p.grad is not None for p in model.parameters()):
            raise AssertionError("autograd.grad should not accumulate persistent parameter gradients")
    if not torch.equal(rng_before, torch.get_rng_state()):
        raise AssertionError("Eval-mode diagnostic changed the training RNG")
    result = dict(rows=len(target), full_objective=float(lf.detach()), isolated_objective=float(li.detach()),
        initial_anchor_penalty_exactly_zero=True, complete_point_gradient_matches_analytic=True,
        groups=summaries, unused_parameter_tensors=dict(full=sum(x is None for x in gf),
        isolated=sum(x is None for x in gi)), parameter_values_unchanged=True,
        optimizer_created=False, optimizer_steps=0, rng_unchanged=True)
    return result, initial.detach().numpy()
