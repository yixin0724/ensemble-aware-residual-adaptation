"""Basin-wise minimization of the same separable complete-response objective.

No representation, fitting row, mixture, penalty, or published decoder changes.
Separate line searches prevent one basin's clipping kink from stopping every
other basin's unrelated coefficients. Nonsmooth local minima can still occur.
"""
import math
import time
import numpy as np
import torch

from . import system_response as base


def basin_batch(batch, basin):
    return {key: value[basin:basin+1] for key, value in batch.items()}


def fit(cache, ds, background, lead_index, fit_mask, target, alpha, *, guard=None,
        max_iter=120, continuation=True, initial_state=None):
    start = time.monotonic()
    statistics = base.neural_statistics(cache, ds["site_index"], fit_mask)
    batch = base.pack(cache, ds, background, lead_index, fit_mask, statistics, with_labels=True)
    basins = len(statistics["mean"])
    parameters = np.zeros((basins, 3, 6, 33), np.float64)
    if initial_state is not None:
        if initial_state.shape != parameters.shape:
            raise ValueError("Warm-start identity must match every source and basin")
        parameters[:] = initial_state
    records = []
    for basin in range(basins):
        small = basin_batch(batch, basin)
        theta = torch.tensor(parameters[basin:basin+1], dtype=torch.float64, requires_grad=True)
        # Multiplying a single-basin objective by 1/B restores the original
        # coordinate's risk scale and the original numerical stopping tolerances.
        optimizer = torch.optim.LBFGS([theta], lr=1.0, max_iter=max_iter,
            max_eval=math.ceil(max_iter*1.5), tolerance_grad=1e-7, tolerance_change=1e-11,
            history_size=10, line_search_fn="strong_wolfe")
        trace = []

        def closure():
            optimizer.zero_grad(set_to_none=True)
            value, risk, penalty = base.objective(theta, small, target, alpha)
            loss = value/basins
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite independent-basin response loss")
            loss.backward()
            gradient = float(theta.grad.detach().abs().max())
            if not math.isfinite(gradient):
                raise FloatingPointError("Nonfinite independent-basin gradient")
            trace.append(dict(loss=float(value.detach()), risk=float(risk.detach()),
                penalty=float(penalty.detach()), gradient_inf=gradient))
            if guard is not None and len(trace) % 20 == 0:
                guard.check()
            return loss

        try:
            closure()
            initial = dict(trace[-1])
            optimizer.step(closure)
            closure()
            continued = continuation and trace[-1]["gradient_inf"] > 1e-5
            if continued:
                optimizer.step(closure)
                closure()
            if trace[-1]["loss"] > initial["loss"]+1e-8:
                raise ArithmeticError("Independent solver worsened its starting objective")
            parameters[basin] = theta.detach().numpy()[0]
        except BaseException as exc:
            parameters[basin] = theta.detach().numpy()[0]
            exc.partial_state = dict(theta=parameters.copy(), **statistics)
            exc.partial_trace = dict(completed_basins=records, partial_basin=basin, trace=trace)
            raise
        records.append(dict(site_index=basin, initial=initial, final=trace[-1],
            iterations=int(optimizer.state[theta].get("n_iter", 0)), evaluations=len(trace),
            continued=bool(continued), gradient_small=trace[-1]["gradient_inf"] <= 1e-5,
            last_trace=trace[-5:]))
        if guard is not None:
            guard.check()
    initial = {key: float(np.mean([r["initial"][key] for r in records])) for key in ("loss", "risk", "penalty")}
    final = {key: float(np.mean([r["final"][key] for r in records])) for key in ("loss", "risk", "penalty")}
    initial["gradient_inf"] = max(r["initial"]["gradient_inf"] for r in records)
    final["gradient_inf"] = max(r["final"]["gradient_inf"] for r in records)
    with torch.no_grad():
        joint, risk, penalty = base.objective(torch.from_numpy(parameters), batch, target, alpha)
    if abs(float(joint)-final["loss"]) > 1e-10:
        raise AssertionError("Basin objective aggregation changed the original risk")
    return dict(theta=parameters, **statistics), dict(target=target, alpha=alpha, lead_index=lead_index,
        solver="independent_basin_LBFGS", source_and_objective_unchanged=True,
        objective_scale_matches_original=True, fitting_rows=int(fit_mask.sum()),
        parameters=parameters.size, initial=initial, final=final, basins=records,
        iterations=sum(r["iterations"] for r in records), max_iterations_per_basin=max_iter*2,
        continued=any(r["continued"] for r in records), gradient_small=all(r["gradient_small"] for r in records),
        basins_with_large_gradient=sum(not r["gradient_small"] for r in records),
        displacement_l2=float(np.linalg.norm(parameters)), seconds=time.monotonic()-start)
