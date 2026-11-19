"""One fixed constrained-weight development comparison using saved forecasts."""
import argparse
from itertools import combinations
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

import complete_fusion_inventory_v1 as inv
from runoff_response.evaluation import compare
from runoff_response.io import read_json, write_json, save_npz, source_record, verify_records, sha256, ResourceGuard, timestamp

WORK, RUN, OLD = inv.WORK, inv.RUN, inv.OLD
OUT = RUN / "results/constrained-fusion-v1"
LOCK = RUN / "results/constrained-fusion-plan-v1.json"
COMMON = ("N_MSE", "N_Huber", "N_CMAL", "N_FiLM", "A_tree")
POOLS = {"broad_O": COMMON, **{f"broad_{key}": (*COMMON, f"N_{key}", f"{key}_tree") for key in ("C", "R", "Z")},
         **{f"thin_{key}": (f"N_{key}", "N_FiLM", "N_CMAL") for key in ("C", "R", "Z")},
         "thin_O": ("N_Huber", "N_FiLM", "N_CMAL")}
REFERENCE_NAMES = ("B", "P_C+C_tree", "Q_C+C_tree", "selected_complete_ordinary", "selected_extended_ordinary")


def prepare():
    plan = read_json(inv.LOCK)
    verify_records(plan["sources"], WORK)
    manifest = read_json(inv.OUT / "manifest.json")
    verify_records(manifest["outputs"], WORK)
    extra = [Path(__file__), RUN / "docs/constrained-fusion-protocol-v1.md", inv.OUT / "manifest.json",
             inv.OUT / "choice-lock.json", inv.OUT / "derived-points.npz"]
    write_json(LOCK, dict(created_utc=timestamp(), pools=POOLS,
        risk="mean across basins of mean squared error divided by the original training scale squared",
        weights="global per lead, nonnegative, sum one, no intercept", maximum_members=7,
        source_identity="saved 2008 held-out base-model forecasts, not nested OOF",
        sources=plan["sources"] + [source_record(p, WORK) for p in extra],
        all_later_values_previously_read=True, new_bottom_level_training=False))


def solve(ds, predictions, names, valid, j, nsites):
    take = valid[:, j]
    basin, y, scale = ds["site_index"][take], ds["y"][take, j], ds["scale"][take, j]
    x = np.column_stack([predictions[name][take, j] for name in names])
    counts = np.bincount(basin, minlength=nsites)
    if (counts < 20).any():
        raise ValueError("Insufficient basin support in the fixed fusion fit")
    row_weight = 1. / (nsites * counts[basin] * scale**2)
    h = x.T @ (x * row_weight[:, None])
    f = x.T @ (y * row_weight)
    constant = float(y @ (y * row_weight))
    eigenvalues = np.linalg.eigvalsh(h)
    if eigenvalues.min() < -1e-10 * max(1., eigenvalues.max()):
        raise AssertionError("Weighted squared-risk matrix is not positive semidefinite")
    k = len(names)
    equal = np.ones(k) / k
    objective = lambda w: float(w @ h @ w - 2 * f @ w + constant)
    jacobian = lambda w: 2 * h @ w - 2 * f
    result = minimize(objective, equal, jac=jacobian, bounds=[(0., 1.)] * k,
        constraints=[dict(type="eq", fun=lambda w: w.sum() - 1., jac=lambda w: np.ones(k))],
        method="SLSQP", options=dict(ftol=1e-13, maxiter=2000))
    if not result.success or not np.isfinite(result.x).all() or result.x.min() < -1e-10 or abs(result.x.sum() - 1.) > 1e-9:
        raise RuntimeError(f"Invalid constrained solution: {result.message}")
    weights = np.maximum(result.x, 0.)
    weights /= weights.sum()
    gradient = jacobian(weights)
    active = weights > 1e-7
    multiplier = gradient[active].mean()
    violation = max(float(np.max(np.abs(gradient[active] - multiplier))),
                    max(0., float(np.max(multiplier - gradient[~active]))) if (~active).any() else 0.)
    if violation > 5e-6:
        raise AssertionError(f"KKT residual too large: {violation}")
    reference, subsets = None, 0
    for width in range(1, k + 1):
        for support in combinations(range(k), width):
            take_support = np.array(support)
            system = np.zeros((width + 1, width + 1))
            system[:width, :width] = h[np.ix_(take_support, take_support)]
            system[-1, :width] = 1.
            system[:width, -1] = 1.
            rhs = np.r_[f[take_support], 1.]
            solution = np.linalg.lstsq(system, rhs, rcond=None)[0]
            subsets += 1
            if np.max(np.abs(system @ solution - rhs)) > 1e-8 or solution[:-1].min() < -1e-10:
                continue
            w = np.zeros(k)
            w[take_support] = np.maximum(solution[:-1], 0.)
            w /= w.sum()
            value = objective(w)
            if reference is None or value < reference[0]:
                reference = value, w
    if reference is None or abs(reference[0] - objective(weights)) > 1e-8:
        raise AssertionError("Independent active-set solution disagrees")
    direct = float(np.dot((x @ weights - y)**2, row_weight))
    if abs(direct - objective(weights)) > 1e-10 or direct > objective(equal) + 1e-10:
        raise AssertionError("Fitted direct risk is inconsistent or above equal averaging")
    return dict(names=list(names), weights=weights.tolist(), equal_risk=objective(equal), fitted_risk=direct,
        basin_counts=counts.tolist(), n=int(take.sum()), scale_source="original frozen per-basin/lead training scale",
        solver_iterations=int(result.nit), minimum_eigenvalue=float(eigenvalues.min()),
        kkt_maximum_violation=violation, independent_active_sets=subsets,
        independent_optimum_difference=float(abs(reference[0] - objective(weights))),
        direct_quadratic_difference=float(abs(direct - objective(weights))))


def compose(predictions, choice):
    output = {}
    for name, names in POOLS.items():
        values = np.stack([predictions[key] for key in names], axis=2)
        weights = np.array([choice[name][j]["weights"] for j in range(2)])
        output[f"equal_{name}"] = values.mean(2)
        output[f"weighted_{name}"] = (values * weights[None]).sum(2)
    return output


def run():
    plan = read_json(LOCK)
    verify_records(plan["sources"], WORK)
    if plan["pools"] != {k: list(v) for k, v in POOLS.items()}:
        raise ValueError("Fixed member pools changed")
    OUT.mkdir(parents=True, exist_ok=False)
    monitor = ResourceGuard(seconds=900, max_rss_gib=1.5, min_available_gib=2)
    started = time.monotonic()
    try:
        sites = read_json(OLD / "inputs/mature-training/manifest.json")["sites"]
        ds, predictions, valid = inv.load("selection")
        choice = {name: [solve(ds, predictions, members, valid, j, len(sites)) for j in range(2)] for name, members in POOLS.items()}
        write_json(OUT / "choice-lock.json", dict(created_utc=timestamp(), choice=choice, plan_sha256=sha256(LOCK),
            fitted_only_saved_2008=True, mature_through="2009-01-02", not_nested_time_crossfitting=True))
        selection_points = compose(predictions, choice)
        save_npz(OUT / "selection-points.npz", **selection_points, **{key: ds[key] for key in inv.IDENTITY})
        del ds, predictions, selection_points, valid
        ds, predictions, valid = inv.load("development")
        extra = read_json(inv.OUT / "choice-lock.json")
        expanded = inv.expand(predictions, extra["weights"])
        expanded["selected_extended_ordinary"] = np.column_stack([expanded[extra["extended_ordinary"][j]][:, j] for j in range(2)])
        values = {name: expanded[name] for name in REFERENCE_NAMES}
        values.update(compose(predictions, choice))
        del predictions, expanded
        rows, exclusions, lookup = inv.statistics.score_predictions(ds, values, sites, valid, monitor)
        absolute = inv.absolute_scores(rows)
        pairs = [(f"weighted_{name}", f"equal_{name}") for name in POOLS]
        for name in POOLS:
            pairs += [(f"weighted_{name}", "P_C+C_tree"), (f"weighted_{name}", "selected_extended_ordinary")]
        for scope in ("broad", "thin"):
            pairs += [(f"weighted_{scope}_C", f"weighted_{scope}_{key}") for key in ("O", "R", "Z")]
        pairs += [("weighted_broad_C", "B"), ("weighted_broad_O", "B"), ("weighted_thin_C", "weighted_broad_C")]
        comparisons = [compare(a, b, lookup, sites, period, lead) for a, b in pairs
                       for period in inv.statistics.PERIODS for lead in (1, 7)]
        prior = read_json(inv.OUT / "summary.json")
        errors = []
        for name in REFERENCE_NAMES:
            for lead in (1, 7):
                for key, value in absolute[name][str(lead)].items():
                    if key in prior["absolute"][name][str(lead)]:
                        errors.append(abs(value - prior["absolute"][name][str(lead)][key]))
        if max(errors) > 2e-12:
            raise AssertionError("An original reference metric changed")
        sse = {name: np.column_stack([np.bincount(ds["site_index"][valid[:, j]],
                weights=(value[valid[:, j], j] - ds["y"][valid[:, j], j])**2, minlength=len(sites)) for j in range(2)])
               for name, value in values.items()}
        maximum = 0.
        for row in comparisons:
            if row["period"] != "all":
                continue
            j = (1, 7).index(row["lead"])
            direct = np.exp(.5 * np.mean(np.log(sse[row["numerator"]][:, j]) - np.log(sse[row["denominator"]][:, j])))
            maximum = max(maximum, abs(float(direct) - row["geometric_rmse_ratio"]))
        if maximum > 2e-12:
            raise AssertionError("Independent SSE comparison changed")
        save_npz(OUT / "development-points.npz", **{k: v for k, v in values.items() if k not in REFERENCE_NAMES},
                 **{k: ds[k] for k in inv.IDENTITY})
        write_json(OUT / "station-scores.json", rows)
        write_json(OUT / "exclusions.json", exclusions)
        write_json(OUT / "comparisons.json", comparisons)
        summary = dict(created_utc=timestamp(), absolute=absolute, models=len(values), fixed_pools=8,
            station_scores=len(rows), comparisons=len(comparisons), original_metrics_maximum_difference=max(errors),
            independent_G_maximum_difference=maximum, maximum_kkt_violation=max(row["kkt_maximum_violation"] for group in choice.values() for row in group),
            scored_by_lead=valid.sum(0).tolist(), seconds=time.monotonic() - started, resources=monitor.check(),
            no_new_bottom_model_training=True, new_fusion_weight_fitting=True, new_bottom_model_inference=False,
            new_fitted_fusion_rule_application=True,
            new_confirmation=False, new_significance_test=False, evidence="2008 held-out fusion; already-used late development",
            conclusions_require_complete_comparators=True)
        write_json(OUT / "summary.json", summary)
        verify_records(plan["sources"], WORK)
        write_json(OUT / "manifest.json", dict(created_utc=timestamp(), sources=plan["sources"],
            plan=source_record(LOCK, WORK), outputs=[source_record(p, WORK) for p in sorted(OUT.iterdir()) if p.is_file()]))
        print(dict(completed=True, seconds=summary["seconds"], original_metrics_max_difference=max(errors),
                   kkt_max_violation=summary["maximum_kkt_violation"], resources=summary["resources"]), flush=True)
    except BaseException as exc:
        write_json(OUT / "failure.json", dict(created_utc=timestamp(), error=repr(exc), preserved_outputs=True))
        raise
    finally:
        monitor.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {"prepare": prepare, "run": run}[args.action]()
