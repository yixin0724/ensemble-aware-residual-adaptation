"""Fit four declared simplex controls to saved early forecasts, then evaluate.

No neural model or feature tensor is loaded. F and S are separate, prespecified
controls on the same unadapted C/FiLM/CMAL pool. Later results were inspected in
the principal study: this is an additional sensitivity, not new confirmation.
"""
import argparse
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import hashlib
import json
import platform
import resource
import sys
import time

import numpy as np
import scipy
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from runoff_response.prepared_point_program import mature_score_mask
from runoff_response.zero_safe_basin_score import joint_basin_score

IDENTITY = ("issue", "target_date", "site_index")
DATA_KEYS = (*IDENTITY, "y", "scale", "input_available", "observation_valid", "maturity")
POOLS = {"F": ("N_C_F", "N_FiLM_F", "N_CMAL_F"),
         "S": ("N_C", "N_FiLM", "N_CMAL")}
EQUAL = {"F": "C_FiLM_CMAL_F", "S": "C_FiLM_CMAL"}
REFERENCES = ("BR_C_full_F", "BR_C_full_S", "BR_C_bias_F", "BR_C_bias_S",
              "BR_C_isolated_matched_F", "BR_C_isolated_matched_S", "selected_strong_ordinary")
PRED_KEYS = tuple(dict.fromkeys((*POOLS["F"], *POOLS["S"], *EQUAL.values(), *REFERENCES)))


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def record(path, root):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return dict(path=str(path.relative_to(root)), bytes=path.stat().st_size, sha256=digest.hexdigest())


def checked(root, item):
    path = (root / item["path"]).resolve()
    if not path.is_relative_to(root) or record(path, root) != item:
        raise ValueError("A declared source changed or escaped its root: " + str(path))
    return path


def limits(start):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = rss if sys.platform == "darwin" else rss * 1024
    if time.monotonic() - start > 600 or rss_bytes > 1.5 * 1024**3:
        raise RuntimeError("The bounded sensitivity exceeded its time or RSS limit")
    return dict(seconds=time.monotonic() - start, peak_rss_bytes=rss_bytes)


def prepare(root, study, out, protocol):
    mixed = read(study / "programme/configuration/mixed.json")
    ready_path = study / "programme/background/early-ready.json"
    ready = read(ready_path)
    nodes = {x["name"]: x for x in ready["program_lock"]["program"]["nodes"]}
    families = ("conditional_C", "entity_film_huber", "ref_cmal")
    family_reports = {}
    for family in families:
        p = study / "programme/neural/selection" / family / "report.json"
        d = read(p)
        if d["status"] != "completed" or d["later_values_loaded"]:
            raise ValueError("Base family was not selected using early forecasts")
        family_reports[family] = dict(source=record(p, root), state_rule=d["state_rule"],
                                      feedback_recipe=d["feedback_recipe"])
    for state, names in POOLS.items():
        for name, family in zip(names, families, strict=True):
            expected = dict(name=name, op="mean", inputs=[f"{family}_s{seed}_{state}" for seed in mixed["seeds"]])
            if nodes[name] != expected:
                raise ValueError("Pool is not the saved unadapted family mean")
        if nodes[EQUAL[state]] != dict(name=EQUAL[state], op="mean", inputs=list(names)):
            raise ValueError("Saved equal-pool composition differs")
    phases = {}
    sites = None
    for phase, bundle_name in (("selection", "early-bundle"), ("development", "later-bundle")):
        bundle_path = study / "inputs" / (bundle_name + ".json")
        bundle = read(bundle_path)
        if sites is None:
            sites = bundle["sites"]
        if len(sites) != 60 or bundle["sites"] != sites:
            raise ValueError("The declared current cohort changed")
        entry = bundle["grids"][phase]
        manifest_path = root / entry["directory"] / "manifest.json"
        manifest_record = record(manifest_path, root)
        if manifest_record["sha256"] != entry["manifest_sha256"]:
            raise ValueError("Grid manifest changed")
        manifest = read(manifest_path)
        if manifest["sites"] != sites or not manifest["independent_issuance"]:
            raise ValueError("Grid cohort/issuance does not match")
        if phase == "selection":
            prediction = ready["selection_points"]
            report = ready_path
            calendar = mixed["selection_calendar"]
        else:
            report = study / "programme/background/evaluation/report.json"
            late_report = read(report)
            prediction = late_report["prediction"]
            calendar = mixed["evaluation_calendar"]
        # Hashing these archives does not decode their prediction/target values.
        for item in (manifest["data"], prediction):
            checked(root, item)
        phases[phase] = dict(bundle=record(bundle_path, root), grid_manifest=manifest_record,
            grid=manifest["data"], predictions=prediction, parent_report=record(report, root),
            issue_calendar=entry, score_calendar=calendar)
    dependencies = [Path(__file__).resolve(), protocol.resolve(),
        CODE / "research/constrained_fusion_v1.py",
        CODE / "src/runoff_response/prepared_point_program.py",
        CODE / "src/runoff_response/zero_safe_basin_score.py",
        study / "programme/configuration/mixed.json"]
    plan = dict(format="same_pool_weighting_sensitivity_v1", created_utc=now(),
        role="post_study_development_sensitivity", all_later_values_previously_read=True,
        new_independent_confirmation=False, new_base_training=False,
        phases=phases, sites=sites, family_reports=family_reports,
        pools=POOLS, equal_names=EQUAL, references=REFERENCES,
        minimum_per_basin=mixed["minimum_per_basin"],
        weight_rule="global per lead; nonnegative; sum one; no intercept; separate F and S fits",
        fit_criterion="fixed_history_scale_macro_mse_v1",
        early_predictions="2008 held-out; base and feedback selection reuse this year; not nested OOF",
        later_metrics=late_report["metrics"],
        sources=[record(p, root) for p in dependencies],
        maximum_seconds_per_action=600, maximum_rss_gib=1.5, numerical_threads=2)
    write(out / "protocol-lock.json", plan)
    return dict(status="prepared", phases=list(phases), sites=len(sites), later_values_decoded=False)


def load_phase(root, plan, phase):
    entry = plan["phases"][phase]
    for key in ("bundle", "grid_manifest", "parent_report"):
        checked(root, entry[key])
    with np.load(checked(root, entry["grid"]), allow_pickle=False) as archive:
        data = {key: archive[key] for key in DATA_KEYS}
    with np.load(checked(root, entry["predictions"]), allow_pickle=False) as archive:
        for key in IDENTITY:
            np.testing.assert_array_equal(data[key], archive[key], strict=True)
        predictions = {key: archive[key] for key in PRED_KEYS}
    bounds = entry["issue_calendar"]
    if data["issue"].min() < np.datetime64(bounds["issue_start"]) or data["issue"].max() >= np.datetime64(bounds["issue_stop"]):
        raise ValueError("Grid issues exceed the declared phase")
    if not np.array_equal(np.unique(data["site_index"]), np.arange(len(plan["sites"]))):
        raise ValueError("Missing or reordered basin indices")
    valid = mature_score_mask(data, data["input_available"], **entry["score_calendar"])
    for state, names in POOLS.items():
        equal = np.mean(np.stack([predictions[name] for name in names]), axis=0)
        np.testing.assert_array_equal(equal, predictions[EQUAL[state]], strict=True)
    for point in predictions.values():
        if not np.isfinite(point[data["input_available"]]).all() or (point[data["input_available"]] < 0).any():
            raise ValueError("A saved forecast is invalid on issued support")
    return data, predictions, valid


def solve(data, predictions, names, valid, j, nsites, minimum):
    take = valid[:, j]
    basin, y, scale = data["site_index"][take], data["y"][take, j], data["scale"][take, j]
    x = np.column_stack([predictions[name][take, j] for name in names])
    counts = np.bincount(basin, minlength=nsites)
    if (counts < minimum).any():
        raise ValueError("Insufficient basin support")
    row_weight = 1. / (nsites * counts[basin] * scale**2)
    h = x.T @ (x * row_weight[:, None])
    f = x.T @ (y * row_weight)
    constant = float(y @ (y * row_weight))
    eig = np.linalg.eigvalsh(h)
    if eig.min() < -1e-10 * max(1., eig.max()):
        raise AssertionError("Squared-risk Hessian is not positive semidefinite")
    k = len(names)
    equal = np.ones(k) / k
    objective = lambda w: float(w @ h @ w - 2 * f @ w + constant)
    gradient = lambda w: 2 * h @ w - 2 * f
    result = minimize(objective, equal, jac=gradient, bounds=[(0., 1.)] * k,
        constraints=[dict(type="eq", fun=lambda w: w.sum() - 1., jac=lambda w: np.ones(k))],
        method="SLSQP", options=dict(ftol=1e-13, maxiter=2000))
    if not result.success or not np.isfinite(result.x).all() or result.x.min() < -1e-10 or abs(result.x.sum()-1.) > 1e-9:
        raise RuntimeError("Invalid simplex solution: " + str(result.message))
    weights = np.maximum(result.x, 0.); weights /= weights.sum()
    g = gradient(weights); active = weights > 1e-7; multiplier = g[active].mean()
    kkt = max(float(np.max(np.abs(g[active]-multiplier))),
        max(0., float(np.max(multiplier-g[~active]))) if (~active).any() else 0.)
    if kkt > 5e-6:
        raise AssertionError("KKT check failed")
    optimum, faces = None, 0
    for width in range(1, k+1):
        for support in combinations(range(k), width):
            indices = np.asarray(support)
            matrix = np.zeros((width+1, width+1)); matrix[:width, :width] = h[np.ix_(indices, indices)]
            matrix[-1, :width] = 1.; matrix[:width, -1] = 1.
            rhs = np.r_[f[indices], 1.]
            solution = np.linalg.lstsq(matrix, rhs, rcond=None)[0]; faces += 1
            if np.max(np.abs(matrix @ solution - rhs)) > 1e-8 or solution[:-1].min() < -1e-10:
                continue
            candidate = np.zeros(k); candidate[indices] = np.maximum(solution[:-1], 0.); candidate /= candidate.sum()
            if optimum is None or objective(candidate) < optimum[0]:
                optimum = (objective(candidate), candidate)
    direct = float(np.dot((x @ weights-y)**2, row_weight))
    if optimum is None or abs(optimum[0]-objective(weights)) > 1e-8:
        raise AssertionError("Independent active-face enumeration disagrees")
    if abs(direct-objective(weights)) > 1e-10 or direct > objective(equal)+1e-10:
        raise AssertionError("Direct risk or fit-versus-equal check failed")
    return dict(lead=(1,7)[j], names=names, weights=weights.tolist(),
        fitted_risk=direct, equal_risk=objective(equal), counts=counts.tolist(),
        targets=int(take.sum()), iterations=int(result.nit), hessian=h.tolist(), linear=f.tolist(),
        constant=constant, minimum_eigenvalue=float(eig.min()), kkt_maximum_violation=kkt,
        independent_active_faces=faces, independent_weights=optimum[1].tolist(),
        independent_objective_difference=float(abs(optimum[0]-objective(weights))),
        direct_quadratic_difference=float(abs(direct-objective(weights))))


def summarize(data, point, valid, minimum):
    original = joint_basin_score(data, point, valid, minimum_per_basin=minimum)
    by_basin, by_lead = [], []
    for j, lead in enumerate((1,7)):
        rows = []
        for site in np.unique(data["site_index"]):
            take = valid[:,j] & (data["site_index"] == site)
            error = point[take,j] - data["y"][take,j]
            mse = float(np.mean(error**2)); scale = float(data["scale"][take,j][0])
            row = dict(site_index=int(site), lead=lead, targets=int(take.sum()),
                       nmse=mse/scale**2, mse=mse, mae=float(np.mean(np.abs(error))))
            rows.append(row); by_basin.append(row)
        nmse = float(np.mean([r["nmse"] for r in rows]))
        if abs(nmse-original["by_lead"][j]) > 1e-12:
            raise AssertionError("Independent aggregation differs from study NMSE")
        by_lead.append(dict(lead=lead, macro_nmse=original["by_lead"][j],
            macro_mse=float(np.mean([r["mse"] for r in rows])),
            macro_mae=float(np.mean([r["mae"] for r in rows])),
            targets=sum(r["targets"] for r in rows), basins=len(rows)))
    return dict(joint_nmse=original["joint"], by_lead=by_lead, by_basin=by_basin)


def compose(points, choices):
    output = {}
    for state, names in POOLS.items():
        stack = np.stack([points[name] for name in names], axis=2)
        weights = np.asarray([row["weights"] for row in choices[state]])
        output["weighted_"+state] = (stack*weights[None]).sum(axis=2)
        output["equal_"+state] = points[EQUAL[state]]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--action", choices=("prepare", "fit", "evaluate"), required=True)
    args = parser.parse_args(); root = args.source_root.resolve()
    study, out, protocol = [(root / p).resolve() for p in (args.study, args.output, args.protocol)]
    if not all(p.is_relative_to(root) for p in (study, out, protocol)):
        raise ValueError("All inputs and outputs must remain inside the declared root")
    start = time.monotonic()
    with threadpool_limits(limits=2):
        if args.action == "prepare":
            result = prepare(root, study, out, protocol)
        else:
            lock = out / "protocol-lock.json"; plan = read(lock)
            for item in plan["sources"]:
                checked(root, item)
            if plan["pools"] != {k:list(v) for k,v in POOLS.items()}:
                raise ValueError("Declared pools changed")
            if args.action == "fit":
                data, points, valid = load_phase(root, plan, "selection")
                choices = {state:[solve(data, points, names, valid, j, len(plan["sites"]), plan["minimum_per_basin"])
                                  for j in range(2)] for state,names in POOLS.items()}
                metrics = {name:summarize(data, point, valid, plan["minimum_per_basin"])
                           for name,point in compose(points, choices).items()}
                for state in POOLS:
                    for j in range(2):
                        if abs(metrics["weighted_"+state]["by_lead"][j]["macro_nmse"]-choices[state][j]["fitted_risk"]) > 1e-10:
                            raise AssertionError("Fitted weights do not optimize the declared study metric")
                result = dict(status="frozen", created_utc=now(), protocol=record(lock,root),
                    choices=choices, early_metrics=metrics, later_values_decoded_by_this_fit=False,
                    environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                     numerical_threads=2), resources=limits(start))
                write(out / "weights-frozen.json", result)
            else:
                frozen_path=out/"weights-frozen.json"; frozen=read(frozen_path)
                if frozen["status"] != "frozen" or frozen["protocol"] != record(lock,root):
                    raise ValueError("Freeze early weights before evaluating")
                frozen_record = record(frozen_path,root)
                data, points, valid = load_phase(root, plan, "development")
                composed = compose(points, frozen["choices"])
                all_points = dict(composed, **{name:points[name] for name in REFERENCES})
                metrics = {name:summarize(data, point, valid, plan["minimum_per_basin"])
                           for name,point in all_points.items()}
                saved = read(checked(root,plan["later_metrics"]))
                checks = []
                for name, original_name in {**{f"equal_{s}":n for s,n in EQUAL.items()}, **{n:n for n in REFERENCES}}.items():
                    for j in range(2):
                        for key in ("macro_nmse","macro_mse","macro_mae","targets","basins"):
                            delta = abs(metrics[name]["by_lead"][j][key]-saved[original_name]["by_lead"][j][key])
                            if delta > 1e-12:
                                raise AssertionError((name,j,key,delta))
                            checks.append(dict(model=name,lead=(1,7)[j],field=key,difference=delta))
                effects=[]
                for state in POOLS:
                    main_name="BR_C_full_"+state
                    for reference in ("equal_"+state,"weighted_"+state):
                        for j,lead in enumerate((1,7)):
                            a,b=metrics[main_name]["by_lead"][j],metrics[reference]["by_lead"][j]
                            wins=sum(x["nmse"] < y["nmse"] for x,y in zip(metrics[main_name]["by_basin"],metrics[reference]["by_basin"],strict=True) if x["lead"]==lead)
                            effects.append(dict(main=main_name,reference=reference,state=state,lead=lead,
                                improvement_pct={k:100*(1-a[k]/b[k]) for k in ("macro_nmse","macro_mse","macro_mae")},
                                nmse_difference=a["macro_nmse"]-b["macro_nmse"],basins_improved=wins))
                file=out/"later-weighted-predictions.npz"
                if file.exists():
                    raise FileExistsError(file)
                np.savez_compressed(file, **composed, **{k:data[k] for k in IDENTITY})
                if record(frozen_path,root) != frozen_record:
                    raise AssertionError("Weights changed during later evaluation")
                result=dict(status="completed",created_utc=now(),role=plan["role"],
                    new_independent_confirmation=False,new_base_training=False,protocol=record(lock,root),
                    frozen_weights=frozen_record,metrics=metrics,main_effects=effects,
                    original_metric_checks=checks,original_equal_predictions_exact=True,
                    predictions=record(file,root),resources=limits(start))
                write(out/"report.json",result)
        print(json.dumps({k:v for k,v in result.items() if k in ("status","resources","phases","sites","main_effects")},indent=2))


if __name__ == "__main__":
    main()
