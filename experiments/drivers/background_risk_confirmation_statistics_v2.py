"""Full-cohort statistics and spatial/year sensitivities for background risk.

The metric and resampling kernels are inherited. This entry binds them to the
new explicit cohort and four primary differences. Used-data rehearsals remain
software checks regardless of their numerical results.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from runoff_response.execution import ExecutionBudget, ExecutionGuard, set_threads
from runoff_response.io import load_npz, read_json, save_npz, source_record, timestamp, verify_records, write_json
from runoff_response.prepared_input_bundle import PreparedInputBundle
from runoff_response.prepared_point_program import mature_score_mask
from runoff_response.retained_fusion_inputs import local_path
from runoff_response.zero_safe_basin_score import CRITERION
from background_risk_confirmation_study_v2 import BackgroundRiskStudy
from background_risk_confirmation_program_v3 import leaf_dependencies
from zero_safe_confirmation_statistics_v1 import (PERIODS, aggregate, basin_scales, bootstrap,
                                                 compare, improvement, score_predictions)

STATISTICAL_CONTRACT = dict(
    primary_comparisons=[
        ["BR_C_full_S", "selected_strong_ordinary"],
        ["BR_C_full_S", "BR_C_isolated_matched_S"],
    ],
    primary_leads=[1, 7], primary_focus=1,
    bootstrap=dict(replicates=10000, seed=20261112, block_days=90, coverage=.95, main_comparisons=4),
    criterion=CRITERION, minimum_primary_targets_per_basin_lead=20,
    years=[2009, 2010, 2011, 2012, 2013, 2014],
    year_contribution_denominator="each basin's full-period target count and fixed historical scale squared",
    spatial_sensitivity="each HUC alone, omit each HUC, omit each basin; equal basin weights",
    auxiliary_comparisons=[
        ["BR_C_full_S", "B"],
        ["BR_C_full_S", "C_FiLM_CMAL"],
        ["BR_C_full_F", "C_FiLM_CMAL_F"],
        ["BR_C_full_S", "BR_C_full_F"],
        ["BR_C_full_S", "BR_C_isolated_selected_S"],
        ["BR_C_full_S", "BR_C_rho0_matched_S"],
        ["BR_C_full_S", "BR_C_bias_S"],
        ["BR_C_full_F", "BR_C_isolated_matched_F"],
        ["BR_C_full_F", "BR_C_bias_F"],
    ],
)


def full_basin_errors(ds, predictions, valid, sites, minimum=20):
    """Independent direct SSE/absolute-error totals on complete declared support."""
    scales, count = basin_scales(ds, len(sites)), np.zeros((len(sites), 2), dtype=np.int64)
    result = {name: {} for name in predictions}
    for j, lead in enumerate((1, 7)):
        take = valid[:, j]
        index = ds["site_index"][take]
        count[:, j] = np.bincount(index, minlength=len(sites))
        if (count[:, j] < minimum).any():
            raise ValueError("A declared basin/lead lacks full primary support; do not silently drop it")
        for name, prediction in predictions.items():
            if prediction.shape != valid.shape:
                raise ValueError("A complete forecast has a different target shape")
            values = prediction[take, j]
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("Invalid complete forecast on scored targets")
            errors = values - ds["y"][take, j]
            sse = np.bincount(index, weights=errors * errors, minlength=len(sites))
            absolute = np.bincount(index, weights=np.abs(errors), minlength=len(sites))
            signed = np.bincount(index, weights=errors, minlength=len(sites))
            result[name][lead] = dict(nmse=sse / count[:, j] / scales[:, j]**2,
                mse=sse / count[:, j], mae=absolute / count[:, j], bias=signed / count[:, j])
    return result, count, scales


def spatial_sensitivities(values, sites, hucs, pairs):
    if len(hucs) != len(sites) or len(set(hucs)) < 2 or len(set(sites)) != len(sites):
        raise ValueError("Declare ordered distinct basins and at least two HUC groups")
    groups = sorted(set(hucs))
    hucs = np.asarray(hucs)
    rows = []
    selections = [("huc", group, np.flatnonzero(hucs == group)) for group in groups]
    selections += [("omit_huc", group, np.flatnonzero(hucs != group)) for group in groups]
    selections += [("omit_basin", site, np.flatnonzero(np.arange(len(sites)) != i)) for i, site in enumerate(sites)]
    for first, second in pairs:
        for lead in (1, 7):
            for kind, value, indices in selections:
                a, b = values[first][lead], values[second][lead]
                row = dict(numerator=first, denominator=second, lead=lead,
                    sensitivity=kind, value=value, basins=len(indices), retained_sites=[sites[i] for i in indices])
                for metric in ("nmse", "mse", "mae"):
                    left, right = float(a[metric][indices].mean()), float(b[metric][indices].mean())
                    row["macro_" + metric + "_difference"] = left - right
                    row["macro_" + metric + "_improvement_percent"] = improvement(left, right)
                rows.append(row)
    return rows


def year_contributions(ds, predictions, valid, sites, pairs, counts, scales, years):
    """Keep full-period denominators, including zero contribution in empty years."""
    rows, checks = [], []
    for first, second in pairs:
        for j, lead in enumerate((1, 7)):
            take = valid[:, j]
            index = ds["site_index"][take]
            dates = ds["target_date"][take, j].astype("datetime64[Y]").astype(int) + 1970
            if not set(dates.tolist()) <= set(years):
                raise ValueError("Scored targets extend outside the declared contribution years")
            errors = {name: (predictions[name][take, j] - ds["y"][take, j]) for name in (first, second)}
            full = {}
            for name in (first, second):
                sse = np.bincount(index, weights=errors[name]**2, minlength=len(sites))
                full[name] = sse / counts[:, j] / scales[:, j]**2
            year_values = {name: [] for name in (first, second)}
            for year in years:
                select = dates == year
                support = np.bincount(index[select], minlength=len(sites))
                contributions = {}
                for name in (first, second):
                    sse = np.bincount(index[select], weights=errors[name][select]**2, minlength=len(sites))
                    contributions[name] = sse / counts[:, j] / scales[:, j]**2
                    year_values[name].append(contributions[name])
                rows.append(dict(numerator=first, denominator=second, lead=lead, year=year,
                    numerator_nmse_contribution=float(contributions[first].mean()),
                    denominator_nmse_contribution=float(contributions[second].mean()),
                    macro_nmse_difference_contribution=float((contributions[first]-contributions[second]).mean()),
                    valid_targets_by_basin=support.tolist(), all_declared_basins=len(sites),
                    no_target_basins=int((support == 0).sum()),
                    definition=STATISTICAL_CONTRACT["year_contribution_denominator"]))
            for name in (first, second):
                summed = np.sum(np.stack(year_values[name]), axis=0)
                np.testing.assert_allclose(summed, full[name], rtol=2e-12, atol=2e-12)
                checks.append(dict(model=name, lead=lead, full_macro_nmse=float(full[name].mean()),
                    years_sum_macro_nmse=float(summed.mean()),
                    maximum_basin_absolute_difference=float(np.max(np.abs(summed-full[name])))))
    return rows, checks


def analyze(root, configuration, later_bundle, metadata_path, output, *, rehearsal_replicates=None):
    root = Path(root).resolve()
    study = BackgroundRiskStudy(root, configuration, progress=None)
    role = study.role
    if role == "reserved_basin_confirmation":
        if rehearsal_replicates is not None or study.design.get("statistics") != STATISTICAL_CONTRACT:
            raise ValueError("A real confirmation must use the complete pre-frozen statistical contract")
        for path in (Path(__file__), CODE / "research/zero_safe_confirmation_statistics_v1.py",
                     CODE / "research/stable_confirmation_statistics_v1.py", local_path(root, metadata_path)):
            if source_record(path, root) not in study.plan["sources"]:
                raise ValueError("Bind the statistical implementation and ordered HUC metadata before confirmation")
    elif rehearsal_replicates is None or type(rehearsal_replicates) is not int or not 2 <= rehearsal_replicates <= 128:
        raise ValueError("A wiring analysis needs an explicit small replicate count and remains non-scientific")
    spec = study.plan["programme"]
    if (spec["primary_comparisons"] != STATISTICAL_CONTRACT["primary_comparisons"]
            or spec["simultaneous_primary_comparisons"] != 4):
        raise ValueError("The final graph no longer implements the four declared primary differences")
    ready = study.require_later(later_bundle)
    final = study._read(study.out / "evaluation/report.json")
    if final.get("independent_confirmation") != (role == "reserved_basin_confirmation"):
        raise ValueError("Evaluation and statistics must retain the same evidence role")
    metadata_path = local_path(root, metadata_path)
    metadata = read_json(metadata_path)
    if metadata.get("sites") != study.sites or len(metadata.get("hucs", [])) != len(study.sites):
        raise ValueError("HUC metadata must retain exactly the evaluated basin order")
    if any(not isinstance(h, str) or len(h) != 2 or not h.isdigit() for h in metadata["hucs"]):
        raise ValueError("Use declared two-digit HUC labels")
    dependencies = leaf_dependencies(ready["program_lock"]["program"])
    if any(n.startswith(("conditional_C_s", "C_tree|", "BR_C_")) for n in dependencies["selected_strong_ordinary"]):
        raise ValueError("The selected ordinary reference depends on a C component")
    output = local_path(root, output)
    if output == root or output.is_relative_to(CODE) or output.exists():
        raise ValueError("Use a new result directory inside the declared workspace")
    output.mkdir(parents=True)
    budget = ExecutionBudget(threads=1, inter_op_threads=1, planning_seconds=900,
        training_seconds=1080, job_seconds=1200, max_rss_gib=2.75, min_available_gib=2.5, min_disk_gib=20)
    set_threads(budget)
    guard, start = ExecutionGuard(budget, root), time.monotonic()
    try:
        with threadpool_limits(limits=1):
            bundle = PreparedInputBundle(root, local_path(root, later_bundle))
            ds, _, issued, _ = bundle.grid("development")
            predictions = load_npz(root / final["prediction"]["path"])
            for key in ("issue", "target_date", "site_index"):
                np.testing.assert_array_equal(predictions.pop(key), ds[key], strict=True)
            if set(predictions) != set(spec["report_outputs"]) | set(spec["menus"]):
                raise ValueError("All declared forecasts must be reported exactly once")
            valid = mature_score_mask(ds, issued, **study.config["evaluation_calendar"])
            raw, counts, scales = full_basin_errors(ds, predictions, valid, study.sites)
            rows, exclusions, lookup = score_predictions(ds, predictions, study.sites, valid, guard)
            summaries = aggregate(rows)
            lookup_summary = {(r["model"], r["lead"], r["period"]): r for r in summaries}
            runtime = read_json(root / final["metrics"]["path"])
            checks = []
            for name in predictions:
                if runtime[name]["criterion"] != CRITERION:
                    raise ValueError("A runtime report uses another scoring metric")
                for j, lead in enumerate((1, 7)):
                    summary, observed = lookup_summary[name, lead, "all"], runtime[name]["by_lead"][j]
                    if summary["basins"] != len(study.sites) or observed["basins"] != len(study.sites):
                        raise ValueError("A primary summary silently excluded an effective basin")
                    for key, summary_key in (("nmse", "macro_nmse"), ("mse", "macro_mse"), ("mae", "mean_basin_mae")):
                        direct = float(raw[name][lead][key].mean())
                        a, b = summary[summary_key], observed["macro_"+key]
                        np.testing.assert_allclose([a, b], direct, rtol=2e-12, atol=2e-12)
                        checks.append(dict(model=name, lead=lead, metric=key,
                            maximum_absolute_difference=max(abs(a-direct), abs(b-direct))))
            pairs = STATISTICAL_CONTRACT["primary_comparisons"] + STATISTICAL_CONTRACT["auxiliary_comparisons"]
            comparisons = []
            for first, second in pairs:
                for period in PERIODS:
                    for lead in (1, 7):
                        row = compare(first, second, lookup, study.sites, period, lead)
                        if row["basins"]:
                            a, b = lookup_summary[first, lead, period], lookup_summary[second, lead, period]
                            if a["basins"] != b["basins"] or a["targets"] != b["targets"]:
                                raise ValueError("A comparison changed its support across methods")
                            for key in ("macro_mse", "sample_weighted_mse", "mean_basin_mae", "mean_basin_rmse"):
                                row[key+"_improvement_percent"] = improvement(a[key], b[key])
                        comparisons.append(row)
            main_pairs = STATISTICAL_CONTRACT["primary_comparisons"]
            sensitivity = spatial_sensitivities(raw, study.sites, metadata["hucs"], main_pairs)
            contributions, year_checks = year_contributions(ds, predictions, valid, study.sites,
                main_pairs, counts, scales, STATISTICAL_CONTRACT["years"])
            settings = dict(STATISTICAL_CONTRACT["bootstrap"])
            if rehearsal_replicates is not None:
                settings["replicates"] = rehearsal_replicates
            draws, uncertainty = bootstrap(ds, predictions, main_pairs, metadata["hucs"], valid,
                **settings, guard=guard)
            for name, value in (("basin-scores", rows), ("slice-exclusions", exclusions),
                ("system-summary", summaries), ("comparisons", comparisons), ("independent-sse", checks),
                ("spatial-sensitivities", sensitivity), ("year-contributions", contributions),
                ("year-recombination-check", year_checks), ("uncertainty", uncertainty)):
                write_json(output / (name+".json"), value)
            save_npz(output / "bootstrap-draws.npz", nmse_differences=draws)
            sources = [source_record(path, root) for path in (Path(__file__),
                CODE / "research/zero_safe_confirmation_statistics_v1.py",
                CODE / "research/stable_confirmation_statistics_v1.py", study.config_path,
                study.out / "evaluation/report.json", study.out / "early-ready.json", metadata_path,
                local_path(root, later_bundle))]
            sources += [final["prediction"], final["metrics"]]
            verify_records(sources, root)
            value = dict(status="completed", created_utc=timestamp(), role=role,
                independent_confirmation=role=="reserved_basin_confirmation", criterion=CRITERION,
                scientific_statistics_contract=STATISTICAL_CONTRACT, actual_bootstrap=settings,
                sites=study.sites, hucs=metadata["hucs"], huc_count=len(set(metadata["hucs"])),
                rows=len(ds["issue"]), scored_targets=valid.sum(axis=0).tolist(), systems=len(predictions),
                comparisons=len(comparisons), primary_differences=4,
                independent_scalars=len(checks), maximum_absolute_metric_difference=max(r["maximum_absolute_difference"] for r in checks),
                all_effective_basins_retained=True, selection_changed=False,
                seconds=time.monotonic()-start, resources=guard.check(), sources=sources,
                outputs=[source_record(p, root) for p in sorted(output.iterdir()) if p.is_file()],
                limitations=["Intervals condition on saved forecasts and do not retrain models",
                    "HUC count and regional consistency constrain spatial interpretation",
                    "Year contributions use full-period denominators; annual means have separate slice names",
                    "Used-data wiring is never independent evidence"])
            write_json(output / "report.json", value)
            return value
    except BaseException as exc:
        write_json(output / "failure.json", dict(created_utc=timestamp(), error=repr(exc), partial_outputs_preserved=True))
        raise
    finally:
        guard.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source-root", "configuration", "later-bundle", "basins", "output"):
        parser.add_argument("--"+key, required=True)
    parser.add_argument("--rehearsal-replicates", type=int)
    args = parser.parse_args()
    value = analyze(args.source_root, args.configuration, args.later_bundle, args.basins, args.output,
        rehearsal_replicates=args.rehearsal_replicates)
    print(dict(status=value["status"], role=value["role"], systems=value["systems"],
               independent_scalars=value["independent_scalars"], seconds=value["seconds"]), flush=True)


if __name__ == "__main__":
    main()
