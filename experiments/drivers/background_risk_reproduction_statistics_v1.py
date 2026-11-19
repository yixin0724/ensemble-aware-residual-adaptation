"""Recompute the entire saved study's statistics from new replay forecasts.

Metric, spatial, annual and bootstrap kernels are the original implementations.
The driver preserves every numerical operation and four-comparison contract;
only evidence-role validation and explicit resource binding differ.
"""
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
from background_risk_reproduction_study_v1 import BackgroundRiskReproductionStudy as BackgroundRiskStudy
from background_risk_confirmation_program_v3 import leaf_dependencies
from zero_safe_confirmation_statistics_v1 import (PERIODS, aggregate, basin_scales, bootstrap,
                                                 compare, improvement, score_predictions)

from background_risk_confirmation_statistics_v2 import (
    STATISTICAL_CONTRACT, full_basin_errors, spatial_sensitivities, year_contributions,
)


def analyze(root, configuration, later_bundle, metadata_path, output, *, analysis_budget=None):
    root = Path(root).resolve()
    study = BackgroundRiskStudy(root, configuration, progress=None)
    role = study.role
    if role != "reproduction_of_used_data" or study.design.get("statistics") != STATISTICAL_CONTRACT:
        raise ValueError("Reproduce the complete original statistical contract with the used-data role")
    for path in (Path(__file__), CODE / "research/background_risk_confirmation_statistics_v2.py",
                 CODE / "research/zero_safe_confirmation_statistics_v1.py",
                 CODE / "research/stable_confirmation_statistics_v1.py", local_path(root, metadata_path)):
        if source_record(path, root) not in study.plan["sources"]:
            raise ValueError("Bind the exact statistical implementation and HUC metadata before replay")
    spec = study.plan["programme"]
    if (spec["primary_comparisons"] != STATISTICAL_CONTRACT["primary_comparisons"]
            or spec["simultaneous_primary_comparisons"] != 4):
        raise ValueError("The final graph no longer implements the four declared primary differences")
    ready = study.require_later(later_bundle)
    final = study._read(study.out / "evaluation/report.json")
    if final.get("independent_confirmation") is not False:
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
    if analysis_budget is not None:
        budget = ExecutionBudget.from_mapping(analysis_budget)
    if budget.threads != 1 or budget.inter_op_threads != 1:
        raise ValueError("Retain the original serial statistics arithmetic")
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
                independent_confirmation=False, criterion=CRITERION,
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
                    "Reproduction on already evaluated basins is not new independent evidence"])
            write_json(output / "report.json", value)
            return value
    except BaseException as exc:
        write_json(output / "failure.json", dict(created_utc=timestamp(), error=repr(exc), partial_outputs_preserved=True))
        raise
    finally:
        guard.close()
