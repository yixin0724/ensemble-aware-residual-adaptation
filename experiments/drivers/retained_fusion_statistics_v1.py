"""Explicit-root statistics for a completed new reproduction, not a new study."""
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

import numpy as np
from threadpoolctl import threadpool_limits
from runoff_response.execution import ExecutionBudget, ExecutionGuard, set_threads
from runoff_response.io import load_npz, read_json, save_npz, source_record, timestamp, verify_records, write_json
from runoff_response.prepared_input_bundle import PreparedInputBundle
from runoff_response.prepared_point_program import mature_score_mask
from runoff_response.zero_safe_basin_score import CRITERION
from run_explicit_zero_safe_study import bound_study
from zero_safe_confirmation_statistics_v1 import (PERIODS, aggregate, basin_scales, bootstrap,
                                                 compare, improvement, score_predictions)


def main(source_root, relative):
    from reproduce_retained_fusion_v1 import completed, load_plan, resource_spec
    root, plan_path, plan = load_plan(source_root, relative)
    for job in plan["jobs"]:
        if job["kind"] == "analysis":
            break
        completed(root, plan, job)
    resources = resource_spec(read_json(root / plan["resources"]["path"]))
    recipe = read_json(root / plan["recipe"]["path"])
    scientific, policy = recipe["scientific"], recipe["score_policy"]
    metadata = read_json(root / plan["basins"]["path"])
    out = root / plan["output"] / "analysis"
    out.mkdir(parents=True, exist_ok=False)
    budget = ExecutionBudget.from_mapping(resources["analysis_budget"])
    set_threads(budget)
    guard, started = ExecutionGuard(budget, root), time.monotonic()
    try:
        with bound_study(root, plan["configurations"]["fusion"], plan["configurations"]["score-policy"],
                         kind="fusion", progress=None) as fusion, threadpool_limits(limits=budget.threads):
            mixed = fusion.mixed
            mixed.require_later(plan["later_bundle"])
            final = read_json(fusion.out / "evaluation/report.json")
            if final.get("status") != "completed" or final.get("configuration_sha256") != fusion.config_sha:
                raise ValueError("Complete the full fixed composition before statistical analysis")
            verify_records(final["outputs"], root)
            bundle = PreparedInputBundle(root, root / plan["later_bundle"])
            ds, _, issued, _ = bundle.grid("development")
            if bundle.sites != metadata["sites"] or len(bundle.sites) != 44:
                raise ValueError("Use all retained basins in their declared HUC order")
            saved = load_npz(fusion.out / "evaluation/points.npz")
            for key in ("issue", "target_date", "site_index"):
                np.testing.assert_array_equal(saved.pop(key), ds[key])
            expected = set(scientific["composition"]["report_outputs"]) | set(scientific["composition"]["menus"])
            if set(saved) != expected:
                raise ValueError("The complete predefined comparison scope changed")
            valid = mature_score_mask(ds, issued, **mixed.plan["evaluation_calendar"])
            sites = bundle.sites
            scales = basin_scales(ds, len(sites))
            rows, exclusions, lookup = score_predictions(ds, saved, sites, valid, guard)
            summary = aggregate(rows)
            summaries = {(r["model"], r["lead"], r["period"]): r for r in summary}
            comparisons = []
            scope = scientific["composition"]
            for first, second in scope["primary_comparisons"] + scope["auxiliary_comparisons"]:
                for period in PERIODS:
                    for lead in (1, 7):
                        row = compare(first, second, lookup, sites, period, lead)
                        if row["basins"]:
                            a, b = summaries[first, lead, period], summaries[second, lead, period]
                            if a["basins"] != b["basins"] or a["targets"] != b["targets"] or a["basins"] != row["basins"]:
                                raise ValueError("Comparison support changed")
                            row.update(macro_mse_improvement_percent=improvement(a["macro_mse"], b["macro_mse"]),
                                sample_weighted_mse_improvement_percent=improvement(a["sample_weighted_mse"], b["sample_weighted_mse"]))
                        comparisons.append(row)
            runtime_scores = read_json(fusion.out / "evaluation/scores.json")
            checks = []
            for name, prediction in saved.items():
                if runtime_scores[name].get("criterion") != CRITERION:
                    raise ValueError("An evaluation used the superseded geometric selection metric")
                for j, lead in enumerate((1, 7)):
                    keep = valid[:, j]
                    index = ds["site_index"][keep]
                    error = prediction[keep, j] - ds["y"][keep, j]
                    counts = np.bincount(index, minlength=len(sites))
                    sse = np.bincount(index, weights=error * error, minlength=len(sites))
                    if (counts < 20).any() or (sse < 0).any() or not np.isfinite(sse).all():
                        raise ValueError("Every primary basin needs valid support")
                    score = float(np.mean(sse / counts / scales[:, j] ** 2))
                    np.testing.assert_allclose(score, runtime_scores[name]["by_lead"][j], rtol=2e-12, atol=2e-12)
                    np.testing.assert_allclose(score, summaries[name, lead, "all"]["macro_nmse"], rtol=2e-12, atol=2e-12)
                    if summaries[name, lead, "all"]["basins"] != 44:
                        raise ValueError("Primary aggregation dropped a retained basin")
                    checks.append(dict(model=name, lead=lead, absolute_nmse_difference=abs(score-runtime_scores[name]["by_lead"][j])))
            settings = policy["bootstrap"]
            draws, uncertainty = bootstrap(ds, saved, scope["primary_comparisons"], metadata["hucs"], valid,
                replicates=settings["replicates"], seed=settings["seed"], block_days=settings["block_days"],
                coverage=settings["coverage"], main_comparisons=settings["simultaneous_comparisons"], guard=guard)
            for name, values in (("basin-scores", rows), ("slice-exclusions", exclusions), ("system-summary", summary),
                                 ("comparisons", comparisons), ("independent-sse", checks), ("uncertainty", uncertainty)):
                write_json(out / (name + ".json"), values)
            save_npz(out / "bootstrap-draws.npz", nmse_differences=draws)
            lines = ["# 保留方法的完整复现数表", "", "同一已用资料上的独立运行；不计为新增独立确认。正改善表示误差下降。",
                "", "| 方法 | 参照 | 提前量 | NMSE 改善 | 宏 MSE 改善 |", "| --- | --- | --- | ---: | ---: |"]
            for row in comparisons:
                if row["period"] == "all" and [row["numerator"], row["denominator"]] in scope["primary_comparisons"]:
                    def percent(value):
                        return "undefined (zero reference error)" if value is None else f"{value:.6f}%"
                    lines.append(f"| {row['numerator']} | {row['denominator']} | D+{row['lead']} | "
                        f"{percent(row['macro_nmse_improvement_percent'])} | {percent(row['macro_mse_improvement_percent'])} |")
            (out / "primary-tables.md").write_text("\n".join(lines) + "\n")
            write_json(out / "report.json", dict(created_utc=timestamp(), status="completed", criterion=CRITERION,
                role="reproduction_of_used_data; not another independent confirmation", input_configuration_sha256=plan["input_configuration"]["sha256"],
                systems=len(saved), sites=sites, hucs=len(set(metadata["hucs"])), rows=len(ds["issue"]),
                scored_targets=valid.sum(axis=0).tolist(), basin_metric_rows=len(rows), summary_rows=len(summary),
                comparisons=len(comparisons), primary_comparisons=scope["primary_comparisons"],
                independent_scalars=len(checks), maximum_score_difference=max(r["absolute_nmse_difference"] for r in checks),
                seconds=time.monotonic()-started, resources=guard.check(),
                sources=[source_record(plan_path, root), source_record(fusion.out / "evaluation/report.json", root)],
                outputs=[source_record(p, root) for p in sorted(out.iterdir()) if p.is_file()],
                limitations=["Same previously inspected 44 basins and seven HUC groups",
                    "Intervals condition on saved predictions and do not retrain models",
                    "Retrospective externally corrected weather and virtual issue conditions retained"],
                scientific_interpretation_still_requires_review=True))
    except BaseException as exc:
        write_json(out / "failure.json", dict(created_utc=timestamp(), error=repr(exc), outputs_preserved=True))
        raise
    finally:
        guard.close()
