"""Configure the unchanged 60-basin programme under a new replay allocation.

Only paths, source identities, evidence role and resources are newly bound.
All model menus, numerical definitions, calendars and early gates are retained.
No prior checkpoint, chosen endpoint or confirmation execution clock is reused.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from runoff_response.execution import ExecutionBudget
from runoff_response.io import read_json, source_record, verify_records, write_json, timestamp
from runoff_response.prepared_input_bundle import PreparedInputBundle
from runoff_response.prepared_mixed_study import FORMAT as MIXED_FORMAT, member_name, validate_plan
from runoff_response.prepared_tree_study import FORMAT as TREE_FORMAT, unique_records
from runoff_response.prepared_fusion_study import FORMAT as FUSION_FORMAT
from runoff_response.retained_fusion_inputs import local_path
from runoff_response.retained_fusion_program import model_families
from runoff_response.zero_safe_basin_score import CRITERION
from background_risk_reproduction_inputs_v1 import BackgroundRiskReproductionInputs
from background_risk_reproduction_study_v1 import BackgroundRiskReproductionStudy as BackgroundRiskStudy, FORMAT as BACKGROUND_FORMAT
from background_risk_confirmation_statistics_v2 import STATISTICAL_CONTRACT
from background_risk_confirmation_jobs_v1 import build_jobs, validate_jobs
from run_background_risk_base_study_v1 import bound_study
import background_risk_confirmation_metric_v1 as metric
import background_risk_confirmation_program_v3 as programme
from background_risk_reproduction_resources_v1 import resource_spec


def configure(root, input_configuration, raw_root, resource_profile, basins, output):
    root = Path(root).resolve()
    inputs = BackgroundRiskReproductionInputs(root, input_configuration, raw_root, progress=None)
    design = inputs.design
    if (design.get("statistics") != STATISTICAL_CONTRACT
            or design.get("programme") != programme.build(design["base_scientific"]["seeds"])):
        raise ValueError("Use the complete reviewed graph and statistical design before binding data")
    profile_path, metadata_path = local_path(root, resource_profile), local_path(root, basins)
    resources, metadata = read_json(profile_path), read_json(metadata_path)
    early_path = inputs.out / "early-bundle.json"
    resource_spec(resources)
    if resources["memory_policy"] != inputs.plan["memory_policy"]:
        raise ValueError("Input and model workers must share the declared memory policy")
    verify_records(resources["sources"] + design["sources"], root)
    if metadata.get("sites") != inputs.sites or len(metadata.get("hucs", [])) != len(inputs.sites):
        raise ValueError("Retain the effective basin/HUC order in every configuration")
    for key in ("neural_budget", "tree_budget", "background_budget", "analysis_budget"):
        budget = ExecutionBudget.from_mapping(resources[key])
        if budget.job_seconds > resources["round_seconds"] or budget.min_disk_gib < 20:
            raise ValueError("Stage resources exceed the admitted round or omit disk headroom")
    actions = ("raw", "history", "early-training", "supplement", "assemble", "scales", "selection-grid", "early-bundle")
    receipts = []
    identity = inputs.identity()
    for action in actions:
        path = inputs.out / "actions" / (action+"-complete.json")
        value = read_json(path)
        if value.get("status") != "completed" or any(value.get(k) != v for k, v in identity.items()):
            raise ValueError("Complete all early input actions under the new cohort identity")
        verify_records(value["outputs"], root)
        receipts.append(source_record(path, root))
    early = PreparedInputBundle(root, early_path)
    if early.sites != inputs.sites:
        raise ValueError("Prepared values differ from the effective cohort")
    scalers_path = inputs.early / "training/scalers.json"
    scalers = read_json(scalers_path)["sequence"]
    science = design["base_scientific"]
    families = model_families(science, inputs.sites, scalers)
    output = local_path(root, output)
    if ((output / "configuration").exists() or any((output / name).exists() for name in
            ("neural", "tree", "fusion", "background")) or output.is_relative_to(CODE) or output == root):
        raise ValueError("Keep fresh model/configuration outputs outside the source tree")
    configs = {name: output / "configuration" / (name+".json") for name in
        ("mixed", "tree", "fusion", "background", "metric", "allocation")}
    roots = {kind: output / kind for kind in ("neural", "tree", "fusion", "background")}
    rel = lambda path: str(Path(path).relative_to(root))
    code_records = [source_record(path, root) for path in sorted(CODE.rglob("*.py"))
                    if "__pycache__" not in path.parts]
    sources = unique_records(design["sources"] + resources["sources"] + receipts + code_records +
        [source_record(path, root) for path in (Path(__file__), inputs.configuration, inputs.design_path,
            inputs.reservation_path, inputs.cohort_path, profile_path, metadata_path, early_path, scalers_path)])
    write_json(configs["allocation"], dict(format="nine_network_numeric_allocation_v1",
        neural_budget=resources["neural_budget"], tree_budget=resources["tree_budget"], sources=sources))
    write_json(configs["metric"], dict(format=metric.FORMAT, criterion=CRITERION, sites=inputs.sites,
        all_effective_basins_retained=True, epoch_zero_retained=True, new_epsilon_added=False,
        reservation=source_record(inputs.reservation_path, root), effective_cohort=source_record(inputs.cohort_path, root),
        sources=sources, role="reproduction_of_used_data"))
    sources = unique_records(sources + [source_record(configs[k], root) for k in ("metric", "allocation")])
    seeds = science["seeds"]
    nodes = [dict(name=f"{family}_{state}", op="mean", inputs=[member_name(family, seed, state) for seed in seeds])
             for family in families for state in ("S", "F")]
    mixed = dict(format=MIXED_FORMAT, role="declared_study", early_bundle=source_record(early_path, root),
        sources=sources, families=families, seeds=seeds, weight_decay=science["weight_decay"], subset_indices={},
        adaptations=deepcopy(science["adaptations"]), calibration=deepcopy(science["calibration"]),
        state_rules={row["id"]: row["specification"] for row in science["state_rule_definitions"]},
        selection_calendar=dict(target_start="2008-01-01", target_stop="2009-01-01", mature_through="2009-01-02"),
        evaluation_calendar=dict(target_start="2009-01-01", target_stop="2015-01-01", mature_through="2015-01-02"),
        later_calendar=dict(issue_start="2009-01-02", issue_stop="2015-01-01", observed_target_stop="2015-01-01", history_stop="2015-01-01"),
        minimum_per_basin=20, composition=dict(format="runoff_response_point_program_v1",
            inputs=[member_name(family, seed, state) for family in families for seed in seeds for state in ("S", "F")],
            nodes=nodes, outputs=[row["name"] for row in nodes]),
        menus=dict(neural_ordinary_reference=[f"{family}_S" for family in
            ("unit_huber", "ref_mse", "ref_cmal", "entity_film_huber", "tide", "forecast_lstm")]),
        refit_repeats=science["refit_repeats"], budget=resources["neural_budget"], round_seconds=resources["round_seconds"],
        external_early_gates=dict(tree=rel(roots["tree"] / "early-ready.json"),
            full_fusion=rel(roots["fusion"] / "early-ready.json"), background_adaptation=rel(roots["background"] / "early-ready.json")))
    validate_plan(mixed)
    write_json(configs["mixed"], mixed)
    write_json(configs["tree"], dict(format=TREE_FORMAT, mixed_configuration=rel(configs["mixed"]),
        mixed_output=rel(roots["neural"]), output=rel(roots["tree"]), programs=science["tree_programs"],
        menus=science["tree_menus"], calibrations=science["tree_calibrations"], refit_repeats=science["tree_refit_repeats"],
        repeat_prediction=True, stop_at_endpoint=False, sources=sources))
    base = science["composition"]
    write_json(configs["fusion"], dict(format=FUSION_FORMAT, tree_configuration=rel(configs["tree"]), output=rel(roots["fusion"]),
        composition=base["composition"], menus=base["menus"], report_outputs=base["report_outputs"], sources=sources))
    write_json(configs["background"], dict(format=BACKGROUND_FORMAT, role="reproduction_of_used_data",
        scientific_design=source_record(inputs.design_path, root), reservation=source_record(inputs.reservation_path, root),
        effective_cohort=source_record(inputs.cohort_path, root), metric_policy=source_record(configs["metric"], root),
        base_fusion_configuration=rel(configs["fusion"]), input_configuration=rel(inputs.configuration), raw_root=str(inputs.raw_root),
        output=rel(roots["background"]), programme=programme.build(seeds), maximum_extra_epochs=8, fitting_indices={},
        budget=resources["background_budget"], sources=unique_records(sources+[source_record(configs[k], root) for k in ("mixed", "tree", "fusion")])))
    for kind in ("neural", "tree", "fusion"):
        kwargs = dict(output=rel(roots["neural"])) if kind == "neural" else dict(allocation=rel(configs["allocation"])) if kind == "tree" else {}
        with bound_study(root, rel(configs["mixed" if kind == "neural" else kind]), rel(configs["metric"]), kind=kind, progress=None, **kwargs):
            pass
    BackgroundRiskStudy(root, rel(configs["background"]), progress=None)
    jobs = build_jobs(science, rel(inputs.out), rel(output))
    if any((roots[k] / "input-lock.json").exists() for k in ("neural", "tree")):
        raise AssertionError("Configuration inspection unexpectedly began scientific execution")
    value = dict(status="completed", created_utc=timestamp(), role="reproduction_of_used_data",
        configurations={k: rel(v) for k, v in configs.items()},
        roots={k: rel(v) for k, v in roots.items()}, jobs=jobs, schedule=validate_jobs(jobs, seeds),
        sites=inputs.sites, full_execution_not_started=True, later_values_still_closed=True,
        admission_scope="fresh_used_data_reproduction",
        maximum_admitted_stage=resources["maximum_stage_index"],
        full_programme_admitted=resources["execution_admitted"] and resources["maximum_stage_index"] == 245,
        independent_confirmation=False, input_configuration_sha256=inputs.config_sha,
        resources=source_record(profile_path, root), sources=sources,
        outputs=[source_record(path, root) for path in configs.values()])
    write_json(output / "configuration/report.json", value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source-root", "input-configuration", "raw-root", "resource-profile", "basins", "output"):
        parser.add_argument("--"+key, required=True)
    args = parser.parse_args()
    result = configure(args.source_root, args.input_configuration, args.raw_root, args.resource_profile, args.basins, args.output)
    print(dict(status=result["status"], stages=result["schedule"]["total_stages"], sites=len(result["sites"])), flush=True)


if __name__ == "__main__":
    main()
