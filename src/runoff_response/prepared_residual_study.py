"""An explicit serial study over prepared residual inputs.

The caller declares the scientific programme and supplies already prepared
data. This entry point neither downloads data nor declares a result to be an
independent confirmation. Incomplete output directories are never overwritten.
"""
from copy import deepcopy
import gc
from pathlib import Path
import re
import time

import numpy as np
import torch

from .execution import ExecutionBudget, ExecutionGuard, set_threads
from .forecast_state_aggregation import ForecastStateSpec
from .io import load_npz, read_json, save_npz, sha256, source_record, timestamp, verify_records, write_json
from .occurrence_adaptation import AdaptationSpec
from .prepared_feedback_runtime import (STAGES, aggregate_mature_stages,
    prepare_feedback_cache, run_mature_stages)
from .prepared_input_bundle import PreparedInputBundle
from .prepared_point_program import (compose_points, freeze_program,
    mature_score_mask, require_program_available, select_by_lead, validate_program)
from .prepared_residual_runtime import PreparedResidualRuntime, joint_basin_score, select_joint_checkpoint
from .scaled_nonlinear_readout import ScaledNonlinearSpec


FORMAT = "runoff_response_prepared_residual_study_v1"
IDENTITY = ("issue", "target_date", "site_index")


def _path(root, relative):
    relative = Path(relative)
    result = (root / relative).resolve()
    if relative.is_absolute() or not result.is_relative_to(root):
        raise ValueError("Use a relative path within the explicit study root")
    return result


def _name(value):
    if not isinstance(value, str) or value in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise ValueError("Use a nonempty portable programme name")
    return value


def validate_plan(plan):
    required = {"format", "role", "early_bundle", "later_bundle", "sources",
        "families", "feedback_families", "seeds", "learning_rates", "epochs",
        "weight_decay", "subset_indices", "endpoint_epochs", "stop_at_endpoint",
        "adaptations", "calibration", "state_rules", "selection_calendar",
        "evaluation_calendar", "minimum_per_basin", "composition", "menus", "budget"}
    if set(plan) != required or plan["format"] != FORMAT:
        raise ValueError("Declare exactly the supported study fields")
    if plan["role"] not in ("wiring_rehearsal_used_data", "declared_study"):
        raise ValueError("Declare the evidence role separately from execution")
    if not plan["families"] or set(plan["families"]) != set(plan["feedback_families"]):
        raise ValueError("Every model needs its explicit mature-feedback family")
    for name in plan["families"]:
        _name(name)
    for key in ("seeds", "learning_rates", "epochs"):
        values = plan[key]
        if not isinstance(values, list) or not values or len(values) != len(set(values)):
            raise ValueError("Declare ordered unique training menus")
    if (len(plan["seeds"]) < 2 or any(type(v) is not int for v in plan["seeds"])
            or any(not np.isfinite(v) or v <= 0 for v in plan["learning_rates"])
            or any(type(v) is not int or v < 0 for v in plan["epochs"])
            or sorted(plan["epochs"]) != plan["epochs"] or plan["epochs"][-1] < 1
            or not np.isfinite(plan["weight_decay"]) or plan["weight_decay"] < 0):
        raise ValueError("Invalid explicit fitting programme")
    if (type(plan["stop_at_endpoint"]) is not bool or not set(plan["endpoint_epochs"]) <= set(plan["epochs"])
            or type(plan["minimum_per_basin"]) is not int or plan["minimum_per_basin"] < 1):
        raise ValueError("Invalid adequacy or scoring declaration")
    if plan["subset_indices"] and plan["role"] != "wiring_rehearsal_used_data":
        raise ValueError("Fitting subsets are restricted to a declared wiring rehearsal")
    if not set(plan["subset_indices"]) <= {"train", "refit"}:
        raise ValueError("Only fitting phases may declare rehearsal subsets")
    for values in plan["subset_indices"].values():
        if not values or any(type(v) is not int or v < 0 for v in values) or len(values) != len(set(values)):
            raise ValueError("Declare distinct nonnegative rehearsal rows")
    if not plan["adaptations"] or "fallback" in plan["adaptations"] or not plan["state_rules"]:
        raise ValueError("Declare adaptation and state alternatives; fallback is reserved")
    for name, spec in plan["adaptations"].items():
        _name(name)
        ScaledNonlinearSpec(**spec)
    for name, spec in plan["state_rules"].items():
        _name(name)
        ForecastStateSpec(**spec)
    AdaptationSpec(**plan["calibration"])
    ExecutionBudget.from_mapping(plan["budget"])
    validate_program(plan["composition"])
    expected = {member_name(family, seed) for family in plan["families"] for seed in plan["seeds"]}
    if set(plan["composition"]["inputs"]) != expected:
        raise ValueError("Composition must declare all selected model members exactly once")
    if not plan["menus"]:
        raise ValueError("Declare at least one complete-system comparison menu")
    existing = set(plan["composition"]["inputs"]) | {n["name"] for n in plan["composition"]["nodes"]}
    for name, menu in plan["menus"].items():
        _name(name)
        if name in existing or not menu or len(set(menu)) != len(menu) or not set(menu) <= set(plan["composition"]["outputs"]):
            raise ValueError("System selection needs unique names and available candidates")


def member_name(family, seed):
    return f"{family}_s{seed}"


def run_study(source_root, configuration, output, *, progress=print):
    """Run the declared serial stages once, preserving all partial work.

    Model selection uses common member-averaged checkpoints. Feedback and
    state selection use only the early grid. Later inputs are not instantiated
    until selections and refits are complete and their maturity is checked.
    Use a new process per run so the declared thread counts can be applied.
    """
    root = Path(source_root).resolve()
    config_path, out = _path(root, configuration), _path(root, output)
    plan = read_json(config_path)
    validate_plan(plan)
    records = list(plan["sources"]) + [plan["early_bundle"], plan["later_bundle"], source_record(config_path, root)]
    by_path = {}
    for record in records:
        _path(root, record["path"])
        if record["path"] in by_path and by_path[record["path"]] != record:
            raise ValueError("Conflicting source identities")
        by_path[record["path"]] = record
    sources = list(by_path.values())
    verify_records(sources, root)
    early = PreparedInputBundle(root, _path(root, plan["early_bundle"]["path"]))
    if set(early.spec.get("grids", {})) != {"selection"}:
        raise ValueError("The early input bundle must not expose a later grid")
    runtime = PreparedResidualRuntime(early, plan["families"])
    budget = ExecutionBudget.from_mapping(plan["budget"])
    set_threads(budget)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    guard = None
    receipts = []
    loaded_later = False
    write_json(out / "input-lock.json", dict(created_utc=timestamp(), sources=sources, configuration=plan,
        evidence_role=plan["role"], automatic_restart=False))

    def announce(stage, **details):
        value = dict(stage=stage, completed_stages=len(receipts), elapsed_seconds=time.monotonic() - started, **details)
        write_json(out / "current.json", dict(updated_utc=timestamp(), **value), replace=True)
        if progress is not None:
            progress(value)

    def finish(folder, data):
        guard.check()
        outputs = [source_record(p, root) for p in sorted(folder.rglob("*")) if p.is_file()]
        report = dict(status="completed", **data, outputs=outputs)
        write_json(folder / "report.json", report)
        receipts.append(source_record(folder / "report.json", root))
        return report

    def fitting(family, seed, rate, *, phase, maximum, checkpoints):
        prefix = "fits" if phase == "train" else "refits"
        folder = out / prefix / f"{family}_lr{rate:g}_s{seed}"
        folder.mkdir(parents=True, exist_ok=False)
        announce(prefix, family=family, seed=seed, learning_rate=rate, epochs=maximum)
        prepared = runtime.prepare(phase, family, indices=plan["subset_indices"].get(phase))
        validation = runtime.prepare("selection", family) if phase == "train" else prepared
        model, optimizer, rng = runtime.initial(family, learning_rate=rate, seed=seed, weight_decay=plan["weight_decay"])
        curve, saved, completed = [], {}, 0
        before = time.monotonic()
        try:
            guard.begin_training()
            for epoch in range(maximum + 1):
                row = dict(epoch=epoch)
                if epoch:
                    at = time.monotonic()
                    row["training"] = runtime.train_epoch(model, optimizer, prepared, rng, guard)
                    row["epoch_seconds"] = time.monotonic() - at
                    completed = epoch
                # A saved boundary is never mislabeled as a completed partial epoch.
                runtime.save_training_state(folder / f"training-state-{epoch:03d}.pt", prepared,
                    model, optimizer, rng, completed_epoch=epoch)
                if epoch in checkpoints:
                    destination = folder / f"epoch-{epoch:03d}"
                    destination.mkdir()
                    with (destination / "model.pt").open("xb") as stream:
                        torch.save(dict(model=model.specification(), state=model.state_dict()), stream)
                    prediction = runtime.predict(model, validation)
                    save_npz(destination / "prediction.npz", prediction=prediction)
                    saved[str(epoch)] = {name:source_record(destination / filename, root)
                        for name, filename in (("model", "model.pt"), ("prediction", "prediction.npz"))}
                curve.append(row)
                write_json(folder / "progress.json", dict(updated_utc=timestamp(), completed_epoch=completed,
                    resources=guard.check()), replace=True)
            guard.end_training()
            final = saved[str(maximum)]
            restored = runtime.load_frozen(root / final["model"]["path"], family, expected_sha256=final["model"]["sha256"])
            np.testing.assert_array_equal(runtime.predict(restored, validation), load_npz(root / final["prediction"]["path"])["prediction"])
            write_json(folder / "curve.json", curve)
            result = finish(folder, dict(family=family, seed=seed, learning_rate=rate, phase=phase,
                completed_epochs=completed, rows=len(prepared.dataset["issue"]), checkpoints=saved,
                latest_fit_maturity=str((prepared.dataset["target_date"] + np.timedelta64(2, "D")).max()),
                final_save_reload_exact=True, seconds=time.monotonic() - before))
        except BaseException as exc:
            write_json(folder / "failure.json", dict(created_utc=timestamp(), error=repr(exc),
                last_complete_epoch=completed, partial_epoch_not_adopted=True))
            raise
        del prepared, validation, model, optimizer, restored, rng
        gc.collect()
        return result

    def score(dataset, point, phase):
        calendar = plan["selection_calendar" if phase == "selection" else "evaluation_calendar"]
        valid = mature_score_mask(dataset, dataset["input_available"], **calendar)
        return joint_basin_score(dataset, point, valid, minimum_per_basin=plan["minimum_per_basin"])

    def stages(family, seed, phase, record, maturity, recipe):
        ds, cache, mask, days, identity = prepare_feedback_cache(runtime, phase, family,
            feedback_family=plan["feedback_families"][family], model_path=root / record["path"],
            model_sha256=record["sha256"], latest_fit_maturity=maturity, guard=guard)
        points, state, trace, contract = run_mature_stages(ds, cache, plan["feedback_families"][family],
            adaptation=ScaledNonlinearSpec(**plan["adaptations"][recipe]),
            calibration=AdaptationSpec(**plan["calibration"]), seed=seed, issued_mask=mask, event_days=days, guard=guard)
        del cache
        gc.collect()
        return ds, mask, days, points, state, trace, contract, identity

    def save_stages(folder, points, state, trace, contract, identity):
        folder.mkdir(parents=True, exist_ok=False)
        save_npz(folder / "predictions.npz", **points)
        save_npz(folder / "head-state.npz", **state)
        write_json(folder / "trace.json", trace)
        write_json(folder / "contract.json", contract)
        write_json(folder / "cache.json", identity)

    try:
        guard = ExecutionGuard(budget, root)
        fit_reports = {}
        for family in plan["families"]:
            for rate in plan["learning_rates"]:
                for seed in plan["seeds"]:
                    fit_reports[family, rate, seed] = fitting(family, seed, rate, phase="train",
                        maximum=plan["epochs"][-1], checkpoints=plan["epochs"])
        ds, _, issued, _ = early.grid("selection")
        mask = mature_score_mask(ds, issued, **plan["selection_calendar"])
        choices, checkpoint_scores = {}, {}
        for family in plan["families"]:
            def loader(rate, epoch, seed):
                record = fit_reports[family, rate, seed]["checkpoints"][str(epoch)]["prediction"]
                verify_records([record], root)
                return load_npz(root / record["path"])["prediction"]
            chosen, rows = select_joint_checkpoint(family, ds, mask,
                learning_rates=plan["learning_rates"], epochs=plan["epochs"], seeds=plan["seeds"],
                prediction_loader=loader, minimum_per_basin=plan["minimum_per_basin"])
            choices[family], checkpoint_scores[family] = chosen, rows
        write_json(out / "model-choice.json", choices)
        write_json(out / "checkpoint-scores.json", checkpoint_scores)
        at_endpoint = [family for family, row in choices.items() if row["epoch"] in plan["endpoint_epochs"]]
        write_json(out / "adequacy.json", dict(endpoint_families=at_endpoint,
            stop_at_endpoint=plan["stop_at_endpoint"], role=plan["role"], short_rehearsal_not_accuracy_evidence=plan["role"] == "wiring_rehearsal_used_data"))
        if plan["stop_at_endpoint"] and at_endpoint:
            raise RuntimeError("A declared terminal optimum needs scientific review before later input access")
        announce("model-selection-complete", choices=choices)
        feedback_choices = {}
        early_members = {}
        for family in plan["families"]:
            chosen = choices[family]
            stored = {}
            for seed in plan["seeds"]:
                fitted = fit_reports[family, chosen["learning_rate"], seed]
                model_record = fitted["checkpoints"][str(chosen["epoch"])]["model"]
                for recipe in plan["adaptations"]:
                    announce("feedback-selection", family=family, seed=seed, recipe=recipe)
                    ds, issued, days, points, state, trace, contract, identity = stages(family, seed,
                        "selection", model_record, fitted["latest_fit_maturity"], recipe)
                    folder = out / "selection-feedback" / family / f"s{seed}" / recipe
                    save_stages(folder, points, state, trace, contract, identity)
                    finish(folder, dict(family=family, seed=seed, recipe=recipe))
                    stored[seed, recipe] = points
            first_recipe = next(iter(plan["adaptations"]))
            update_scores = []
            for recipe in ("fallback", *plan["adaptations"]):
                actual = first_recipe if recipe == "fallback" else recipe
                key = "calibrated" if recipe == "fallback" else "adapted_calibrated"
                average = np.mean(np.stack([stored[seed, actual][key] for seed in plan["seeds"]]), axis=0)
                update_scores.append(dict(recipe=recipe, score=score(ds, average, "selection")))
            recipe = min(update_scores, key=lambda row:row["score"]["joint"])["recipe"]
            actual = first_recipe if recipe == "fallback" else recipe
            rule_scores, rule_points = [], {}
            for rule, specification in plan["state_rules"].items():
                members = []
                for seed in plan["seeds"]:
                    combined, aggregation = aggregate_mature_stages(ds, stored[seed, actual],
                        specification=ForecastStateSpec(**specification), issued_mask=issued, event_days=days,
                        fallback=recipe == "fallback", guard=guard)
                    folder = out / "selection-states" / family / rule / f"s{seed}"
                    folder.mkdir(parents=True, exist_ok=False)
                    save_npz(folder / "predictions.npz", **combined)
                    save_npz(folder / "state.npz", **aggregation["final_state"])
                    save_npz(folder / "weights.npz", weights=aggregation["weights"])
                    write_json(folder / "trace.json", aggregation["trace"])
                    write_json(folder / "contract.json", aggregation["contract"])
                    finish(folder, dict(family=family, seed=seed, rule=rule))
                    rule_points[rule, seed] = combined["S"]
                    members.append(combined["S"])
                rule_scores.append(dict(rule=rule, score=score(ds, np.mean(np.stack(members), axis=0), "selection")))
            rule = min(rule_scores, key=lambda row:row["score"]["joint"])["rule"]
            feedback_choices[family] = dict(recipe=recipe, rule=rule, update_scores=update_scores, state_scores=rule_scores)
            early_members.update({member_name(family, seed):rule_points[rule, seed] for seed in plan["seeds"]})
            del stored, rule_points, points, state, trace, contract, combined, aggregation, members
            gc.collect()
        write_json(out / "feedback-choice.json", feedback_choices)
        early_points = compose_points(plan["composition"], early_members, issued_mask=issued, guard=guard)
        system_choice = select_by_lead(ds, early_points, plan["menus"], issued_mask=issued,
            calendar=plan["selection_calendar"], basin_count=len(early.sites),
            minimum_per_basin=plan["minimum_per_basin"], guard=guard)
        write_json(out / "system-choice.json", system_choice)
        program = deepcopy(plan["composition"])
        for name, selected in system_choice["selected"].items():
            program["nodes"].append(dict(name=name, op="by_lead", inputs=selected))
            program["outputs"].append(name)
        early_points = compose_points(program, early_members, issued_mask=issued, guard=guard)
        save_npz(out / "selection-points.npz", **early_points, **{key:ds[key] for key in IDENTITY})
        chosen_sources = sources + [source_record(out / name, root) for name in
            ("model-choice.json", "feedback-choice.json", "system-choice.json", "checkpoint-scores.json")]
        training_bound = early.spec["training"]["phases"]["selection"]["mature_through"]
        program_lock = freeze_program(program, sources=chosen_sources,
            training_mature_through=training_bound,
            selection_mature_through=plan["selection_calendar"]["mature_through"])
        write_json(out / "program-lock.json", program_lock)
        announce("all-selections-frozen", later_values_loaded=False)
        del ds, early_points, early_members, fit_reports
        gc.collect()
        refits = {}
        for family, chosen in choices.items():
            for seed in plan["seeds"]:
                refits[family, seed] = fitting(family, seed, chosen["learning_rate"], phase="refit",
                    maximum=chosen["epoch"], checkpoints=[chosen["epoch"]])
        # Read only the later declaration before checking the release contract.
        later_spec = read_json(root / plan["later_bundle"]["path"])
        if (set(later_spec.get("grids", {})) != {"development"}
                or any(later_spec[key] != early.spec[key] for key in ("contract", "sites", "training", "scales"))):
            raise ValueError("Later inputs must preserve the fitting identity and declare only development")
        first_issue = later_spec["grids"]["development"]["issue_start"]
        release = require_program_available(program_lock, source_root=root, first_issue=first_issue)
        for result in refits.values():
            if np.datetime64(result["latest_fit_maturity"], "D") > np.datetime64(first_issue, "D"):
                raise ValueError("Refitted labels are not mature at first later publication")
            verify_records(result["outputs"], root)
        write_json(out / "later-release.json", dict(**release, all_refits_completed=True,
            selections_frozen=True, later_values_loaded_before_release=False))
        later = PreparedInputBundle(root, later_spec)
        runtime = PreparedResidualRuntime(later, plan["families"])
        loaded_later = True
        later_members = {}
        for family in plan["families"]:
            selected = feedback_choices[family]
            actual = next(iter(plan["adaptations"])) if selected["recipe"] == "fallback" else selected["recipe"]
            for seed in plan["seeds"]:
                announce("development-feedback", family=family, seed=seed)
                fitted = refits[family, seed]
                model_record = fitted["checkpoints"][str(choices[family]["epoch"])]["model"]
                ds, issued, days, points, state, trace, contract, identity = stages(family, seed,
                    "development", model_record, fitted["latest_fit_maturity"], actual)
                combined, aggregation = aggregate_mature_stages(ds, points,
                    specification=ForecastStateSpec(**plan["state_rules"][selected["rule"]]),
                    issued_mask=issued, event_days=days, fallback=selected["recipe"] == "fallback", guard=guard)
                folder = out / "development" / member_name(family, seed)
                save_stages(folder, combined, state, trace, contract, identity)
                save_npz(folder / "aggregate-state.npz", **aggregation["final_state"])
                save_npz(folder / "aggregate-weights.npz", weights=aggregation["weights"])
                write_json(folder / "aggregate-trace.json", aggregation["trace"])
                write_json(folder / "aggregate-contract.json", aggregation["contract"])
                finish(folder, dict(family=family, seed=seed, selection=selected))
                later_members[member_name(family, seed)] = combined["S"]
                del combined, aggregation, points, state, trace, contract
                gc.collect()
        later_points = compose_points(program, later_members, issued_mask=issued, guard=guard)
        save_npz(out / "development-points.npz", **later_points, **{key:ds[key] for key in IDENTITY})
        scores = {name:score(ds, value, "development") for name, value in later_points.items()}
        write_json(out / "development-scores.json", scores)
        verify_records(sources, root)
        verify_records(receipts, root)
        resources = guard.check()
        complete = dict(created_utc=timestamp(), status="completed", role=plan["role"],
            entire_paper_reproduction=False, data_preparation_included=False,
            selected_models=choices, selected_feedback=feedback_choices, selected_systems=system_choice["selected"],
            seeds=plan["seeds"], families=list(plan["families"]), receipts=receipts,
            later_rows=len(ds["issue"]), later_issued_by_lead=issued.sum(axis=0).tolist(),
            later_values_loaded_only_after_release=True, resources=resources,
            seconds=time.monotonic() - started)
        write_json(out / "complete.json", complete)
        manifest = dict(created_utc=timestamp(), sources=sources,
            outputs=[source_record(p, root) for p in sorted(out.rglob("*")) if p.is_file()])
        write_json(out / "manifest.json", manifest)
        if progress is not None:
            progress(dict(study_completed=True, role=plan["role"], seconds=complete["seconds"], resources=resources))
        return complete
    except BaseException as exc:
        write_json(out / "failure.json", dict(created_utc=timestamp(), error=repr(exc),
            receipts=receipts, later_values_loaded=loaded_later, seconds=time.monotonic() - started,
            completed_boundaries_preserved=True, automatic_restart=False))
        raise
    finally:
        if guard is not None:
            guard.close()


def main():
    import argparse
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.source_root).resolve()
    plan = read_json(_path(root, args.configuration))
    budget = ExecutionBudget.from_mapping(plan["budget"])
    with threadpool_limits(limits=budget.threads):
        run_study(root, args.configuration, args.output, progress=lambda row:print(row, flush=True))


if __name__ == "__main__":
    main()
