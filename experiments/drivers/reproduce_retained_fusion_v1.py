"""Plan or execute a fresh, explicit reproduction of the retained experiment.

Plan/inspect are metadata-only. Execution has its own resource declaration and
clock, preserves attempts, and never resumes the historical study's queue.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

import psutil
from runoff_response.execution import ExecutionBudget
from runoff_response.io import read_json, source_record, sha256, timestamp, verify_records, write_json
from runoff_response.prepared_mixed_study import FORMAT as MIXED_FORMAT, member_name, validate_plan
from runoff_response.prepared_tree_study import FORMAT as TREE_FORMAT, unique_records
from runoff_response.prepared_fusion_study import FORMAT as FUSION_FORMAT
from runoff_response.retained_fusion_inputs import RetainedFusionInputs, local_path
from runoff_response.retained_fusion_program import FORMAT as RECIPE_FORMAT, model_families, stage_plan
from run_explicit_zero_safe_study import bound_study

FORMAT = "retained_fusion_reproduction_run_v1"


def code_sources():
    return sorted((CODE / "src/runoff_response").glob("*.py")) + [
        CODE / "scripts/rebuild_historical.py", CODE / "scripts/rebuild_retained_fusion_inputs.py",
        Path(__file__), CODE / "research/run_explicit_zero_safe_study.py",
        CODE / "research/run_prepared_tree_allocation.py", CODE / "research/zero_safe_confirmation_statistics_v1.py",
        CODE / "research/stable_confirmation_statistics_v1.py", CODE / "research/retained_fusion_statistics_v1.py"]


def resource_spec(value, *, require_admission=False):
    if value.get("format") != "retained_fusion_resources_v1":
        raise ValueError("Declare resources for this complete new reproduction")
    for name in ("neural_budget", "tree_budget", "analysis_budget"):
        ExecutionBudget.from_mapping(value[name])
    if (type(value["round_seconds"]) is not int or value["round_seconds"] <= 0
            or type(value["maximum_artifact_bytes"]) is not int or value["maximum_artifact_bytes"] <= 0
            or max(value[k]["job_seconds"] for k in ("neural_budget", "tree_budget", "analysis_budget")) > value["round_seconds"]):
        raise ValueError("Keep a finite complete-run time and artifact allocation")
    if require_admission:
        estimate = value.get("estimated_complete_seconds")
        if (value.get("execution_admitted") is not True or not value.get("measured_environment")
                or isinstance(estimate, bool) or not isinstance(estimate, (int, float))
                or not math.isfinite(estimate) or not 0 < estimate < value["round_seconds"]):
            raise RuntimeError("Execution needs a reviewed complete estimate and available measured resources")
    return value


def create_plan(source_root, raw_root, input_configuration, recipe, resources, basins, output):
    root = Path(source_root).resolve()
    paths = {k: local_path(root, v) for k, v in dict(input_configuration=input_configuration,
        recipe=recipe, resources=resources, basins=basins).items()}
    inputs = RetainedFusionInputs(root, input_configuration, raw_root, progress=None)
    science, metadata = read_json(paths["recipe"]), read_json(paths["basins"])
    if (science.get("format") != RECIPE_FORMAT or science.get("role") != "reproduction_of_used_data"
            or inputs.plan["role"] != "reproduction_of_used_data"
            or metadata.get("format") != "retained_fusion_basin_metadata_v1"
            or metadata["sites"] != inputs.sites or len(metadata["hucs"]) != len(inputs.sites)):
        raise ValueError("Reproduce the retained method and matching already-used basin identity")
    resource = resource_spec(read_json(paths["resources"]))
    if inputs.budget.job_seconds > resource["round_seconds"]:
        raise ValueError("Input reconstruction exceeds the declared complete-run time allocation")
    out = local_path(root, output)
    protected = [CODE, inputs.out, *paths.values()]
    if out == root or any(p == out or p.is_relative_to(out) or out.is_relative_to(p) for p in protected):
        raise ValueError("Use a new programme output separate from inputs and sources")
    sources = unique_records([source_record(p, root) for p in [*paths.values(), *code_sources()]] +
        inputs.plan["sources"] + [inputs.plan["sources_manifest"], inputs.plan["input_settings"]])
    jobs = stage_plan(science["scientific"], inputs.plan["output"], output)
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(format=FORMAT, created_utc=timestamp(), role="reproduction_of_used_data",
        raw_root=str(Path(raw_root).resolve()), output=output, sources=sources,
        **{k: source_record(p, root) for k, p in paths.items()},
        input_output=inputs.plan["output"], early_bundle=inputs.plan["output"] + "/early-bundle.json",
        later_bundle=inputs.plan["output"] + "/later-bundle.json", jobs=jobs,
        configurations={k: output + "/configuration/" + k + ".json" for k in
                        ("mixed", "tree", "fusion", "score-policy", "allocation")},
        roots={k: output + "/" + k for k in ("neural", "tree", "fusion")},
        model_execution_started=False, old_confirmation_queue_reused=False)
    write_json(out / "plan.json", plan)
    return plan


def load_plan(source_root, relative):
    root = Path(source_root).resolve()
    path = local_path(root, relative)
    plan = read_json(path)
    if plan.get("format") != FORMAT or plan.get("role") != "reproduction_of_used_data":
        raise ValueError("Use this reproduction plan, not a historical resume configuration")
    for record in plan["sources"]:
        local_path(root, record["path"])
    verify_records(plan["sources"], root)
    science = read_json(local_path(root, plan["recipe"]["path"]))
    if plan["jobs"] != stage_plan(science["scientific"], plan["input_output"], plan["output"]):
        raise ValueError("The complete declared stage sequence changed")
    return root, path, plan


def completed(root, plan, job):
    path = local_path(root, job["receipt"])
    value = read_json(path)
    if value.get("status") != "completed":
        raise ValueError("The stage completion receipt is incomplete")
    for name in ("outputs", "sources"):
        if name in value:
            for record in value[name]:
                local_path(root, record["path"])
            verify_records(value[name], root)
    if job["kind"] in ("neural", "tree", "fusion"):
        configuration = local_path(root, plan["configurations"]["mixed" if job["kind"] == "neural" else job["kind"]])
        if value.get("configuration_sha256") != sha256(configuration):
            raise ValueError("Stage receipt belongs to a different numerical configuration")
        if job["action"].startswith("repeat-"):
            report = read_json(path.parent / "report.json")
            verify_records(report["outputs"], root)
    elif value.get("input_configuration_sha256") != plan["input_configuration"]["sha256"]:
        raise ValueError("Stage receipt belongs to a different raw-input reconstruction")
    return source_record(path, root)


def configure(source_root, relative):
    root, plan_path, plan = load_plan(source_root, relative)
    for job in plan["jobs"]:
        if job["kind"] == "configuration":
            break
        completed(root, plan, job)
    resource = resource_spec(read_json(root / plan["resources"]["path"]))
    recipe = read_json(root / plan["recipe"]["path"])
    science = recipe["scientific"]
    inputs = RetainedFusionInputs(root, plan["input_configuration"]["path"], plan["raw_root"], progress=None)
    scalers_path = inputs.early / "training/scalers.json"
    scalers = read_json(scalers_path)
    families = model_families(science, inputs.sites, scalers["sequence"])
    folder = root / plan["output"] / "configuration"
    folder.mkdir(parents=True, exist_ok=False)
    configs = {k: local_path(root, v) for k, v in plan["configurations"].items()}
    policy = deepcopy(recipe["score_policy"])
    policy["sources"] = plan["sources"] + [source_record(plan_path, root)]
    write_json(configs["score-policy"], policy)
    allocation = dict(format="nine_network_numeric_allocation_v1", neural_budget=resource["neural_budget"],
        tree_budget=resource["tree_budget"], sources=plan["sources"] + [source_record(plan_path, root)])
    write_json(configs["allocation"], allocation)
    sources = unique_records(plan["sources"] + [source_record(p, root) for p in
        (plan_path, configs["score-policy"], configs["allocation"], scalers_path)])
    seeds = science["seeds"]
    nodes = [dict(name=f"{f}_{state}", op="mean", inputs=[member_name(f, s, state) for s in seeds])
             for f in families for state in ("S", "F")]
    composition = dict(format="runoff_response_point_program_v1",
        inputs=[member_name(f, s, state) for f in families for s in seeds for state in ("S", "F")],
        nodes=nodes, outputs=[r["name"] for r in nodes])
    mixed = dict(format=MIXED_FORMAT, role="declared_study", early_bundle=source_record(root / plan["early_bundle"], root),
        sources=sources, families=families, seeds=seeds, weight_decay=science["weight_decay"], subset_indices={},
        adaptations=science["adaptations"], calibration=science["calibration"],
        state_rules={r["id"]: r["specification"] for r in science["state_rule_definitions"]},
        selection_calendar=dict(target_start="2008-01-01", target_stop="2009-01-01", mature_through="2009-01-02"),
        evaluation_calendar=dict(target_start="2009-01-01", target_stop="2015-01-01", mature_through="2015-01-02"),
        later_calendar=dict(issue_start="2009-01-02", issue_stop="2015-01-01", observed_target_stop="2015-01-01", history_stop="2015-01-01"),
        minimum_per_basin=20, composition=composition,
        menus=dict(neural_ordinary_reference=[f"{f}_S" for f in
            ("unit_huber", "ref_mse", "ref_cmal", "entity_film_huber", "tide", "forecast_lstm")]),
        refit_repeats=science["refit_repeats"], budget=resource["neural_budget"], round_seconds=resource["round_seconds"],
        external_early_gates=dict(tree=plan["roots"]["tree"] + "/early-ready.json",
                                  full_fusion=plan["roots"]["fusion"] + "/early-ready.json"))
    validate_plan(mixed)
    write_json(configs["mixed"], mixed)
    tree = dict(format=TREE_FORMAT, mixed_configuration=plan["configurations"]["mixed"],
        mixed_output=plan["roots"]["neural"], output=plan["roots"]["tree"], programs=science["tree_programs"],
        menus=science["tree_menus"], calibrations=science["tree_calibrations"],
        refit_repeats=science["tree_refit_repeats"], repeat_prediction=science["tree_repeat_prediction"],
        stop_at_endpoint=False, sources=sources)
    write_json(configs["tree"], tree)
    full = science["composition"]
    write_json(configs["fusion"], dict(format=FUSION_FORMAT, tree_configuration=plan["configurations"]["tree"],
        output=plan["roots"]["fusion"], composition=full["composition"], menus=full["menus"],
        report_outputs=full["report_outputs"], sources=sources))
    for kind in ("neural", "tree", "fusion"):
        kwargs = dict(output=plan["roots"]["neural"]) if kind == "neural" else (
            dict(allocation=plan["configurations"]["allocation"]) if kind == "tree" else {})
        with bound_study(root, plan["configurations"]["mixed" if kind == "neural" else kind],
                         plan["configurations"]["score-policy"], kind=kind, progress=None, **kwargs):
            pass
    result = dict(created_utc=timestamp(), status="completed", input_configuration_sha256=plan["input_configuration"]["sha256"],
        outputs=[source_record(p, root) for p in configs.values()], numerical_execution_started=False,
        recipe=plan["recipe"], sources=[source_record(plan_path, root)], role=plan["role"])
    write_json(folder / "report.json", result)
    return result


def command(root, plan_relative, plan, job):
    if job["kind"] in ("configuration", "analysis"):
        return [sys.executable, "-B", str(Path(__file__)), job["action"], "--source-root", str(root), "--plan", plan_relative]
    if job["kind"] == "inputs":
        argv = [sys.executable, "-B", str(CODE / "scripts/rebuild_retained_fusion_inputs.py"),
            "--source-root", str(root), "--configuration", plan["input_configuration"]["path"],
            "--raw-root", plan["raw_root"], "--action", job["action"]]
        if job["action"] in ("development-grid", "later-bundle"):
            argv += ["--mixed-configuration", plan["configurations"]["mixed"], "--neural-output", plan["roots"]["neural"]]
        return argv
    kind = job["kind"]
    argv = [sys.executable, "-B", str(CODE / "research/run_explicit_zero_safe_study.py"), "--source-root", str(root),
        "--configuration", plan["configurations"]["mixed" if kind == "neural" else kind],
        "--score-policy", plan["configurations"]["score-policy"], "--kind", kind, "--action", job["action"]]
    if kind == "neural":
        argv += ["--output", plan["roots"]["neural"]]
    elif kind == "tree":
        argv += ["--allocation", plan["configurations"]["allocation"]]
    for key in ("family", "recipe", "seed", "phase", "lead", "role"):
        if job.get(key) is not None:
            argv += ["--" + key, str(job[key])]
    if job["action"] in ("predict", "repeat-predict", "evaluate"):
        argv += ["--later-bundle", plan["later_bundle"]]
    return argv


def terminate_stage(process):
    """Stop our dedicated process group even when process enumeration fails."""
    result = dict(pid=process.pid, process_group=process.pid, signals=[], errors=[])

    def send(sig):
        try:
            os.killpg(process.pid, sig)
            result["signals"].append(signal.Signals(sig).name)
        except ProcessLookupError:
            pass
        except OSError as error:
            result["errors"].append(repr(error))
            # A held Popen is still available if group signaling is restricted.
            try:
                process.send_signal(sig)
            except OSError as fallback_error:
                result["errors"].append(repr(fallback_error))

    send(signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        send(signal.SIGKILL)
        try:
            process.wait(timeout=10)
        except (subprocess.TimeoutExpired, OSError) as error:
            result["errors"].append(repr(error))
    except OSError as error:
        result["errors"].append(repr(error))
    # The stage leader can exit while a descendant is still alive. Every
    # worker inherits the new session, so this also stops remaining workers.
    send(signal.SIGKILL)
    result["returncode"] = process.poll()
    return result


def execute(source_root, relative, *, resume=False, stop_after_stage=None):
    root, plan_path, plan = load_plan(source_root, relative)
    if stop_after_stage is not None and (
            type(stop_after_stage) is not int or not 1 <= stop_after_stage <= len(plan["jobs"])):
        raise ValueError("The checkpoint must be an existing one-based stage number")
    resources = resource_spec(read_json(root / plan["resources"]["path"]), require_admission=True)
    output = root / plan["output"]
    control = output / "execution"
    if (control / "complete.json").exists():
        raise FileExistsError("This new reproduction is already complete; inspect it instead of restarting")
    control.mkdir(parents=True, exist_ok=True)
    plan_sha = sha256(plan_path)
    env = os.environ.copy()
    for name in ("TMPDIR", "XDG_CACHE_HOME", "TORCH_HOME", "HF_HOME", "MPLCONFIGDIR"):
        folder = output / "runtime-cache" / name.lower()
        folder.mkdir(parents=True, exist_ok=True)
        env[name] = str(folder)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with (control / "queue.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        start_path = control / "started.json"
        if not start_path.exists():
            write_json(start_path, dict(created_utc=timestamp(), plan_sha256=plan_sha,
                                       clock_role="new whole run including raw reconstruction"))
        start = read_json(start_path)
        if start["plan_sha256"] != plan_sha:
            raise ValueError("Do not replace a started reproduction plan")
        begin = datetime.fromisoformat(start["created_utc"])
        attempt = control / "attempts" / str(time.time_ns())
        attempt.mkdir(parents=True, exist_ok=False)
        active, done = None, []
        last_size_check, size = 0., 0

        def headroom():
            nonlocal last_size_check, size
            elapsed = (datetime.now(timezone.utc) - begin).total_seconds()
            if elapsed >= resources["round_seconds"]:
                raise TimeoutError("The new run's original complete allocation has elapsed")
            budgets = [resources[k] for k in ("neural_budget", "tree_budget", "analysis_budget")]
            if psutil.virtual_memory().available < max(b["min_available_gib"] for b in budgets) * 2**30:
                raise RuntimeError("Insufficient current available memory")
            if shutil.disk_usage(root).free < max(b["min_disk_gib"] for b in budgets) * 2**30:
                raise RuntimeError("Insufficient current disk headroom")
            if time.monotonic() - last_size_check >= 30:
                size = sum(p.stat().st_size for folder in (output, root / plan["input_output"])
                           if folder.exists() for p in folder.rglob("*") if p.is_file())
                last_size_check = time.monotonic()
            if size > resources["maximum_artifact_bytes"]:
                raise RuntimeError("New run artifacts exceeded their complete allocation")
            return elapsed

        try:
            for index, job in enumerate(plan["jobs"], 1):
                headroom()
                if stop_after_stage is not None and index > stop_after_stage:
                    checkpoint = dict(created_utc=timestamp(), status="checkpoint_reached",
                        completed_stage_count=len(done), stop_after_stage=stop_after_stage,
                        next_stage=index, next_action=job["action"], stages=done,
                        original_start=start["created_utc"], elapsed_seconds=headroom(),
                        plan=source_record(plan_path, root), full_reproduction_completed=False)
                    write_json(attempt / "checkpoint.json", checkpoint)
                    write_json(control / "latest-checkpoint.json", checkpoint, replace=True)
                    print(dict(status="checkpoint_reached", completed_stages=len(done),
                               next_stage=index, original_start=start["created_utc"]), flush=True)
                    return checkpoint
                if (root / job["receipt"]).exists():
                    done.append(dict(index=index, reused_completed=True, receipt=completed(root, plan, job)))
                    continue
                argv = command(root, relative, plan, job)
                folder = None if job["folder"] is None else root / job["folder"]
                if folder is not None and folder.exists() and job["action"] != "seal":
                    if not (resume and job["recoverable"]):
                        raise RuntimeError("Retain and diagnose the incomplete stage before continuing")
                    argv.append("--resume")
                log = attempt / f"{index:03d}.log"
                print(dict(index=index, total=len(plan["jobs"]), kind=job["kind"], action=job["action"]), flush=True)
                started, peak = time.monotonic(), 0
                budget = resources["tree_budget"] if job["kind"] == "tree" else resources["neural_budget"]
                if job["kind"] == "analysis":
                    budget = resources["analysis_budget"]
                elif job["kind"] == "inputs":
                    inputs_plan = read_json(root / plan["input_configuration"]["path"])
                    budget = read_json(root / inputs_plan["input_settings"]["path"])["execution"]
                with log.open("xb") as stream:
                    active = subprocess.Popen(argv, cwd=root, env=env, stdout=stream,
                                              stderr=subprocess.STDOUT, start_new_session=True)
                    while active.poll() is None:
                        headroom()
                        try:
                            process = psutil.Process(active.pid)
                            peak = max(peak, sum(p.memory_info().rss for p in [process, *process.children(recursive=True)]))
                        except psutil.NoSuchProcess:
                            pass
                        if peak > budget["max_rss_gib"] * 2**30 or time.monotonic() - started > budget["job_seconds"]:
                            raise RuntimeError("Stage process tree exceeded its declared memory/time allocation")
                        time.sleep(1)
                if active.returncode != 0:
                    raise RuntimeError(f"Stage {index} exited {active.returncode}; inspect its preserved log")
                active = None
                item = dict(index=index, reused_completed=False, receipt=completed(root, plan, job),
                    seconds=time.monotonic() - started, peak_process_tree_rss_bytes=peak, log=source_record(log, root))
                done.append(item)
                write_json(attempt / f"{index:03d}-complete.json", item)
            result = dict(created_utc=timestamp(), status="completed", stages=done, plan=source_record(plan_path, root),
                          stage_count=len(plan["jobs"]), original_start=start["created_utc"], elapsed_seconds=headroom(),
                          role="reproduction_of_used_data; not another independent confirmation")
            write_json(attempt / "complete.json", result)
            write_json(control / "complete.json", result)
        except BaseException as exc:
            cleanup = terminate_stage(active) if active is not None else None
            write_json(attempt / "failure.json", dict(created_utc=timestamp(), error=repr(exc), completed=done,
                active_stage=job if "job" in locals() else None, cleanup=cleanup,
                preserve_outputs=True, automatic_retry=False))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("plan")
    for name in ("source-root", "raw-root", "input-configuration", "recipe", "resources", "basins", "output"):
        p.add_argument("--" + name, required=True)
    for action in ("inspect", "configure", "execute", "statistics"):
        p = sub.add_parser(action)
        p.add_argument("--source-root", required=True)
        p.add_argument("--plan", required=True)
        if action == "execute":
            p.add_argument("--resume", action="store_true")
            p.add_argument("--stop-after-stage", type=int,
                           help="Stop after a verified stage without resetting the original run clock")
    args = parser.parse_args()
    if args.action == "plan":
        value = create_plan(args.source_root, args.raw_root, args.input_configuration,
                            args.recipe, args.resources, args.basins, args.output)
        print(dict(status="planned", stages=len(value["jobs"]), model_execution_started=False))
    elif args.action == "inspect":
        root, path, value = load_plan(args.source_root, args.plan)
        resource = resource_spec(read_json(root / value["resources"]["path"]))
        print(dict(status="inspected", stages=len(value["jobs"]), role=value["role"],
                   execution_admitted=resource["execution_admitted"], numerical_values_loaded=False))
    elif args.action == "configure":
        configure(args.source_root, args.plan)
    elif args.action == "statistics":
        from retained_fusion_statistics_v1 import main as statistics
        statistics(args.source_root, args.plan)
    else:
        execute(args.source_root, args.plan, resume=args.resume, stop_after_stage=args.stop_after_stage)


if __name__ == "__main__":
    main()
