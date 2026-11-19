"""Plan and execute an explicit, fresh replay of the complete 60-basin study.

The full graph always has 245 stages. Resource declarations may admit only a
prefix for input validation; completing that prefix is not a complete replay.
Every run owns its paths, clock, process group and source-bound receipts.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
from runoff_response.io import read_json, sha256, source_record, timestamp, verify_records, write_json
from runoff_response.prepared_tree_study import unique_records
from runoff_response.retained_fusion_inputs import local_path
from background_risk_confirmation_jobs_v1 import build_jobs, validate_jobs
from background_risk_confirmation_program_v3 import build as programme
from background_risk_confirmation_statistics_v2 import STATISTICAL_CONTRACT
from background_risk_reproduction_inputs_v1 import BackgroundRiskReproductionInputs
from background_risk_reproduction_resources_v1 import BUDGETS, memory_scope, resource_spec
from reproduce_retained_fusion_v1 import terminate_stage

FORMAT = "background_risk_reproduction_run_v1"
ROLE = "reproduction_of_used_data"


def code_sources():
    return [path for path in sorted(CODE.rglob("*.py")) if "__pycache__" not in path.parts]


def create_plan(source_root, raw_root, input_configuration, resources, basins, output):
    root = Path(source_root).resolve()
    inputs = BackgroundRiskReproductionInputs(root, input_configuration, raw_root, progress=None)
    paths = {name: local_path(root, value) for name, value in dict(
        input_configuration=input_configuration, resources=resources, basins=basins).items()}
    resource = resource_spec(read_json(paths["resources"]))
    for record in resource["sources"] + inputs.design["sources"]:
        local_path(root, record["path"])
    verify_records(resource["sources"] + inputs.design["sources"], root)
    metadata = read_json(paths["basins"])
    design, seeds = inputs.design, inputs.design["base_scientific"]["seeds"]
    if (design["programme"] != programme(seeds) or design["statistics"] != STATISTICAL_CONTRACT
            or metadata.get("sites") != inputs.sites or len(metadata.get("hucs", [])) != len(inputs.sites)
            or resource["memory_policy"] != inputs.plan["memory_policy"]):
        raise ValueError("Retain the complete method, metric, basin order and resource-policy identity")
    if any(not isinstance(h, str) or len(h) != 2 or not h.isdigit() for h in metadata["hucs"]):
        raise ValueError("HUC labels must retain their two-digit form")
    if inputs.budget.job_seconds > resource["round_seconds"] or inputs.budget.min_disk_gib < 20:
        raise ValueError("Input resources exceed the admitted round or omit disk headroom")
    out = local_path(root, output)
    protected = [CODE, inputs.out, inputs.raw_root, *paths.values()]
    if out == root or any(path == out or path.is_relative_to(out) or out.is_relative_to(path) for path in protected):
        raise ValueError("Keep new model outputs separate from inputs, source files and raw files")
    python_sources = [source_record(path, root) for path in code_sources()]
    sources = unique_records(python_sources + inputs.plan["sources"] + resource["sources"] + design["sources"] +
        [source_record(path, root) for path in paths.values()] +
        [inputs.plan[key] for key in ("scientific_design", "reservation", "effective_cohort", "sources_manifest", "input_settings")])
    jobs = build_jobs(design["base_scientific"], inputs.plan["output"], output)
    schedule = validate_jobs(jobs, seeds)
    if schedule["total_stages"] != 245 or schedule["common_seal_index"] != 188:
        raise ValueError("Retain the complete original graph and common-seal position")
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(format=FORMAT, created_utc=timestamp(), role=ROLE, independent_confirmation=False,
        raw_root=str(inputs.raw_root), output=output, sources=sources, code_sources=python_sources,
        **{name: source_record(path, root) for name, path in paths.items()},
        input_output=inputs.plan["output"], early_bundle=inputs.plan["output"] + "/early-bundle.json",
        later_bundle=inputs.plan["output"] + "/later-bundle.json", jobs=jobs, schedule=schedule, seeds=seeds,
        scientific_design=inputs.plan["scientific_design"],
        configurations={name: output + "/configuration/" + name + ".json" for name in
                        ("mixed", "tree", "fusion", "background", "metric", "allocation")},
        roots={name: output + "/" + name for name in ("neural", "tree", "fusion", "background")},
        old_confirmation_clock_reused=False, old_fitted_outputs_reused=False, execution_started=False)
    write_json(out / "plan.json", plan)
    return plan


def load_plan(source_root, relative):
    root = Path(source_root).resolve()
    path = local_path(root, relative)
    plan = read_json(path)
    if plan.get("format") != FORMAT or plan.get("role") != ROLE or plan.get("independent_confirmation") is not False:
        raise ValueError("Use the explicit used-data replay plan")
    for item in plan["sources"]:
        local_path(root, item["path"])
    verify_records(plan["sources"], root)
    if [source_record(p, root) for p in code_sources()] != plan["code_sources"]:
        raise ValueError("The runnable source-file set changed after planning")
    design = read_json(local_path(root, plan["scientific_design"]["path"]))
    if (plan["jobs"] != build_jobs(design["base_scientific"], plan["input_output"], plan["output"])
            or validate_jobs(plan["jobs"], plan["seeds"]) != plan["schedule"]):
        raise ValueError("The original complete scientific sequence changed")
    return root, path, plan


def completed(root, plan, job):
    path = local_path(root, job["receipt"])
    value = read_json(path)
    if value.get("status") != "completed":
        raise ValueError("A numerical completion receipt is incomplete")
    for field in ("outputs", "sources"):
        for record in value.get(field, []):
            local_path(root, record["path"])
        verify_records(value.get(field, []), root)
    kind = job["kind"]
    if kind in ("inputs", "configuration"):
        if (value.get("input_configuration_sha256") != plan["input_configuration"]["sha256"]
                or value.get("role") != ROLE or value.get("independent_confirmation") is not False):
            raise ValueError("Input/configuration completion belongs to another replay")
    elif kind in ("neural", "tree", "fusion", "background"):
        key = "mixed" if kind == "neural" else kind
        expected = sha256(local_path(root, plan["configurations"][key]))
        if value.get("configuration_sha256") != expected:
            raise ValueError("A completed numerical stage belongs to another configuration")
        if kind == "background" and (value.get("role") != ROLE or value.get("independent_confirmation") is not False):
            raise ValueError("Background replay receipts must retain their non-independent role")
        if job["action"].startswith("repeat-"):
            report = read_json(path.parent / "report.json")
            if report.get("status") != "completed" or report.get("configuration_sha256") != expected:
                raise ValueError("A repeat lacks its corresponding numerical result")
            verify_records(report.get("outputs", []), root)
    elif kind == "analysis":
        if (value.get("role") != ROLE or value.get("independent_confirmation") is not False
                or value.get("actual_bootstrap") != STATISTICAL_CONTRACT["bootstrap"]
                or value.get("systems") != 58):
            raise ValueError("The final replay must retain the full statistical contract and evidence role")
    else:
        raise ValueError("Unknown stage kind")
    return source_record(path, root)


def worker(root, plan, job, *, resume=False):
    kind, action = job["kind"], job["action"]
    configs, roots, later = plan["configurations"], plan["roots"], plan["later_bundle"]
    resources = resource_spec(read_json(root / plan["resources"]["path"]), require_admission=True)
    if kind == "inputs":
        inputs = BackgroundRiskReproductionInputs(root, plan["input_configuration"]["path"], plan["raw_root"])
        inputs.run(action, mixed_configuration=configs["mixed"], neural_output=roots["neural"])
    elif kind == "configuration":
        from configure_background_risk_reproduction_v1 import configure
        configure(root, plan["input_configuration"]["path"], plan["raw_root"],
                  plan["resources"]["path"], plan["basins"]["path"], plan["output"])
    elif kind in ("neural", "tree", "fusion"):
        from threadpoolctl import threadpool_limits
        from runoff_response.execution import set_threads
        from run_background_risk_base_study_v1 import bound_study
        key = "mixed" if kind == "neural" else kind
        options = (dict(output=roots["neural"], resume=resume) if kind == "neural" else
                   dict(allocation=configs["allocation"]) if kind == "tree" else {})
        with bound_study(root, configs[key], configs["metric"], kind=kind, **options) as study:
            budget = study.budget if kind == "neural" else study.mixed.budget
            if kind != "neural":
                set_threads(budget)
            with threadpool_limits(limits=budget.threads):
                if kind == "neural":
                    study.run(action, family=job.get("family"), recipe=job.get("recipe"), seed=job.get("seed"),
                              later_bundle=later if action in ("predict", "repeat-predict") else None)
                elif kind == "tree":
                    if action in ("fit", "repeat-refit"):
                        study.fit(job["phase"], job["lead"], job["role"], repeat=action == "repeat-refit")
                    elif action in ("predict", "repeat-predict"):
                        study.predict(later, repeat=action == "repeat-predict")
                    elif action in ("select", "seal"):
                        getattr(study, action)()
                    else:
                        raise ValueError("Unknown tree action")
                elif action == "select":
                    study.select()
                elif action == "evaluate":
                    study.evaluate(later)
                else:
                    raise ValueError("Unknown fusion action")
    elif kind == "background":
        import torch
        from runoff_response.execution import set_threads
        from background_risk_reproduction_study_v1 import BackgroundRiskReproductionStudy
        study = BackgroundRiskReproductionStudy(root, configs["background"], resume=resume)
        set_threads(study.budget)
        torch.use_deterministic_algorithms(True)
        if action == "prepare":
            study.prepare(job["phase"])
        elif action == "fit":
            study.fit(job["condition"])
        elif action == "select":
            study.select()
        elif action == "refit":
            study.refit(job["group"], repeat=job.get("repeat", False))
        elif action == "feedback":
            study.feedback(job["phase"], job["group"], job["seed"],
                           later_bundle=later if job["phase"] == "development" else None,
                           repeat=job.get("repeat", False))
        elif action == "bias":
            study.bias(job["phase"])
        elif action == "seal":
            study.seal()
        elif action == "evaluate":
            study.evaluate(later)
        else:
            raise ValueError("Unknown background action")
    elif kind == "analysis":
        from background_risk_reproduction_statistics_v1 import analyze
        analyze(root, configs["background"], later, plan["basins"]["path"], job["folder"],
                analysis_budget=resources["analysis_budget"])
    else:
        raise ValueError("Unknown worker kind")


def verify_worker_scope(root, plan_path, plan, index):
    resources = resource_spec(read_json(root / plan["resources"]["path"]), require_admission=True)
    if type(index) is not int or not 1 <= index <= resources["maximum_stage_index"]:
        raise ValueError("The requested worker is outside the admitted prefix")
    control = root / plan["output"] / "execution"
    start = read_json(control / "started.json")
    if start.get("plan") != source_record(plan_path, root):
        raise ValueError("The worker does not belong to this run's original start")
    elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(start["created_utc"])).total_seconds()
    if elapsed >= resources["round_seconds"]:
        raise TimeoutError("The replay's original scope allocation has elapsed")
    if index > 1:
        previous = read_json(control / "stages" / f"{index-1:03d}.json")
        if (previous.get("index") != index-1 or previous.get("plan") != source_record(plan_path, root)
                or previous.get("job") != plan["jobs"][index-2]
                or previous.get("receipt") != completed(root, plan, plan["jobs"][index-2])):
            raise ValueError("The preceding stage is missing or belongs to another run")
    return resources


def execute(source_root, relative, *, resume=False, stop_after_stage=None):
    root, plan_path, plan = load_plan(source_root, relative)
    resources = resource_spec(read_json(root / plan["resources"]["path"]), require_admission=True)
    maximum = resources["maximum_stage_index"]
    if stop_after_stage is not None and (type(stop_after_stage) is not int or not 1 <= stop_after_stage <= maximum):
        raise ValueError("Checkpoint must lie within the admitted prefix")
    limit = maximum if stop_after_stage is None else stop_after_stage
    output, input_output = root / plan["output"], root / plan["input_output"]
    control = output / "execution"
    control.mkdir(parents=True, exist_ok=True)
    plan_record = source_record(plan_path, root)
    with (control / "execution.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start_path = control / "started.json"
        if start_path.exists():
            start = read_json(start_path)
            if not resume or start.get("plan") != plan_record:
                raise ValueError("Use explicit resume with this run's unchanged plan and clock")
        else:
            if resume:
                raise ValueError("There is no replay execution to resume")
            start = dict(created_utc=timestamp(), plan=plan_record, role=ROLE,
                         independent_confirmation=False, maximum_stage_index=maximum)
            write_json(start_path, start)
        begin = datetime.fromisoformat(start["created_utc"])
        attempt = control / "attempts" / str(time.time_ns())
        attempt.mkdir(parents=True, exist_ok=False)
        (control / "stages").mkdir(exist_ok=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        for name in ("TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR", "TORCH_HOME"):
            folder = output / "runtime-cache" / name.lower()
            folder.mkdir(parents=True, exist_ok=True)
            env[name] = str(folder)
        active, done = None, []
        last_size_check, size = 0., 0

        def headroom(budget, *, force_size=False):
            nonlocal last_size_check, size
            elapsed = (datetime.now(timezone.utc) - begin).total_seconds()
            if elapsed >= resources["round_seconds"]:
                raise TimeoutError("The original fresh replay allocation has elapsed")
            available = psutil.virtual_memory().available
            if resources["memory_policy"] == "enforce" and available < budget["min_available_gib"] * 2**30:
                raise RuntimeError("Available memory is below the declared enforced limit")
            disk = shutil.disk_usage(root).free
            if disk < budget["min_disk_gib"] * 2**30:
                raise RuntimeError("Insufficient declared disk headroom")
            if force_size or time.monotonic() - last_size_check >= 30:
                size = sum(p.stat().st_size for folder in (output, input_output)
                           if folder.exists() for p in folder.rglob("*") if p.is_file() and not p.is_symlink())
                last_size_check = time.monotonic()
            if size > resources["maximum_artifact_bytes"]:
                raise RuntimeError("The complete new artifact allocation was exceeded")
            return elapsed, available, disk

        try:
            for index, job in enumerate(plan["jobs"][:limit], 1):
                kind = job["kind"]
                key = {"tree": "tree_budget", "background": "background_budget", "analysis": "analysis_budget"}.get(kind, "neural_budget")
                budget = resources[key]
                if kind == "inputs":
                    input_plan = read_json(root / plan["input_configuration"]["path"])
                    budget = read_json(root / input_plan["input_settings"]["path"])["execution"]
                headroom(budget)
                stage_file = control / "stages" / f"{index:03d}.json"
                if stage_file.exists():
                    value = read_json(stage_file)
                    if (value.get("plan") != plan_record or value.get("index") != index or value.get("job") != job
                            or value.get("receipt") != completed(root, plan, job)):
                        raise ValueError("A saved replay stage changed")
                    done.append(value)
                    continue
                if (root / job["receipt"]).exists():
                    raise ValueError("An untracked numerical receipt exists; audit the interruption before recovery")
                failed_attempts = []
                for path in (control / "attempts").glob("*/failure.json"):
                    failure = read_json(path)
                    if failure.get("active_index") == index:
                        failed_attempts.append(path)
                if failed_attempts and not (resume and job["recoverable"]):
                    raise RuntimeError("Diagnose the preserved failed non-recoverable stage before a fresh replay")
                argv = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--source-root", str(root),
                        "--plan", relative, "--index", str(index)]
                if failed_attempts:
                    argv.append("--resume")
                log = attempt / f"{index:03d}.log"
                print(dict(index=index, total=245, admitted_through=maximum, kind=kind, action=job["action"]), flush=True)
                started, peak = time.monotonic(), 0
                _, minimum, disk = headroom(budget)
                with log.open("xb") as stream:
                    active = subprocess.Popen(argv, cwd=root, env=env, stdout=stream,
                                              stderr=subprocess.STDOUT, start_new_session=True)
                    while active.poll() is None:
                        _, available, free = headroom(budget)
                        minimum, disk = min(minimum, available), min(disk, free)
                        rss = psutil.Process().memory_info().rss
                        try:
                            rss += psutil.Process(active.pid).memory_info().rss
                        except psutil.NoSuchProcess:
                            pass
                        peak = max(peak, rss)
                        if resources["memory_policy"] == "enforce" and rss > budget["max_rss_gib"] * 2**30:
                            raise RuntimeError("Parent and worker RSS exceeded the declared limit")
                        if time.monotonic() - started > budget["job_seconds"]:
                            raise TimeoutError("The owned worker exceeded its time allocation")
                        time.sleep(1)
                if active.returncode:
                    raise RuntimeError(f"Stage {index} exited {active.returncode}; inspect its preserved log")
                active = None
                value = dict(status="completed", index=index, job=job, plan=plan_record,
                    receipt=completed(root, plan, job), seconds=time.monotonic()-started,
                    peak_parent_worker_rss_bytes=peak, minimum_available_bytes=minimum, minimum_disk_bytes=disk,
                    memory_policy=resources["memory_policy"],
                    memory_scope="parent and direct owned worker; historical children retain their own guards",
                    log=source_record(log, root), role=ROLE, independent_confirmation=False)
                headroom(budget, force_size=True)
                write_json(stage_file, value)
                done.append(value)
            headroom(budget, force_size=True)
            full = limit == len(plan["jobs"])
            result = dict(status="completed" if full else "scope_completed" if limit == maximum else "checkpoint_reached",
                created_utc=timestamp(), plan=plan_record, role=ROLE, independent_confirmation=False,
                completed_stage_count=len(done), complete_scientific_stages=245, maximum_admitted_stage=maximum,
                last_stage=limit, next_stage=None if full else limit+1,
                full_reproduction_completed=full, original_start=start["created_utc"],
                elapsed_seconds=(datetime.now(timezone.utc)-begin).total_seconds(), stages=done)
            write_json(attempt / "complete.json", result)
            write_json(control / "latest-completion.json", result, replace=True)
            print({k: result[k] for k in ("status", "completed_stage_count", "full_reproduction_completed", "elapsed_seconds")}, flush=True)
            return result
        except BaseException as exc:
            cleanup = terminate_stage(active) if active is not None else None
            write_json(attempt / "failure.json", dict(created_utc=timestamp(), error=repr(exc), plan=plan_record,
                active_index=index if "index" in locals() else None, completed_stage_count=len(done),
                cleanup=cleanup, outputs_preserved=True, automatic_retry=False))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    p = commands.add_parser("plan")
    for name in ("source-root", "raw-root", "input-configuration", "resources", "basins", "output"):
        p.add_argument("--" + name, required=True)
    for action in ("inspect", "execute", "worker"):
        p = commands.add_parser(action)
        p.add_argument("--source-root", required=True)
        p.add_argument("--plan", required=True)
        if action in ("execute", "worker"):
            p.add_argument("--resume", action="store_true")
        if action == "execute":
            p.add_argument("--stop-after-stage", type=int)
        if action == "worker":
            p.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    if args.action == "plan":
        value = create_plan(args.source_root, args.raw_root, args.input_configuration, args.resources, args.basins, args.output)
        print(dict(status="planned", stages=len(value["jobs"]), execution_started=False))
    elif args.action == "inspect":
        root, _, plan = load_plan(args.source_root, args.plan)
        resource = resource_spec(read_json(root / plan["resources"]["path"]))
        print(dict(status="inspected", role=ROLE, stages=245, common_seal=188,
                   execution_admitted=resource["execution_admitted"], maximum_stage_index=resource["maximum_stage_index"]))
    elif args.action == "worker":
        root, plan_path, plan = load_plan(args.source_root, args.plan)
        resources = verify_worker_scope(root, plan_path, plan, args.index)
        with memory_scope(resources["memory_policy"]):
            worker(root, plan, plan["jobs"][args.index-1], resume=args.resume)
    else:
        execute(args.source_root, args.plan, resume=args.resume, stop_after_stage=args.stop_after_stage)


if __name__ == "__main__":
    main()
