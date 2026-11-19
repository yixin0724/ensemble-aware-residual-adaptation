"""Create a fresh complete run from the paper repository and explicit local raw data.

This standard-library entry copies the fixed source package, verifies local raw
identities, and binds new paths/resources. It plans all 245 stages but never
starts a numerical worker. Execution admission is an explicit CLI choice.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

SCIENCE_FIELDS = ("format", "status", "primary", "base_scientific", "programme", "statistics", "reservation_rule",
    "adaptation_condition_ids", "maximum_extra_epochs", "later_values_require_common_seal",
    "required_external_early_gates", "schedule")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def local(root, value):
    relative = Path(value)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or path == root:
        raise ValueError("A declared file must be relative and inside its root")
    return path


def record(path, root):
    return dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size, sha256=digest(path))


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def checked_copy(source, target, expected):
    if (not source.is_file() or source.is_symlink() or source.stat().st_size != expected["bytes"]
            or digest(source) != expected["sha256"]):
        raise ValueError(f"A bundled source changed: {source.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    if target.stat().st_size != expected["bytes"] or digest(target) != expected["sha256"]:
        raise ValueError("A copied source differs from the bundle")


def initialize(bundle, raw_root, output, *, admit=False, estimated_hours=None, round_hours=24.,
               artifact_gib=32., memory_policy="observe_only"):
    begin = time.monotonic()
    bundle, raw, out = (Path(p).resolve() for p in (bundle, raw_root, output))
    if (out.exists() or not raw.is_dir() or not out.parent.is_dir()
            or any(out == p or out.is_relative_to(p) or p.is_relative_to(out) for p in (bundle, raw))):
        raise ValueError("Choose a new output directory separate from the bundle and prepared raw data")
    manifest = read(bundle / "repository-manifest.json")
    if manifest.get("format") != "ensemble_aware_runoff_repository_v1" or manifest.get("fitted_outputs_included") is not False:
        raise ValueError("Use the paper source repository and its fixed data recipe")
    if memory_policy not in {"observe_only", "enforce"}:
        raise ValueError("Declare an explicit memory policy")
    benchmark = read(bundle / "experiments/recipe/timing-reference.json")
    if estimated_hours is None:
        if admit:
            raise ValueError("For execution admission, supply a whole-run estimate for this machine")
        estimated_hours = benchmark["estimated_scope_seconds"] / 3600
    if (not all(math.isfinite(v) and v > 0 for v in (estimated_hours, round_hours, artifact_gib))
            or estimated_hours >= round_hours or round_hours * 3600 < 7201):
        raise ValueError("The finite full-scope time allocation must exceed its estimate and every worker limit")
    if admit and shutil.disk_usage(out.parent).free < (artifact_gib + 20) * 2**30:
        raise RuntimeError("Execution admission requires space for the artifact allocation and 20 GiB headroom")
    names = [r["path"] for r in manifest["files"]]
    if len(names) != len(set(names)) or sum(r["bytes"] for r in manifest["files"]) > 16 * 2**20:
        raise ValueError("Unexpected portable package size or duplicate paths")
    for row in manifest["files"]:
        p = local(bundle, row["path"])
        if not p.is_file() or p.stat().st_size != row["bytes"] or digest(p) != row["sha256"]:
            raise ValueError("Repository identity check failed: " + row["path"])
    recipe = read(bundle / "experiments/recipe/file-manifest.json")
    if recipe["external_files"] != 130 or recipe["bundled_files"] != 7 or len(recipe["sites"]) != 60:
        raise ValueError("Retain the complete fixed public-input recipe")
    checked_raw = []
    for row in recipe["files"]:
        p = local(raw, row["path"])
        if not p.is_file() or p.stat().st_size != row["bytes"] or digest(p) != row["sha256"]:
            raise ValueError("Missing or changed local raw input: " + row["path"])
        checked_raw.append({k: row[k] for k in ("path", "bytes", "sha256")})
    out.mkdir(exist_ok=False)
    try:
        copied = []
        for row in manifest["files"]:
            name = row["path"]
            if name.startswith("experiments/drivers/"):
                destination = out / "code/research" / name.removeprefix("experiments/drivers/")
            elif (name.startswith(("src/", "third_party/licenses/")) or name in {
                    "scripts/rebuild_historical.py", "pyproject.toml", "README.md",
                    "requirements-tested.txt", "LICENSE", "NOTICE"}):
                destination = out / "code" / name
            elif name.startswith("experiments/recipe/provenance/"):
                destination = out / "provenance" / Path(name).name
            elif name in ("experiments/recipe/public-sources.json", "experiments/recipe/timing-reference.json"):
                destination = out / "manifests" / Path(name).name
            elif name == "scripts/prepare_run.py":
                destination = out / "provenance/prepare-run.py"
            else:
                continue
            checked_copy(local(bundle, name), destination, row)
            copied.append(record(destination, out))
        code = out / "code"
        python_sources = [record(p, out) for p in sorted(code.rglob("*.py"))]
        if len(python_sources) != manifest["python_files"]:
            raise ValueError("The full frozen Python source set was not copied")
        neural = dict(threads=2, inter_op_threads=1, planning_seconds=6300, training_seconds=6600,
            job_seconds=7200, max_rss_gib=3, min_available_gib=2.5, min_disk_gib=20)
        regular = dict(threads=2, inter_op_threads=1, planning_seconds=2700, training_seconds=3000,
            job_seconds=3300, max_rss_gib=3, min_available_gib=2.5, min_disk_gib=20)
        statistics = dict(threads=1, inter_op_threads=1, planning_seconds=900, training_seconds=1080,
            job_seconds=1200, max_rss_gib=2.75, min_available_gib=2.5, min_disk_gib=20)
        manifests = out / "manifests"
        settings = read(bundle / "experiments/recipe/input-settings.example.json")
        settings.update(description="Fresh replay of the fixed already evaluated 60-basin study", execution=deepcopy(regular))
        write(manifests / "input-settings.json", settings)
        original = read(out / "provenance/scientific-design.json")
        design = {key: deepcopy(original[key]) for key in SCIENCE_FIELDS}
        design.update(created_utc=stamp(), role="reproduction_of_used_data", independent_confirmation=False,
            original_scientific_design=record(out / "provenance/scientific-design.json", out),
            sources=python_sources + [record(out / "provenance/scientific-design.json", out)],
            resource_rule="This newly generated resource declaration and first start belong only to this fresh run")
        write(manifests / "scientific-design.json", design)
        reservation_path = out / "provenance/reservation.json"
        reservation = read(reservation_path)
        cohort = read(out / "provenance/effective-cohort.json")
        cohort.update(reservation=record(reservation_path, out),
            original_effective_cohort=record(out / "provenance/effective-cohort.json", out),
            scope="Original early-only selection retained as provenance; the present use is reproduction on evaluated basins")
        if cohort["sites"] != recipe["sites"] or cohort["exclusions"]:
            raise ValueError("Retain all 60 actual basins without post-result replacement")
        write(manifests / "effective-cohort.json", cohort)
        by_site = {row["site"]: row for row in reservation["selection"]}
        write(manifests / "basins.json", dict(sites=cohort["sites"], hucs=[by_site[s]["huc"] for s in cohort["sites"]],
            source=record(reservation_path, out), role="reproduction_of_used_data"))
        dependencies = python_sources + [record(p, out) for p in sorted((out / "provenance").iterdir()) if p.is_file()]
        dependencies += [record(p, out) for p in sorted(manifests.iterdir()) if p.is_file()]
        # These constants are copied from the input recipe, then checked by the
        # unchanged runtime when it plans all 245 stages.
        contract = read(bundle / "experiments/recipe/input-contract.json")
        configuration = dict(format="background_risk_reproduction_inputs_v1", role="reproduction_of_used_data",
            contract=contract["contract"], calendars=contract["calendars"], output="inputs", sources=dependencies,
            memory_policy=memory_policy, sources_manifest=record(manifests / "public-sources.json", out),
            input_settings=record(manifests / "input-settings.json", out),
            scientific_design=record(manifests / "scientific-design.json", out),
            reservation=record(reservation_path, out), effective_cohort=record(manifests / "effective-cohort.json", out))
        write(manifests / "input-configuration.json", configuration)
        measured = dict(created_utc=stamp(), platform=platform.platform(), python=sys.version,
            logical_cpus=os.cpu_count(), disk_free_bytes=shutil.disk_usage(out).free,
            memory_policy=memory_policy, estimates_must_be_validated_for_this_machine=True)
        resources = dict(format="background_risk_reproduction_resources_v1", created_utc=stamp(),
            execution_admitted=admit, maximum_stage_index=245, memory_policy=memory_policy,
            round_seconds=int(round_hours * 3600), estimated_scope_seconds=estimated_hours * 3600,
            maximum_artifact_bytes=int(artifact_gib * 2**30), neural_budget=neural, tree_budget=deepcopy(regular),
            background_budget=deepcopy(regular), analysis_budget=statistics, sources=dependencies,
            measured_environment=measured, execution_basis=(
                "The caller explicitly passed --admit and supplied a finite whole-run estimate for this machine."
                if admit else "Prepared for plan inspection only; the caller has not admitted numerical execution."),
            estimate_basis=dict(reference=record(manifests / "timing-reference.json", out),
                caller_estimated_hours=estimated_hours, portable_reference_is_not_a_measurement_of_this_machine=True),
            artifacts_scope="New inputs and programme outputs only; raw files remain in the explicitly supplied read-only directory")
        write(manifests / "resources.json", resources)
        control = out / "preparation"
        control.mkdir()
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
            OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        for name in ("TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR", "HF_HOME", "TORCH_HOME"):
            path = out / "runtime-cache" / name.lower()
            path.mkdir(parents=True, exist_ok=True)
            env[name] = str(path)
        driver = code / "research/reproduce_background_risk_v1.py"
        commands = [[sys.executable, "-B", str(driver), "plan", "--source-root", str(out), "--raw-root", str(raw),
            "--input-configuration", "manifests/input-configuration.json", "--resources", "manifests/resources.json",
            "--basins", "manifests/basins.json", "--output", "programme"],
            [sys.executable, "-B", str(driver), "inspect", "--source-root", str(out), "--plan", "programme/plan.json"]]
        checks = []
        for index, command in enumerate(commands, 1):
            result = subprocess.run(command, cwd=out, env=env, capture_output=True, text=True, timeout=120)
            (control / f"{index:02d}.stdout.txt").write_text(result.stdout)
            (control / f"{index:02d}.stderr.txt").write_text(result.stderr)
            checks.append(dict(command=command, returncode=result.returncode))
            if result.returncode:
                raise RuntimeError(f"Plan preparation check {index} failed; inspect preparation logs")
        plan = read(out / "programme/plan.json")
        if len(plan["jobs"]) != 245 or plan["schedule"]["common_seal_index"] != 188:
            raise ValueError("The generated plan changed the complete scientific scope")
        if (out / "programme/execution").exists() or (out / "inputs").exists():
            raise ValueError("Planning unexpectedly began a numerical stage")
        result = dict(status="prepared", created_utc=stamp(), seconds=time.monotonic()-begin,
            role="reproduction_of_used_data", independent_confirmation=False, execution_admitted=admit,
            numerical_execution_started=False, scientific_stages=245, common_seal_index=188,
            raw_root=str(raw), checked_raw_files=checked_raw, raw_arrays_decoded=False,
            bundle_manifest_sha256=digest(bundle / "repository-manifest.json"), copied_files=copied,
            resources=record(manifests / "resources.json", out), plan=record(out / "programme/plan.json", out),
            checks=checks, prior_clocks_or_fitted_outputs_copied=False)
        write(out / "preparation/report.json", result)
        print({k: result[k] for k in ("status", "scientific_stages", "common_seal_index", "execution_admitted", "numerical_execution_started", "seconds")}, flush=True)
        return result
    except BaseException as exc:
        write(out / "preparation-failure.json", dict(created_utc=stamp(), error=repr(exc), partial_outputs_preserved=True,
                                                   numerical_workers_not_requested=True))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--admit", action="store_true")
    parser.add_argument("--estimated-hours", type=float)
    parser.add_argument("--round-hours", type=float, default=24.)
    parser.add_argument("--artifact-gib", type=float, default=32.)
    parser.add_argument("--memory-policy", choices=("observe_only", "enforce"), default="observe_only")
    args = parser.parse_args()
    initialize(args.bundle, args.raw_root, args.output, admit=args.admit, estimated_hours=args.estimated_hours,
               round_hours=args.round_hours, artifact_gib=args.artifact_gib, memory_policy=args.memory_policy)
