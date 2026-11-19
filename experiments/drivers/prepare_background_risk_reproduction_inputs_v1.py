"""Materialize a fresh local input replay from the already verified source recipe.

No downloads, observation decoding or model fits occur here. The newly admitted
scope is only stages 1--9; the complete 245-stage scientific graph is retained.
"""
import argparse
import ast
from collections import Counter
from copy import deepcopy
import importlib.metadata
from pathlib import Path
import platform
import shutil
import sys
import time

import psutil

CODE = Path(__file__).resolve().parents[1]
W = CODE.parent
sys.path.insert(0, str(CODE / "src"))
from runoff_response.io import read_json, sha256, source_record, timestamp, verify_records, write_json
from runoff_response.retained_fusion_inputs import CALENDARS, CONTRACT, local_path
from background_risk_reproduction_resources_v1 import resource_spec
import prepare_background_risk_source_bundle_v1 as closure

ENTRIES = ("reproduce_background_risk_v1", "configure_background_risk_reproduction_v1",
    "background_risk_reproduction_history_v1", "background_risk_reproduction_statistics_v1")


def copy_checked(source, target, expected=None):
    source, target = Path(source).resolve(), Path(target)
    if not source.is_file() or source.is_symlink():
        raise ValueError("Copy only regular, explicitly identified sources")
    before = dict(bytes=source.stat().st_size, sha256=sha256(source))
    if expected is not None and any(expected[k] != v for k, v in before.items()):
        raise ValueError(f"Source identity changed before copying {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    if target.stat().st_size != before["bytes"] or sha256(target) != before["sha256"]:
        raise ValueError(f"Copied identity differs: {target}")
    return before


def prepare(original_study, output):
    started = time.monotonic()
    study, out = Path(original_study).resolve(), Path(output).resolve()
    if not out.is_relative_to(W) or out == W or out.exists() or out.is_relative_to(CODE):
        raise ValueError("Use a new directory inside this research workspace, outside the code tree")
    if shutil.disk_usage(W).free < 20 * 2**30:
        raise RuntimeError("Insufficient disk headroom for the declared input reconstruction")
    recipe_root = study / "results/data-recipe-v1/recipe"
    recipe = read_json(recipe_root / "file-manifest.json")
    mapping = read_json(study / "results/data-recipe-v1/local-materialization-map.json")
    if (recipe.get("format") != "background_risk_public_data_recipe_v1"
            or recipe["external_files"] != 130 or recipe["bundled_files"] != 7
            or recipe["external_bytes"] > 512 * 2**20 or len(recipe["sites"]) != 60):
        raise ValueError("Keep the exact previously verified complete 60-basin public-source recipe")
    if mapping["recipe_manifest"] != source_record(recipe_root / "file-manifest.json", W):
        raise ValueError("The internal local map does not belong to this public recipe")
    original_design = read_json(study / "locks/scientific-design-v1.json")
    verify_records(original_design["sources"], W)
    previous = closure.ENTRYPOINTS
    try:
        closure.ENTRYPOINTS = ENTRIES
        modules, reached, edges, dynamic = closure.import_closure()
    finally:
        closure.ENTRYPOINTS = previous
    if dynamic:
        raise ValueError("Review unresolved dynamic imports before making a portable source package")
    selected = set(modules[name] for name in reached) | set((CODE / "src").rglob("*.py"))
    selected |= {CODE / "pyproject.toml", CODE / "requirements-tested.txt",
        CODE / "research/check_background_risk_reproduction_v1.py", Path(__file__), Path(closure.__file__)}
    if sum(p.stat().st_size for p in selected) > 16 * 2**20:
        raise ValueError("Unexpected source-package extent")
    out.mkdir(parents=True, exist_ok=False)
    source_copies = []
    for path in sorted(selected):
        target = out / "code" / path.relative_to(CODE)
        copied = copy_checked(path, target)
        if path.suffix == ".py":
            ast.parse(target.read_text(), filename=str(target))
        source_copies.append(dict(source=str(path.relative_to(W)), target=str(target.relative_to(out)), **copied))
    raw = out / "raw"
    by_target = {row["target"]: row for row in mapping["files"]}
    originals_root = Path(mapping["source_root"]).resolve()
    copied_raw = []
    for row in recipe["files"]:
        if row["bundled"]:
            source = local_path(recipe_root / "layout", row["path"])
        else:
            source_map = by_target[row["path"]]
            if any(source_map[k] != row[k] for k in ("bytes", "sha256")):
                raise ValueError("The internal source map differs from the published-identity recipe")
            source = local_path(originals_root, source_map["source"])
        target = local_path(raw, row["path"])
        copy_checked(source, target, row)
        copied_raw.append(source_record(target, out))
    provenance = out / "provenance"
    originals = {
        "scientific-design.json": study / "locks/scientific-design-v1.json",
        "effective-cohort.json": study / "locks/effective-cohort-v1.json",
        "reservation.json": study / "results/reservation-v1/report.json",
        "file-manifest.json": recipe_root / "file-manifest.json",
        "input-settings.example.json": recipe_root / "input-settings.example.json",
    }
    for name, path in originals.items():
        copy_checked(path, provenance / name)
    manifest_root = out / "manifests"
    manifest_root.mkdir()
    copy_checked(recipe_root / "public-sources.json", manifest_root / "public-sources.json")
    copied_code = [source_record(p, out) for p in sorted((out / "code").rglob("*.py"))]
    common_budget = dict(threads=2, inter_op_threads=1, planning_seconds=2700, training_seconds=3000,
        job_seconds=3300, max_rss_gib=3, min_available_gib=2.5, min_disk_gib=20)
    settings = read_json(recipe_root / "input-settings.example.json")
    settings["description"] = "Fresh reconstruction of the already evaluated 60-basin inputs; no new independent evidence"
    settings["execution"] = deepcopy(common_budget)
    write_json(manifest_root / "input-settings.json", settings)
    fields = ("format", "status", "primary", "base_scientific", "programme", "statistics", "reservation_rule",
        "adaptation_condition_ids", "maximum_extra_epochs", "later_values_require_common_seal",
        "required_external_early_gates", "schedule")
    design = {k: deepcopy(original_design[k]) for k in fields}
    design.update(created_utc=timestamp(), role="reproduction_of_used_data", independent_confirmation=False,
        original_scientific_design=source_record(provenance / "scientific-design.json", out),
        sources=copied_code+[source_record(provenance / "scientific-design.json", out)],
        resource_rule="Fresh finite allocation is declared separately; original execution clock is not reused")
    write_json(manifest_root / "scientific-design.json", design)
    cohort = read_json(provenance / "effective-cohort.json")
    cohort["reservation"] = source_record(provenance / "reservation.json", out)
    cohort["original_effective_cohort"] = source_record(provenance / "effective-cohort.json", out)
    cohort["scope"] = "The original early-only cohort is retained as provenance; these basins have now been evaluated"
    write_json(manifest_root / "effective-cohort.json", cohort)
    reservation = read_json(provenance / "reservation.json")
    by_site = {row["site"]: row for row in reservation["selection"]}
    if cohort["sites"] != recipe["sites"] or cohort["exclusions"]:
        raise ValueError("This replay must retain all actual 60 basins without post-result replacement")
    metadata = dict(sites=cohort["sites"], hucs=[by_site[s]["huc"] for s in cohort["sites"]],
        source=source_record(provenance / "reservation.json", out), role="reproduction_of_used_data")
    write_json(manifest_root / "basins.json", metadata)
    dependencies = copied_code+[source_record(p, out) for p in (
        provenance / "scientific-design.json", provenance / "reservation.json", provenance / "effective-cohort.json",
        manifest_root / "scientific-design.json", manifest_root / "effective-cohort.json",
        manifest_root / "public-sources.json", manifest_root / "input-settings.json")]
    configuration = dict(format="background_risk_reproduction_inputs_v1", role="reproduction_of_used_data",
        contract=deepcopy(CONTRACT), calendars=deepcopy(CALENDARS), output="inputs", sources=dependencies,
        memory_policy="observe_only", sources_manifest=source_record(manifest_root / "public-sources.json", out),
        input_settings=source_record(manifest_root / "input-settings.json", out),
        scientific_design=source_record(manifest_root / "scientific-design.json", out),
        reservation=source_record(provenance / "reservation.json", out),
        effective_cohort=source_record(manifest_root / "effective-cohort.json", out))
    write_json(manifest_root / "input-configuration.json", configuration)
    measured = dict(created_utc=timestamp(), platform=platform.platform(), python=sys.version,
        logical_cpus=psutil.cpu_count(), physical_cpus=psutil.cpu_count(logical=False),
        total_memory_bytes=psutil.virtual_memory().total, available_memory_bytes=psutil.virtual_memory().available,
        disk_free_bytes=shutil.disk_usage(out).free,
        packages={name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "torch", "psutil")})
    resource = dict(format="background_risk_reproduction_resources_v1", created_utc=timestamp(),
        execution_admitted=True, maximum_stage_index=9, memory_policy="observe_only",
        round_seconds=5400, estimated_scope_seconds=1800, maximum_artifact_bytes=2 * 2**30,
        neural_budget=deepcopy(common_budget), tree_budget=deepcopy(common_budget), background_budget=deepcopy(common_budget),
        analysis_budget=dict(threads=1, inter_op_threads=1, planning_seconds=900, training_seconds=1080,
            job_seconds=1200, max_rss_gib=2.75, min_available_gib=2.5, min_disk_gib=20),
        sources=dependencies, measured_environment=measured,
        execution_basis="User permits hour-scale local CPU work and explicitly requests direct continuation without a memory launch threshold. This new 90-minute input/configuration scope is separate from the completed 11-hour continuation allocation.",
        estimate_basis=dict(original_input_action_seconds=872.8088, allowance="30-minute estimate, 90-minute upper limit",
            no_neural_tree_or_background_stages_admitted=True, total_fitted_study_not_admitted=True),
        artifacts_scope="New inputs and programme outputs, excluding approximately 305 MiB of copied public raw sources")
    resource_spec(resource, require_admission=True)
    write_json(manifest_root / "resources.json", resource)
    for row in source_copies:
        if sha256(W / row["source"]) != row["sha256"]:
            raise ValueError("Original code changed during materialization")
    verify_records(original_design["sources"], W)
    report = dict(status="prepared", created_utc=timestamp(), seconds=time.monotonic()-started,
        role="reproduction_of_used_data", independent_confirmation=False, original_study=str(study),
        sources=source_copies, raw_files=copied_raw, raw_bytes=sum(r["bytes"] for r in copied_raw),
        source_bytes=sum(r["bytes"] for r in source_copies), static_local_modules=len(reached),
        entrypoints=list(ENTRIES), import_edges=edges, external_downloads_performed=False,
        copied_code_unchanged=True, original_frozen_sources_unchanged=True,
        copied_fitted_checkpoints=False, old_confirmation_clock_reused=False, execution_started=False,
        admitted_stage_prefix=[1, 9], full_reproduction_admitted=False, original_by_huc=dict(Counter(metadata["hucs"])),
        configuration=source_record(manifest_root / "input-configuration.json", out),
        resources=source_record(manifest_root / "resources.json", out))
    write_json(out / "materialization.json", report)
    print({k: report[k] for k in ("status", "seconds", "raw_bytes", "source_bytes", "static_local_modules", "admitted_stage_prefix")})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-study", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prepare(args.original_study, args.output)
