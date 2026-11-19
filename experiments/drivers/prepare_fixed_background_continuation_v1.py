"""Audit early checkpoints and coordinates without new model forward or fitting.

Only existing train/selection metadata and cached regional predictions are
read. This prepares a conditional finite experiment; it does not authorize a
training run or treat reused 2008 choices as independent evidence.
"""
import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from runoff_response.fixed_background_continuation import configure_trainable
from runoff_response.io import ResourceGuard, read_json, source_record, timestamp, write_json
from runoff_response.prepared_input_bundle import PreparedInputBundle
from runoff_response.prepared_residual_runtime import PreparedResidualRuntime
from runoff_response.zero_safe_basin_score import CRITERION


FAMILIES = ("conditional_C", "projected_point_R", "projected_point_Z",
            "entity_film_huber", "ref_cmal")
IDENTITY = ("issue", "target_date", "site_index")


class Sources:
    def __init__(self, root):
        self.root, self.records = root, {}

    def path(self, value):
        path = (self.root / value).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("All sources must stay in the declared workspace")
        return path

    def add(self, value, expected=None):
        path = self.path(value)
        record = source_record(path, self.root)
        if expected is not None and (record["sha256"] != expected["sha256"]
                or ("bytes" in expected and record["bytes"] != expected["bytes"])):
            raise ValueError(f"Source identity changed: {path}")
        if record["path"] in self.records and self.records[record["path"]] != record:
            raise ValueError("A source changed during the audit")
        self.records[record["path"]] = record
        return path, record

    def read(self, value, expected=None):
        path, record = self.add(value, expected)
        return read_json(path), record


def array_identity(value):
    value = np.ascontiguousarray(value)
    return dict(shape=list(value.shape), dtype=value.dtype.str,
                sha256=hashlib.sha256(memoryview(value.view(np.uint8))).hexdigest())


def coordinate_review(sources, path, expected, floor, site_count, bounds, *, paired):
    path, record = sources.add(path, expected)
    # Deliberately do not open y or q90 in this interface-only review.
    with np.load(path, allow_pickle=False) as archive:
        ds = {key: archive[key] for key in (*IDENTITY, "scale", "original_scale")}
    issue, target, site = (ds[key] for key in IDENTITY)
    if (issue.dtype != np.dtype("datetime64[D]") or target.dtype != issue.dtype
            or target.shape != (len(issue), 2) or site.shape != issue.shape
            or not np.array_equal(np.unique(site), np.arange(site_count))
            or not np.array_equal(target, issue[:, None] + np.array([1, 7], dtype="timedelta64[D]"))):
        raise ValueError("Invalid row, basin, or lead identity")
    if paired:
        if (target.min() < np.datetime64(bounds["target_start"])
                or target.max() >= np.datetime64(bounds["target_stop"])
                or (target + np.timedelta64(2, "D")).max() > np.datetime64(bounds["mature_through"])):
            raise ValueError("Fitting dates cross the declared early boundary")
    elif (issue.min() < np.datetime64(bounds["issue_start"])
          or issue.max() >= np.datetime64(bounds["issue_stop"])):
        raise ValueError("Selection issues cross the declared early boundary")
    original, scale = ds["original_scale"], ds["scale"]
    if (original.shape != target.shape or scale.shape != target.shape
            or not np.isfinite(original).all() or (original <= 0).any()):
        raise ValueError("Invalid historical scale dimensions or values")
    np.testing.assert_array_equal(scale, np.maximum(original, floor))
    by_site = []
    for i in range(site_count):
        take = site == i
        for key in ("scale", "original_scale"):
            np.testing.assert_array_equal(ds[key][take], np.broadcast_to(ds[key][take][0], ds[key][take].shape))
        by_site.append(dict(index=i, rows=int(take.sum()), scale=scale[take][0].tolist(),
                            original_scale=original[take][0].tolist(),
                            floor_active=(original[take][0] < floor).tolist()))
    return ds, dict(source=record, rows=len(issue), issue_start=str(issue.min()),
        issue_end=str(issue.max()), target_start=str(target.min()), target_end=str(target.max()),
        latest_target_maturity=str((target + np.timedelta64(2, "D")).max()),
        scale_matches_floored_history_exactly=True, by_site=by_site,
        arrays={k:array_identity(v) for k,v in ds.items()})


def prepare(root, configuration, selection_root, output, guard):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not output.is_relative_to(root) or output.exists():
        raise ValueError("Use a new output directory inside the declared workspace")
    output.mkdir(parents=True)
    sources = Sources(root)
    config, config_record = sources.read(configuration)
    if (len(config["seeds"]) != 3 or len(set(config["seeds"])) != 3
            or config["subset_indices"] or not set(FAMILIES) <= set(config["families"])):
        raise ValueError("Retain all rows, three seeds, and the declared five sources")
    bundle_spec, bundle_record = sources.read(config["early_bundle"]["path"], config["early_bundle"])
    if set(bundle_spec["grids"]) != {"selection"}:
        raise ValueError("The preparation must not expose a later grid")
    bundle = PreparedInputBundle(root, bundle_spec)
    for entry in (bundle_spec["training"], bundle_spec["scales"], bundle_spec["grids"]["selection"]):
        sources.add(Path(entry["directory"]) / "manifest.json", {"sha256":entry["manifest_sha256"]})
    train_manifest = bundle.training_manifest
    response_sha = train_manifest["early_preprocessing"]["response_preprocessing"]
    matches = [r for r in train_manifest["sources"] if r["sha256"] == response_sha]
    if len(matches) != 1:
        raise ValueError("The frozen response preprocessing must have one source")
    response, response_record = sources.read(matches[0]["path"], matches[0])
    floor = response["loss_scale_floor"]
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("The historical loss-scale floor must be positive")
    phase = train_manifest["phases"]["train"]
    train, train_review = coordinate_review(sources, bundle.training / phase["path"], phase,
        floor, len(bundle.sites), bundle_spec["training"]["phases"]["train"], paired=True)
    entry = bundle_spec["grids"]["selection"]
    grid_manifest, _ = sources.read(Path(entry["directory"]) / "manifest.json")
    grid, grid_review = coordinate_review(sources, grid_manifest["data"]["path"], grid_manifest["data"],
        floor, len(bundle.sites), entry, paired=False)
    for a, b in zip(train_review["by_site"], grid_review["by_site"], strict=True):
        if a["scale"] != b["scale"] or a["original_scale"] != b["original_scale"]:
            raise ValueError("Train and selection use different historical scales")
    runtime = PreparedResidualRuntime(bundle, {f:config["families"][f]["definition"] for f in FAMILIES})
    family_records, family_points = {}, {}
    for family in FAMILIES:
        folder = sources.path(Path(selection_root) / family)
        selected, selected_record = sources.read(folder / "report.json")
        if selected["status"] != "completed" or selected["configuration_sha256"] != config_record["sha256"]:
            raise ValueError("Use a completed selection from the explicit configuration")
        choice = selected["model_choice"]
        if choice["score"]["criterion"] != CRITERION:
            raise ValueError("Use the current fixed-history NMSE selection")
        epoch, recipe = choice["epoch"], choice["recipe"]
        members_path, members_record = sources.add(selected["member_predictions"]["path"], selected["member_predictions"])
        with np.load(members_path, allow_pickle=False) as archive:
            for key in IDENTITY:
                np.testing.assert_array_equal(archive[key], grid[key])
            points = [archive[f"{family}_s{seed}_F"] for seed in config["seeds"]]
        if any(p.shape != grid["target_date"].shape or not np.isfinite(p).all() or (p < 0).any() for p in points):
            raise ValueError("Invalid cached regional member prediction")
        fits = []
        for ref in selected["fit_reports"]:
            report, report_record = sources.read(ref["path"], ref)
            if report["recipe"] == recipe:
                fits.append((report, report_record))
        if len(fits) != 3 or {r["seed"] for r, _ in fits} != set(config["seeds"]):
            raise ValueError("Every declared seed needs a matching early fitting report")
        members = []
        for index, seed in enumerate(config["seeds"]):
            report, report_record = next(item for item in fits if item[0]["seed"] == seed)
            if (report["status"] != "completed" or report["phase"] != "train" or report["family"] != family
                    or report["rows"] != len(train["issue"])
                    or report["latest_fit_maturity"] != train_review["latest_target_maturity"]):
                raise ValueError("The starting checkpoint must be fitted only on the early training phase")
            old_refs = [r for r in config["sources"] if r["sha256"] == report["configuration_sha256"]]
            if len(old_refs) != 1:
                raise ValueError("The original fit configuration must be an explicit selected source")
            old, old_record = sources.read(old_refs[0]["path"], old_refs[0])
            for key in ("early_bundle", "seeds", "weight_decay", "subset_indices"):
                if old[key] != config[key]:
                    raise ValueError("The reused fitting data or optimization contract changed")
            if old["families"][family] != config["families"][family]:
                raise ValueError("The reused family definition or schedule changed")
            checkpoint = report["checkpoints"][str(epoch)]
            model_path, model_record = sources.add(checkpoint["model"]["path"], checkpoint["model"])
            prediction_path, prediction_record = sources.add(checkpoint["prediction"]["path"], checkpoint["prediction"])
            cache_identity, cache_record = sources.read(folder / f"cache-s{seed}.json")
            if (cache_identity["model_sha256"] != model_record["sha256"]
                    or cache_identity["latest_fit_maturity"] != train_review["latest_target_maturity"]):
                raise ValueError("The cached regional prediction uses another checkpoint")
            with np.load(prediction_path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["prediction"], points[index])
            model = runtime.load_frozen(model_path, family, expected_sha256=model_record["sha256"])
            parameter_count = sum(p.numel() for p in model.parameters())
            if parameter_count != report["parameters"]:
                raise ValueError("The loaded model does not match its parameter accounting")
            readout = None
            if family in FAMILIES[:3]:
                names = configure_trainable(model, "readout")
                readout = dict(names=names, parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
            rate = config["families"][family]["recipes"][recipe][max(epoch - 1, 0)]
            members.append(dict(seed=seed,model=model_record,cached_prediction=prediction_record,
                cache_identity=cache_record,fit_report=report_record,fit_configuration=old_record,
                latest_fit_maturity=report["latest_fit_maturity"],parameters=parameter_count,
                readout=readout,original_learning_rate=rate,continuation_learning_rate=rate/10.))
            del model
            guard.check()
        family_points[family] = np.mean(np.stack(points), axis=0)
        family_records[family] = dict(selection=selected_record,recipe=recipe,epoch=epoch,
            cached_members=members_record,member_records=members,
            cached_selected_member_predictions_match_exactly=True,
            regional_mean=array_identity(family_points[family]))
    endpoints = {}
    for family in FAMILIES[:3]:
        point = np.mean(np.stack([family_points[family],family_points["entity_film_huber"],family_points["ref_cmal"]]),axis=0)
        endpoints[family] = array_identity(point)
    code = Path(__file__).resolve().parents[1]
    for value in (Path(__file__), code/"src/runoff_response/fixed_background_continuation.py",
                  code/"tests/test_fixed_background_continuation.py"):
        sources.add(value)
    report = dict(created_utc=timestamp(),status="interface_review_completed",
        evidence_role="preparation_using_existing_train_and_2008_selection_sources",
        configuration=config_record,early_bundle=bundle_record,preprocessing=response_record,
        loss_scale=dict(field="scale",definition="max(original_scale, frozen_loss_scale_floor)",
                        loss_scale_floor=floor,auxiliary_threshold_used_only_in_decoder=True),
        phases=dict(train=train_review,selection=grid_review),families=family_records,
        zero_update_regional_endpoint_from_cached_members=endpoints,
        cached_member_identity_checked=True,new_forward_executed=False,new_gradients_on_real_rows=False,
        target_values_read=False,new_fitting_executed=False,new_performance_claim=False,
        next_required=["fresh_forward_against_selected_cached_F", "real_gradient_and_projection_bound_probe",
                       "training_background_fit_and_2008_direction_review", "serial_resource_admission"],
        sources=list(sources.records.values()),resources=guard.check())
    write_json(output/"report.json",report)
    print(dict(status=report["status"],output=str(output),families=len(family_records),
               checkpoints=sum(len(v["member_records"]) for v in family_records.values()),
               train_rows=len(train["issue"]),selection_rows=len(grid["issue"]),resources=report["resources"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True)
    parser.add_argument("--configuration",required=True)
    parser.add_argument("--selection-root",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    guard=ResourceGuard(seconds=90,max_rss_gib=.75,min_available_gib=2.5)
    try:
        prepare(args.root,args.configuration,args.selection_root,args.output,guard)
    except BaseException as error:
        out=Path(args.output).resolve()
        if out.is_relative_to(Path(args.root).resolve()) and out.is_dir() and not (out/"report.json").exists():
            write_json(out/"failure.json",dict(created_utc=timestamp(),type=type(error).__name__,message=str(error)))
        raise
    finally:
        guard.close()


if __name__ == "__main__":
    main()
