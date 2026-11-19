"""Explicit assembly of already-prepared inputs for the mature-calendar study.

This does not download data, fit a scaler or historical baseline, choose a
model, or score predictions. Training rejects post-2008 target/history ranges
before decoding observation arrays. Evaluation requires a separate declaration.
The original PaperInputs calendar and frozen research code are unchanged.
"""
from pathlib import Path

import numpy as np

from .data import load_bank, load_phase
from .io import read_json, save_npz, sha256, timestamp, verify_records, write_json
from .refreshed_data import equal_basin_weights, merge_banks, phase_masks, remap_context


EARLY_PHASES = ("train", "selection", "calibration")
TRAIN_STOP = np.datetime64("2008-12-31", "D")
LATE_STOP = np.datetime64("2014-12-31", "D")
RESERVED_FIELDS = {"source_context", "origin", "origin_row"}


def _local(root, relative):
    path = Path(root) / relative
    if Path(relative).is_absolute() or not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("Prepared-file paths must stay inside their declared directory")
    return path


def _manifest(root):
    root = Path(root).resolve()
    manifest = read_json(root / "manifest.json")
    if manifest.get("context_length") != 128 or manifest.get("units") != "mm/day":
        raise ValueError("Keep the 128-day, mm/day prepared-input contract")
    sites = manifest.get("sites", [])
    if len(sites) < 2 or len(set(sites)) != len(sites):
        raise ValueError("A unique, multi-basin order is required")
    return root, manifest


def _range_before_values(root, manifest, phases, latest):
    """Inspect declared targets and date metadata before loading Q or histories."""
    for phase in phases:
        row = manifest["phases"][phase]
        start, stop = (np.datetime64(row[k], "D") for k in ("target_start", "target_end"))
        if np.isnat(start) or np.isnat(stop) or start > stop or stop > latest:
            raise ValueError("Prepared targets cross the allowed stage boundary")
        path = _local(root, row["path"])
        if sha256(path) != row["sha256"]:
            raise ValueError("Prepared target hash mismatch")
        # A narrow manifest alone is insufficient: an accidentally mixed archive
        # must be rejected using its date columns before Q/features are decoded.
        with np.load(path, allow_pickle=False) as archive:
            issue, target = archive["issue"], archive["target_date"]
            if (issue.ndim != 1 or not len(issue) or target.shape != (len(issue), 2)
                    or issue.dtype != np.dtype("datetime64[D]")
                    or target.dtype != np.dtype("datetime64[D]")
                    or np.any(np.isnat(issue)) or np.any(np.isnat(target))
                    or target.min() < start or target.max() > stop
                    or not np.array_equal(target, issue[:, None]
                        + np.array([1, 7]).astype("timedelta64[D]"))):
                raise ValueError("Prepared target calendar crosses its declared stage boundary")
    bank_record = manifest["bank"]
    path = _local(root, bank_record["path"])
    if sha256(path) != bank_record["sha256"]:
        raise ValueError("Prepared bank hash mismatch")
    with np.load(path, allow_pickle=False) as archive:
        dates = archive["dates"]
        if (dates.ndim != 1 or not len(dates) or dates.dtype != np.dtype("datetime64[D]")
                or np.any(np.isnat(dates)) or dates.max() > latest
                or not np.all(np.diff(dates) == np.timedelta64(1, "D"))):
            raise ValueError("Historical bank calendar crosses the allowed stage boundary")


def _bind(primary_root, primary, roots):
    primary_hash = sha256(primary_root / "manifest.json")
    for key in ("scalers", "response_preprocessing"):
        _local(primary_root, primary[key]["path"])
        verify_records([primary[key]], primary_root)
    resolved = []
    for root in roots:
        root, manifest = _manifest(root)
        if (manifest.get("training_manifest_sha256") != primary_hash
                or manifest["sites"] != primary["sites"]):
            raise ValueError("Supplement uses different early preprocessing or basin order")
        if "development" not in manifest["phases"]:
            raise ValueError("Expected the explicit PaperInputs evaluation phase")
        resolved.append((root, manifest))
    return primary_hash, resolved


def assemble_arrays(parts, banks, requested_phases):
    """Reindex histories and split declared inputs without changing their values.

    Each part is (source-bank index, phase-name, dataset). This array-only helper
    assumes the caller has already established access and preprocessing identity.
    Input arrays are never mutated. Source order is retained within each phase.
    """
    requested_phases = tuple(requested_phases)
    if (not parts or len(parts) > 128 or not banks or len(requested_phases) != len(set(requested_phases))
            or not requested_phases or set(requested_phases) - {"train", "selection", "development"}):
        raise ValueError("Declare nonempty, unique mature-calendar phases")
    for bank in banks:
        if (len(bank["sites"]) < 2 or len(set(bank["sites"].tolist())) != len(bank["sites"])
                or bank["dates"].dtype != np.dtype("datetime64[D]") or not len(bank["dates"])
                or np.any(np.isnat(bank["dates"]))
                or not np.all(np.diff(bank["dates"]) == np.timedelta64(1, "D"))
                or bank["sequence"].dtype != np.float32
                or bank["sequence"].shape != (len(bank["sites"]), len(bank["dates"]), 6)
                or not np.isfinite(bank["sequence"]).all()):
            raise ValueError("Invalid prepared historical bank")
    merged = {key: value.copy() for key, value in banks[0].items()}
    overlaps = []
    for bank in banks[1:]:
        merged, overlap = merge_banks(merged, bank)
        overlaps.append(overlap)
    n_sites = len(merged["sites"])
    keys = set(parts[0][2])
    if keys & RESERVED_FIELDS:
        raise ValueError("Do not reassemble derived origin columns as raw inputs")
    staged, sources = [], []
    for origin, (bank_index, phase, ds) in enumerate(parts):
        if (set(ds) != keys or not 0 <= bank_index < len(banks)
                or any(len(value) != len(ds["issue"]) for value in ds.values())):
            raise ValueError("Incompatible prepared arrays or bank index")
        if not len(ds["issue"]) or np.any(ds["site_index"] < 0) or np.any(ds["site_index"] >= n_sites):
            raise ValueError("Invalid prepared site index or empty shard")
        mapped = remap_context(ds, banks[bank_index], merged, context_length=128)
        copy = dict(ds)
        copy.update(source_context=ds["context"].copy(), context=mapped,
            origin=np.full(len(mapped), origin, dtype=np.int8),
            origin_row=np.arange(len(mapped), dtype=np.int32))
        staged.append(copy)
        sources.append(dict(origin=origin, bank_index=bank_index, phase=phase, rows=len(mapped)))
    combined = {key: np.concatenate([part[key] for part in staged]) for key in staged[0]}
    pairs = list(zip(combined["site_index"].tolist(), combined["issue"].astype(np.int64).tolist()))
    if len(set(pairs)) != len(pairs):
        raise ValueError("Prepared sources duplicate a basin/issue pair")
    masks = phase_masks(combined["issue"], combined["target_date"])
    phases = {}
    for phase in requested_phases:
        ds = {key: value[masks[phase]] for key, value in combined.items()}
        ds["weight"] = equal_basin_weights(ds["site_index"], basins=n_sites)
        if not np.array_equal(merged["dates"][ds["context"]], ds["issue"] - np.timedelta64(2, "D")):
            raise AssertionError("Reindexed history lost its D-2 cutoff")
        phases[phase] = ds
    included = np.logical_or.reduce([masks[p] for p in requested_phases])
    return merged, phases, dict(overlaps=overlaps, source_phases=sources,
        omitted_boundary_or_unrequested_rows=int((~included).sum()),
        no_preprocessing_refit=True, source_order_preserved=True)


def _save(output, primary_root, primary, primary_hash, additions, bank, phases, details, evidence, declaration=None):
    output = Path(output).resolve()
    # No input, including a parent input directory, is allowed as the output.
    for source in [primary_root, *[root for root, _ in additions]]:
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Choose an output separate from all prepared inputs")
    output.mkdir(parents=True, exist_ok=False)
    save_npz(output / "bank.npz", **bank)
    manifest = dict(created_utc=timestamp(), format_version=1, context_length=128,
        sites=primary["sites"], units="mm/day", history_cutoff="D-2", leads=[1, 7],
        evidence=evidence, historical_B_and_preprocessing="preserved early sources",
        training_manifest_sha256=primary_hash,
        early_preprocessing=dict(scalers=primary["scalers"]["sha256"],
            response_preprocessing=primary["response_preprocessing"]["sha256"]),
        bank=dict(path="bank.npz", sha256=sha256(output / "bank.npz")), phases={},
        phase_semantics={key:evidence for key in phases}, **details)
    for phase, ds in phases.items():
        path = output / (phase + ".npz")
        save_npz(path, **ds)
        manifest["phases"][phase] = dict(path=path.name, sha256=sha256(path), rows=len(ds["issue"]),
            target_start=str(ds["target_date"].min()), target_end=str(ds["target_date"].max()),
            basin_counts=np.bincount(ds["site_index"], minlength=len(primary["sites"])).tolist())
    source_paths = [primary_root / "manifest.json"]
    for root, origin in [(primary_root, primary), *additions]:
        source_paths.extend([root / "manifest.json", _local(root, origin["bank"]["path"])])
        relevant = EARLY_PHASES if root == primary_root else ("development",)
        source_paths += [_local(root, origin["phases"][phase]["path"]) for phase in relevant]
    source_paths += [_local(primary_root, primary[key]["path"]) for key in ("scalers", "response_preprocessing")]
    # Explicit absolute source identities can be rebound by a separate transfer
    # manifest. The produced data arrays themselves have relative local paths.
    manifest["sources"] = [dict(path=str(p), bytes=p.stat().st_size, sha256=sha256(p))
        for p in dict.fromkeys(source_paths)]
    if declaration is not None:
        path = Path(declaration).resolve()
        manifest["evaluation_declaration"] = dict(path=str(path), sha256=sha256(path))
    write_json(output / "manifest.json", manifest)
    for phase in phases:
        load_phase(output, phase)
    return manifest


def build_training(primary_directory, supplement_directories, output):
    """Assemble 2000-2007 fit and 2008 selection; never open new later values."""
    primary_root, primary = _manifest(primary_directory)
    primary_hash, additions = _bind(primary_root, primary, supplement_directories)
    if not additions:
        raise ValueError("Declare the separately prepared 2006-2008 supplement")
    _range_before_values(primary_root, primary, EARLY_PHASES, TRAIN_STOP)
    for root, manifest in additions:
        _range_before_values(root, manifest, ("development",), TRAIN_STOP)
    # All range and metadata checks finish before the first load_phase/load_bank.
    banks = [load_bank(root) for root in [primary_root, *[r for r, _ in additions]]]
    parts = [(0, phase, load_phase(primary_root, phase)) for phase in EARLY_PHASES]
    parts += [(i+1, "development", load_phase(root, "development")) for i, (root, _) in enumerate(additions)]
    bank, phases, details = assemble_arrays(parts, banks, ("train", "selection"))
    return _save(output, primary_root, primary, primary_hash, additions, bank, phases, details,
        evidence="mature-calendar fitting and internal selection; no post-2008 observations")


def build_evaluation(primary_directory, evaluation_directory, output, declaration_path):
    """Assemble declared later inputs; fixed confirmation binds a frozen method."""
    primary_root, primary = _manifest(primary_directory)
    primary_hash, additions = _bind(primary_root, primary, [evaluation_directory])
    root, evaluation = additions[0]
    declaration = read_json(declaration_path)
    if (declaration.get("format") != "mature_calendar_evaluation_v1"
            or declaration.get("primary_manifest_sha256") != primary_hash
            or declaration.get("evaluation_manifest_sha256") != sha256(root / "manifest.json")
            or declaration.get("evidence") not in ("input_reconstruction", "reused_development", "fixed_confirmation")):
        raise ValueError("Bind a separate declaration to these exact evaluation sources")
    if declaration["evidence"] == "fixed_confirmation":
        record = declaration.get("frozen_method", {})
        if not record.get("path") or not Path(record["path"]).is_absolute():
            raise ValueError("A fixed confirmation needs an explicit frozen-method record")
        if sha256(Path(record["path"])) != record.get("sha256"):
            raise ValueError("Frozen-method identity changed")
    # Evaluation cannot silently serve a training period under a later label.
    if np.datetime64(evaluation["phases"]["development"]["target_start"], "D") < np.datetime64("2009-01-03"):
        raise ValueError("Prepare the confirmation interval separately from training")
    _range_before_values(primary_root, primary, EARLY_PHASES, TRAIN_STOP)
    _range_before_values(root, evaluation, ("development",), LATE_STOP)
    bank = load_bank(root)
    ds = load_phase(root, "development")
    # Its own preceding 128 days are sufficient; combining with the early bank
    # is unnecessary and can leave a gap between 2005 and 2008.
    bank, phases, details = assemble_arrays([(0, "development", ds)], [bank], ("development",))
    return _save(output, primary_root, primary, primary_hash, additions, bank, phases, details,
        evidence=declaration["evidence"], declaration=declaration_path)
