"""Read-only archive binding for the later partner-dependence experiment."""

from pathlib import Path
import json
import os
import numpy as np

from conditional_gain_archive import archive60, fingerprint, macro, scores, write

ROOT = Path(os.environ.get(
    "RUNOFF_EXPERIMENT_ROOT",
    Path(__file__).resolve().parents[3],
))
LOCK = ROOT / os.environ.get(
    "RUNOFF_ANALYSIS_LOCK", "results/affine-flow-slices-v1/analysis-lock.json"
)
KEYS = ["issue", "site_index", "target_date"]


def archive(_cohort):
    """Bind the already-frozen 60-basin inputs without fitting new outcomes."""
    if _cohort != 60:
        raise ValueError("The partner exchange uses the fixed 60-basin cohort")
    return archive60(ROOT, LOCK)


def bind(path):
    """Resolve a documented original path within the supplied full run."""
    prefix = "retained-background-full-reproduction-2026-11-17/"
    path = Path(path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Experiment input must be a relative path")
    if path.parts[0] == prefix.rstrip("/"):
        path = Path(*path.parts[1:])
    run_root = Path(os.environ.get("RUNOFF_RUN_ROOT", ROOT)).resolve()
    target = (run_root / path).resolve()
    if not target.is_relative_to(run_root):
        raise ValueError("Experiment input escapes full run root")
    return target


def locked_path(root, path):
    """Resolve declared relative inputs from an explicitly supplied root."""
    path = Path(relative_path(path))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Locked inputs must be safe relative paths")
    return (Path(root).resolve() / path).resolve()


def relative_path(path):
    """Translate preserved original root names to a caller-supplied root."""
    path = Path(path)
    prefix = "retained-background-full-reproduction-2026-11-17"
    if path.parts[:2] == (prefix, "inputs"):
        return Path(*path.parts[2:])
    if path.parts and path.parts[0] == prefix:
        return Path(*path.parts[1:])
    if path.parts[0] == "inputs" and len(path.parts) > 1 and path.parts[1] == "inputs":
        return Path(*path.parts[1:])
    return path
