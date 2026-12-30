#!/usr/bin/env python3
"""Validate input bindings without training or loading numerical arrays."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def relative(path):
    prefix = "retained-background-full-reproduction-2026-11-17/"
    if path.startswith(prefix):
        return path[len(prefix):]
    return path


def resolve(root, path):
    path = Path(relative(path))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Input must be a safe relative path")
    result = (root / path).resolve()
    if not result.is_relative_to(root):
        raise ValueError("Input escapes the supplied run root")
    return result


def verify(root, lock_path, workspace=None):
    workspace = root if workspace is None else workspace
    root = Path(os.environ.get("RUNOFF_RUN_ROOT", root)).resolve()
    workspace = Path(os.environ.get("RUNOFF_LOCK_ROOT", workspace)).resolve()
    lock = json.loads(lock_path.read_text())["inputs"]
    records = []
    for key, item in lock.items():
        if item["file"].startswith("retained-background-full-reproduction-2026-11-17/"):
            path = resolve(root, relative(item["file"]))
            record_path = path.relative_to(root)
        else:
            path = resolve(workspace, item["file"])
            record_path = path.relative_to(workspace)
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256(path)
        assert digest == item["sha256"], f"Changed locked input: {path}"
        assert path.stat().st_size == item["bytes"], f"Changed input size: {path}"
        records.append(dict(role=key, path=str(record_path), sha256=digest))

    names = [
        "inputs/early-bundle.json",
        "inputs/later-bundle.json",
        "programme/configuration/mixed.json",
        "programme/neural/joint-freeze.json",
        "programme/background/prepared/refit.json",
        "programme/background/selection/report.json",
        "programme/background/refits/C_full/report.json",
        "programme/background/evaluation/report.json",
    ]
    for name in names:
        path = resolve(root, name)
        if not path.is_file():
            raise FileNotFoundError(path)
        data = json.loads(path.read_text())
        records.append(dict(role="manifest", path=name, sha256=sha256(path)))
        for item in data.get("origins", {}).get("conditional_C", []):
            target = resolve(root, item["model"]["path"])
            assert sha256(target) == item["model"]["sha256"]
            records.append(dict(role="C origin", path=str(target.relative_to(root)),
                                sha256=item["model"]["sha256"]))
        for item in data.get("refits", {}).values():
            for epoch in item.get("checkpoints", {}).values():
                target = resolve(root, epoch["prediction"]["path"])
                assert sha256(target) == epoch["prediction"]["sha256"]
                records.append(dict(role="partner regional prediction",
                                    path=str(target.relative_to(root)),
                                    sha256=epoch["prediction"]["sha256"]))
    print(json.dumps(dict(status="verified", run_root=str(root),
                          analysis_lock=str(lock_path), records=records,
                          training_started=False, arrays_loaded=False), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--workspace", type=Path,
                        help="Root of externally locked grid/control/cohort paths")
    args = parser.parse_args()
    verify(args.run_root.resolve(), args.lock.resolve(),
           args.workspace.resolve() if args.workspace else None)
