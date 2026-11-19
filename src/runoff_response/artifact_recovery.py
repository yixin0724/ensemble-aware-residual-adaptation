"""Restore a missing artifact only against its previously recorded identity."""
import hashlib
import os
from pathlib import Path
import re


def file_digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def restore_missing_exact(source, record, root):
    """Hard-link verified bytes; never replace an existing different file.

    ``record`` must come from an earlier immutable receipt, not from the new
    reconstruction. The caller separately binds that receipt and the source
    algorithm. Paths are relative to ``root``; both files must stay inside it.
    """
    root = Path(root).resolve()
    relative = Path(record["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("An artifact record must have an in-root relative path")
    if not re.fullmatch(r"[0-9a-f]{64}", record["sha256"]):
        raise ValueError("Require a previously recorded SHA256")
    source = Path(source).resolve()
    destination = root / relative
    if (not source.is_relative_to(root)
            or not destination.resolve().is_relative_to(root)
            or destination.is_symlink()):
        raise ValueError("Recovery cannot write through a symlink or outside its root")
    if not source.is_file() or file_digest(source) != record["sha256"]:
        raise ValueError("Reconstructed bytes differ from the original SHA256")
    if "bytes" in record and source.stat().st_size != record["bytes"]:
        raise ValueError("Reconstructed size differs from the original receipt")

    def check_existing():
        if (destination.is_symlink() or not destination.is_file()
                or file_digest(destination) != record["sha256"]):
            raise FileExistsError("Preserve the existing different artifact")

    if destination.exists():
        check_existing()
        action = "kept_identical_existing_file"
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, destination)
            action = "linked_verified_missing_file"
        except FileExistsError:
            check_existing()
            action = "kept_identical_concurrent_file"
    check_existing()
    return dict(path=record["path"], sha256=record["sha256"],
                bytes=destination.stat().st_size, action=action)
