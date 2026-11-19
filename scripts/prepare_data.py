"""Inspect, acquire, or verify the fixed 60-basin public input recipe.

Only the fetch action uses the network. CAMELS acquisition requires byte-range
responses and never falls back to downloading the complete archive.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
from urllib.request import Request, urlopen
import zlib

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def local(root, name):
    name = Path(name)
    path = root / name
    if name.is_absolute() or ".." in name.parts or not name.parts:
        raise ValueError("Input paths must stay inside the raw directory")
    if any(p.is_symlink() for p in [path, *path.parents] if p != root.parent):
        raise ValueError("Input paths must not pass through symlinks")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Input path escapes the raw directory")
    return path


def recipe():
    path = ROOT / "experiments/recipe/file-manifest.json"
    value = json.loads(path.read_text())
    if (value["external_files"] != 130 or value["bundled_files"] != 7
            or len(value["files"]) != 137 or len(value["sites"]) != 60):
        raise ValueError("This entry requires the fixed 60-basin recipe")
    names = [x["path"] for x in value["files"]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate data paths")
    for row in value["files"]:
        local(ROOT, row["path"])
        if not re.fullmatch(r"[a-f0-9]{64}", row["sha256"]) or row["bytes"] <= 0:
            raise ValueError("Invalid expected file identity")
    return value


def matches(path, row):
    return (path.is_file() and not path.is_symlink()
            and path.stat().st_size == row["bytes"] and sha256(path) == row["sha256"])


def verify(root, value):
    missing, changed = [], []
    for row in value["files"]:
        path = local(root, row["path"])
        if not path.exists():
            missing.append(row["path"])
        elif not matches(path, row):
            changed.append(row["path"])
    return dict(status="verified" if not missing and not changed else "incomplete",
                expected_files=len(value["files"]),
                verified_files=len(value["files"]) - len(missing) - len(changed),
                missing=missing, changed=changed, arrays_decoded=False)


def save_new(path, data, row):
    if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Downloaded or copied content differs: " + row["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    # A failed verification never replaces a user's existing input.
    if path.exists():
        if matches(path, row):
            return
        raise ValueError("Refusing to replace changed input: " + row["path"])
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".acquire-", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        # The temporary file is on the same filesystem. Linking publishes the
        # complete verified bytes atomically and refuses an existing target.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def copy_metadata(root, value):
    rows = [r for r in value["files"] if r["bundled"]]
    for row in rows:
        source = local(ROOT / "experiments/recipe/layout", row["path"])
        target = local(root, row["path"])
        if not matches(source, row):
            raise ValueError("Bundled metadata differs: " + row["path"])
        if target.exists() and not matches(target, row):
            raise ValueError("Existing metadata differs: " + row["path"])
    for row in rows:
        save_new(local(root, row["path"]), local(ROOT / "experiments/recipe/layout", row["path"]).read_bytes(), row)
    return len(rows)


def decode_member(data, row):
    member = row["zip_member"]
    if len(data) < 30:
        raise ValueError("Truncated ZIP local header")
    signature, version, flags, method, _, _, crc, compressed, size, namesize, extrasize = struct.unpack_from(
        "<IHHHHHIIIHH", data)
    if (signature != 0x04034B50 or flags != member["flags"] or flags & 9
            or method != member["method"] or compressed != member["compressed"]
            or size != member["size"] or crc != member["crc32"]):
        raise ValueError("ZIP local-header identity differs")
    start = 30 + namesize + extrasize
    end = start + compressed
    if end > len(data):
        raise ValueError("Truncated ZIP member")
    name = data[30:30 + namesize].decode("utf-8" if flags & 0x800 else "cp437")
    if name != member["name"]:
        raise ValueError("ZIP member name differs")
    payload = data[start:end]
    if method == 8:
        decoder = zlib.decompressobj(-zlib.MAX_WBITS)
        result = decoder.decompress(payload, row["bytes"] + 1)
        if (not decoder.eof or decoder.unconsumed_tail or decoder.unused_data
                or len(result) != row["bytes"]):
            raise ValueError("ZIP decompression exceeded or missed the expected length")
    elif method == 0:
        result = payload
    else:
        raise ValueError("Unsupported recorded ZIP method")
    if (len(result) != row["bytes"] or zlib.crc32(result) != member["crc32"]
            or hashlib.sha256(result).hexdigest() != row["sha256"]):
        raise ValueError("Extracted ZIP member checksum differs")
    return result


def download(row, *, opener=urlopen):
    url = row["url"]
    if not url.startswith("https://"):
        raise ValueError("The fixed public recipe requires HTTPS")
    headers = {"Accept-Encoding": "identity", "User-Agent": "runoff-paper-reproduction/0.1"}
    range_info = row.get("suggested_range")
    if range_info:
        start, end = range_info["start"], range_info["end_inclusive"]
        expected = end - start + 1
        if expected != range_info["response_bytes"] or start != row["zip_member"]["offset"]:
            raise ValueError("Recorded ZIP range is inconsistent")
        headers["Range"] = f"bytes={start}-{end}"
    else:
        expected = row["bytes"]
    with opener(Request(url, headers=headers), timeout=60) as response:
        if range_info:
            wanted = f"bytes {start}-{end}/{row['archive_bytes']}"
            if response.status != 206 or response.headers.get("Content-Range") != wanted:
                raise ValueError("Server did not honor the exact byte range; no full-archive fallback")
        elif response.status != 200:
            raise ValueError("Unexpected response for a complete recorded object")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != expected:
            raise ValueError("Response length differs from the fixed recipe")
        if response.headers.get("Content-Encoding", "identity") != "identity":
            raise ValueError("Unexpected content encoding")
        chunks, count = [], 0
        while count <= expected:
            block = response.read(min(1024 * 1024, expected + 1 - count))
            if not block:
                break
            count += len(block)
            chunks.append(block)
        if count != expected:
            raise ValueError("Response body length differs from the fixed recipe")
    data = b"".join(chunks)
    return (decode_member(data, row) if range_info else data), count


def fetch(root, value, max_network_bytes):
    current = verify(root, value)
    if current["changed"]:
        raise ValueError("Changed local inputs must be investigated before fetching")
    missing = set(current["missing"])
    requests = [r for r in value["files"] if not r["bundled"] and r["path"] in missing]
    expected_network = sum(r.get("suggested_range", {}).get("response_bytes", r["bytes"]) for r in requests)
    if expected_network > max_network_bytes:
        raise ValueError("Expected transfer exceeds --max-network-mib")
    copy_metadata(root, value)
    downloaded = 0
    for index, row in enumerate(requests, 1):
        data, transferred = download(row)
        save_new(local(root, row["path"]), data, row)
        downloaded += transferred
        print(f"{index}/{len(requests)} verified {row['path']}", file=sys.stderr, flush=True)
    result = verify(root, value)
    result.update(downloaded_files=len(requests), downloaded_bytes=downloaded)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("describe", "verify", "copy-metadata", "fetch"))
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--max-network-mib", type=float, default=384.)
    args = parser.parse_args()
    value = recipe()
    if args.action == "describe":
        result = dict(basins=len(value["sites"]), external_files=value["external_files"],
            external_bytes=value["external_bytes"], bundled_files=value["bundled_files"],
            files_by_kind=dict(Counter(r["kind"] for r in value["files"])),
            expected_download_bytes=sum(r.get("suggested_range", {}).get("response_bytes", r["bytes"])
                                        for r in value["files"] if not r["bundled"]),
            full_camels_archive_download_required=False)
    else:
        if args.raw_root is None:
            parser.error("--raw-root is required for this action")
        # Normalize ".." before comparing roots: the documented sibling path
        # "../runoff-data" is outside the repository after resolution.
        root = args.raw_root.resolve()
        if root == ROOT or root.is_relative_to(ROOT) or ROOT.is_relative_to(root):
            parser.error("Use a raw directory separate from the source repository")
        if args.action == "verify":
            result = verify(root, value)
        elif args.action == "copy-metadata":
            result = dict(metadata_files=copy_metadata(root, value), network_used=False)
        else:
            if not 0 < args.max_network_mib <= 1024:
                parser.error("--max-network-mib must be positive and no greater than 1024")
            result = fetch(root, value, int(args.max_network_mib * 2**20))
    print(json.dumps(result, indent=2))
    return 2 if result.get("status") == "incomplete" else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
