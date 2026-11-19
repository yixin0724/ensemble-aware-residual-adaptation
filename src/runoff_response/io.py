"""Explicit paths, immutable result files, and bounded CPU jobs."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import resource
import signal
import time

import numpy as np
import psutil


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value, *, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w' if replace else 'x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def source_record(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    return dict(path=str(path.relative_to(root)), bytes=path.stat().st_size, sha256=sha256(path))


def verify_records(records, root):
    for item in records:
        if sha256(Path(root) / item['path']) != item['sha256']:
            raise ValueError(f"Source changed: {item['path']}")


class ResourceGuard:
    """Unix CPU limit, with explicit memory and time checks in inner loops."""

    def __init__(self, seconds=300, max_rss_gib=3, min_available_gib=2):
        self.start = time.monotonic()
        self.seconds = seconds
        self.max_rss = max_rss_gib * 2**30
        self.min_available = min_available_gib * 2**30
        self.minimum = psutil.virtual_memory().available
        signal.signal(signal.SIGALRM, self._timeout)
        signal.alarm(int(seconds))
        self.check()

    def _timeout(self, *_):
        raise TimeoutError(f'Job exceeded {self.seconds} seconds')

    def check(self):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() != 'Darwin':
            rss *= 1024
        available = psutil.virtual_memory().available
        self.minimum = min(self.minimum, available)
        elapsed = time.monotonic() - self.start
        if rss >= self.max_rss or available < self.min_available or elapsed >= self.seconds:
            raise RuntimeError(f'Resource limit: seconds={elapsed}, rss={rss}, available={available}')
        return dict(seconds=elapsed, peak_rss_bytes=int(rss), minimum_available_bytes=int(self.minimum))

    def close(self):
        signal.alarm(0)
