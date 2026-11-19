"""Explicit serial CPU execution budgets, separate from statistical settings."""
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import shutil
import time

import torch

from .io import ResourceGuard


@dataclass(frozen=True)
class ExecutionBudget:
    threads: int = 2
    inter_op_threads: int = 1
    planning_seconds: int = 210
    training_seconds: int = 230
    job_seconds: int = 300
    max_rss_gib: float = 3
    min_available_gib: float = 2
    min_disk_gib: float = 2

    def __post_init__(self):
        for key in ('threads', 'inter_op_threads', 'planning_seconds', 'training_seconds', 'job_seconds'):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f'{key} must be a positive integer')
        if not self.planning_seconds < self.training_seconds < self.job_seconds:
            raise ValueError('Require planning_seconds < training_seconds < job_seconds')
        for key in ('max_rss_gib', 'min_available_gib', 'min_disk_gib'):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be finite and positive')

    @classmethod
    def from_mapping(cls, value=None):
        return cls(**({} if value is None else value))

    def as_dict(self):
        return asdict(self)


def set_threads(budget):
    """Call once, before tensor/model work in a new worker process."""
    torch.set_num_threads(budget.threads)
    torch.set_num_interop_threads(budget.inter_op_threads)
    if torch.get_num_threads() != budget.threads or torch.get_num_interop_threads() != budget.inter_op_threads:
        raise RuntimeError('Actual PyTorch thread counts differ from the execution plan')


class ExecutionGuard(ResourceGuard):
    """Keep a hard job alarm, batch-level memory checks, and a training deadline."""

    def __init__(self, budget, directory):
        self.budget = budget
        self.directory = Path(directory).resolve()
        self.training_active = False
        self.last_disk_check = -math.inf
        self.minimum_disk = shutil.disk_usage(self.directory).free
        try:
            super().__init__(seconds=budget.job_seconds, max_rss_gib=budget.max_rss_gib,
                             min_available_gib=budget.min_available_gib)
        except BaseException:
            self.close()
            raise

    def begin_training(self):
        self.training_active = True
        self.check()

    def end_training(self):
        # The final training deadline is checked before granting export time.
        self.check()
        self.training_active = False

    def check(self):
        resources = super().check()
        if self.training_active and resources['seconds'] >= self.budget.training_seconds:
            raise TimeoutError(f'Training stage exceeded {self.budget.training_seconds} seconds from job start')
        now = time.monotonic()
        if now - self.last_disk_check >= 1:
            self.minimum_disk = min(self.minimum_disk, shutil.disk_usage(self.directory).free)
            self.last_disk_check = now
        if self.minimum_disk < self.budget.min_disk_gib * 2**30:
            raise RuntimeError(f'Disk headroom below {self.budget.min_disk_gib} GiB')
        return dict(resources, minimum_disk_bytes=int(self.minimum_disk))
