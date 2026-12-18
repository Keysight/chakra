# Copyright (c) 2026 Keysight Technologies, Inc.

"""
State used across overlay hooks.

The state of one call (batch, dataset index, suppression, checkpoint scope) is thread-local.
The identity of the process (rank, world size, worker id) is process-wide: a helper thread
of a worker, or a DCP writer thread, belongs to the same rank and worker.
"""

from __future__ import annotations

import itertools as _itertools
import os
import sys
import threading
from contextlib import contextmanager
from typing import Iterator

_local = threading.local()


def _ensure() -> None:
    if not hasattr(_local, "batch_id"):
        _local.batch_id = None
    if not hasattr(_local, "dataset_idx"):
        _local.dataset_idx = None
    if not hasattr(_local, "suppressed_depth"):
        _local.suppressed_depth = 0
    if not hasattr(_local, "checkpoint_depth"):
        _local.checkpoint_depth = 0


def set_batch_id(v: int | None) -> None:
    _ensure()
    _local.batch_id = v


def get_batch_id() -> int | None:
    _ensure()
    return _local.batch_id


def set_dataset_idx(v: int | None) -> None:
    _ensure()
    _local.dataset_idx = v


def get_dataset_idx() -> int | None:
    _ensure()
    return _local.dataset_idx


def capture_suppressed() -> bool:
    _ensure()
    return _local.suppressed_depth > 0


@contextmanager
def suppress_capture() -> Iterator[None]:
    _ensure()
    _local.suppressed_depth += 1
    try:
        yield
    finally:
        _local.suppressed_depth -= 1


def in_checkpoint() -> bool:
    """Return True while a checkpoint_region is open on this thread."""
    _ensure()
    return _local.checkpoint_depth > 0


@contextmanager
def checkpoint_scope() -> Iterator[None]:
    """
    Mark the calling thread as being inside a checkpoint save.

    Thread-local, and the DCP writer runs its write loop on the calling thread at
    its default thread_count=1, so the writes a save issues see the scope that
    save opened.
    """
    _ensure()
    _local.checkpoint_depth += 1
    try:
        yield
    finally:
        _local.checkpoint_depth -= 1


_rank: int | None = None
_world_size: int | None = None
_worker_id: int | None = None


def set_rank(v: int | None) -> None:
    global _rank
    _rank = v


def get_rank() -> int | None:
    return _rank


def process_rank() -> int | None:
    """
    Return the rank of this process.

    Order: the default process group, else the rank that ``rank_tracker`` stored,
    else ``RANK``, else None. A process group wins so a programmatic
    ``init_process_group(rank=...)`` without ``RANK`` still stamps the right rank
    on worker files and scope marks.
    """
    dist = sys.modules.get("torch.distributed")
    if dist is not None:
        try:
            if dist.is_available() and dist.is_initialized():
                return int(dist.get_rank())
        except Exception:
            pass
    if _rank is not None:
        return _rank
    rank = os.environ.get("RANK", "").strip()
    return int(rank) if rank else None


def process_world_size() -> int | None:
    """
    Return the world size of this process.

    Order: the default process group, else the size that ``rank_tracker`` stored,
    else ``WORLD_SIZE``, else None.
    """
    dist = sys.modules.get("torch.distributed")
    if dist is not None:
        try:
            if dist.is_available() and dist.is_initialized():
                return int(dist.get_world_size())
        except Exception:
            pass
    if _world_size is not None:
        return _world_size
    ws = os.environ.get("WORLD_SIZE", "").strip()
    return int(ws) if ws else None


def set_world_size(v: int | None) -> None:
    global _world_size
    _world_size = v


def get_world_size() -> int | None:
    return _world_size


def set_worker_id(v: int | None) -> None:
    global _worker_id
    _worker_id = v


def get_worker_id() -> int | None:
    return _worker_id


# Module-local op_id counter — assigned to each storage_op_region, batch_region
# and checkpoint_region call.
# Process-local; workers fork after this is initialized so each worker
# starts fresh from whatever value the parent had at fork time. Workers and
# main never share IDs because (worker_id, op_id) is the key a mark listener
# should use, not op_id alone.
_op_id_counter = _itertools.count()


def next_op_id() -> int:
    return next(_op_id_counter)


# Process-wide trace identity set by enable_storage_capture. Not thread-local:
# every thread of the process writes the same backend hint and target.
_backend_hint: str | None = None
_target: str | None = None


def set_trace_identity(backend_hint: str | None, target: str | None) -> None:
    global _backend_hint, _target
    _backend_hint = backend_hint
    _target = target


def get_backend_hint() -> str | None:
    return _backend_hint


def get_target() -> str | None:
    return _target


# True only in a DataLoader worker whose patched worker loop ends its trace files when it stops. A worker
# that runs another loop (forked after the capture was disabled, or spawned) records nothing: no code would
# end its files. Process-wide, not thread-local: a worker process has one capture state.
_worker_capture_on = False


def set_worker_capture_on(v: bool) -> None:
    global _worker_capture_on
    _worker_capture_on = v


def worker_capture_on() -> bool:
    return _worker_capture_on


class BatchPosition:
    """
    The process-local numbers of the batch that this process fetches now.

    A worker gets the iterator number and the task index from its index queue wrapper.
    Main sets all three before each ``next()`` of a loader without workers. Main also sets
    the loader number and the iterator number before ``iter()``: torch forks the workers
    inside ``iter()``, and a forked worker inherits them. A worker serves one loader for
    its whole life: its index queue wrapper sets that loader number again on each task, after a loader
    that the dataset iterates inside a fetch set its own. ``loader_count`` is the number that the next
    loader to call ``iter()`` in this process gets. Main counts from 0. A worker counts from its pid
    times 2**32, so that its loaders take no number of main or of another worker. Not thread-local.
    """

    __slots__ = ("loader", "iterator", "task", "loader_count")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.loader = 0
        self.iterator = 0
        self.task = 0
        self.loader_count = 0


batch_position = BatchPosition()
