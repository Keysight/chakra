# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Shared emit helpers used by every overlay hook layer.

Each hook calls a helper from here instead of building its own
``record_function`` region: posix_fallback uses ``storage_op_call(...)``,
dataset_wrapper uses ``batch_region(...)``, and torch_save_patch and dcp_patch
use the checkpoint helpers (torch_save_patch also ``storage_op_region(...)``).

Per-trace constants go in global metadata, not on every node. Stamping every
storage region with the same ``backend_type`` and ``target`` produces O(N)
duplicated attrs in the resulting Chakra ET. The trace's ``GlobalMetadata`` is a
better home for them. So this module emits a single ``chakra_global_metadata``
record_function region the first time any storage region fires in a window; a converter
can lift those fields out of the node graph and into the ET's ``GlobalMetadata`` at convert time.

A window starts at each ``enable_storage_capture(...)`` and each time a profiler starts
recording. Each trace file that a profiler writes gets its own metadata region.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Iterator

import torch
from torch.profiler import record_function

from . import _hooks, marks
from ._patterns import (
    KIND_BATCH,
    KIND_CHECKPOINT,
    KIND_GLOBAL_METADATA,
    KIND_STORAGE,
    encode,
)
from ._state import (
    capture_suppressed,
    checkpoint_scope,
    get_backend_hint,
    get_target,
    get_worker_id,
    next_op_id,
    process_rank,
    process_world_size,
)
from .fs_op_result import RESULT_FS_OP

_window = 0
_metadata_claim = threading.Lock()
_ORIG_RUN_ON_PROFILER_START: Any = None
_WINDOW_HOOK_INSTALLED = False


def _profiler_active() -> bool:
    """
    Return True while a profiler records, in any thread.

    A one-time mark sent at any other time is lost. The flag of ``torch.autograd`` is per thread:
    it is true only in the thread that entered the profiler. The trace observer records every
    thread, so the flag of the whole process is also tested. A torch version without that
    flag uses the per-thread flag alone.
    """
    return getattr(torch.autograd.profiler, "_is_profiler_enabled", False) or torch.autograd._profiler_enabled()


def start_window() -> None:
    """Start a new window: the next storage event in a profiler sends the metadata region again."""
    global _window, _metadata_claim
    _window += 1
    _metadata_claim = threading.Lock()


def current_window() -> int:
    """Return the number of the window. A hook compares it to send a one-time mark once per window."""
    return _window


def _run_on_profiler_start() -> None:
    if _WINDOW_HOOK_INSTALLED:
        start_window()
    _ORIG_RUN_ON_PROFILER_START()


def install_window_hook() -> bool:
    """
    Start a new window each time a profiler starts recording, also in a profiler schedule.

    Return True when this call installed the hook. A torch version without
    ``torch.autograd.profiler._run_on_profiler_start`` gets one window for each enable.
    """
    global _ORIG_RUN_ON_PROFILER_START, _WINDOW_HOOK_INSTALLED
    if _WINDOW_HOOK_INSTALLED or not hasattr(torch.autograd.profiler, "_run_on_profiler_start"):
        return False
    _ORIG_RUN_ON_PROFILER_START, _ = _hooks.patch(
        torch.autograd.profiler, "_run_on_profiler_start", _run_on_profiler_start, _ORIG_RUN_ON_PROFILER_START
    )
    _WINDOW_HOOK_INSTALLED = True
    return True


def uninstall_window_hook() -> None:
    global _WINDOW_HOOK_INSTALLED
    if not _WINDOW_HOOK_INSTALLED:
        return
    _hooks.restore(
        torch.autograd.profiler, "_run_on_profiler_start", _run_on_profiler_start, _ORIG_RUN_ON_PROFILER_START
    )
    _WINDOW_HOOK_INSTALLED = False


def _ensure_global_metadata_emitted() -> None:
    """
    Emit the ``chakra_global_metadata`` region once per window, from any thread.

    Emitted lazily, on the first storage event that fires inside an active
    profiler. While no profiler is active (a warm-up epoch, for example),
    do nothing and leave the claim free: the next event tries again.

    Per-trace identity (``backend_type``, ``target``, ``rank``, ``world_size``)
    is emitted here once and can be lifted by a converter
    into the ET's ``GlobalMetadata`` at convert time. We do NOT stamp these
    onto every node — every event in a per-rank, per-worker trace shares
    the same rank/world_size, so emitting them N times would be redundant.
    """
    if not _profiler_active():
        return
    # A claim that is never released, not a lock around the emit: a worker that forks while another
    # thread emits must not inherit a lock that nobody releases. A new window brings a new claim.
    if not _metadata_claim.acquire(blocking=False):
        return
    bh = get_backend_hint()
    tg = get_target()
    rank = process_rank()
    ws = process_world_size()
    wid = get_worker_id()
    fields: dict[str, str | int | bool] = {}
    if bh is not None:
        fields["backend_type"] = bh
    if tg is not None:
        fields["target"] = tg
    if rank is not None:
        fields["rank"] = rank
    if ws is not None:
        fields["world_size"] = ws
    if wid is not None:
        fields["worker_id"] = wid
    if not fields:
        return
    with record_function(encode(KIND_GLOBAL_METADATA, **fields)):
        pass


@contextmanager
def storage_op_call(**fields) -> Iterator[None]:
    """
    Open a ``storage_op|...`` span around ONE fs call, so the node's start and duration are the call's own.

    Unlike ``storage_op_region`` it takes no ``op_id`` and no ``op`` marks: events that a
    tracer sees are attributed to the enclosing getitem or checkpoint region. A field known
    only after the call returns goes in ``emit_fs_op_result``, inside the with-block.
    """
    if capture_suppressed():
        yield
        return
    _ensure_global_metadata_emitted()
    with record_function(encode(KIND_STORAGE, **fields)):
        yield


def emit_fs_op_result(size_bytes: int) -> None:
    """
    Emit the zero-duration result marker of the enclosing ``storage_op_call``.

    ``trace_merge`` folds it into that span (``fs_op_result``).
    """
    if capture_suppressed():
        return
    with record_function(encode(KIND_STORAGE, storage_level="fs", fs_op=RESULT_FS_OP, size_bytes=int(size_bytes))):
        pass


def emit_checkpoint(**fields) -> None:
    """
    Emit a zero-duration ``checkpoint|...`` marker.

    Use for the post-write metadata marker carrying ``total_bytes``. For the
    bracketing ``checkpoint`` region around the actual save, use
    ``checkpoint_region(...)``. ``trace_merge`` folds this marker into that
    region (see ``checkpoint_total``).
    """
    if capture_suppressed():
        return
    _ensure_global_metadata_emitted()
    with record_function(encode(KIND_CHECKPOINT, **fields)):
        pass


def emit_batch(**fields) -> None:
    """
    Emit a zero-duration ``batch|...`` marker.

    Use for the per-batch DataLoader markers that carry only metadata and do not
    enclose work -- the ``dl_kind=recipe`` / ``iter`` / ``consume`` rebuild markers.
    For the spanning ``__getitem__`` region (which parents nested storage events)
    use ``batch_region(...)`` instead.
    """
    if capture_suppressed():
        return
    _ensure_global_metadata_emitted()
    with record_function(encode(KIND_BATCH, **fields)):
        pass


@contextmanager
def storage_op_region(**fields) -> Iterator[None]:
    """
    Open a ``storage_op|...`` region that encloses the with-block.

    Children pushed onto the RecordFunction stack while this region is active
    become its descendants in the ET dep graph (their ``ctrl_deps`` point at
    this region's node id).

    Use for spanning events — e.g. the ``torch.save`` / ``torch.load`` bracket
    that should be the parent of any nested ``open``/``read``/``close``
    that fire during it.

    Also bookends the region with ``marks.enter("op", op_id)`` /
    ``marks.exit("op", op_id)`` marks. A tracer that listens to marks can use them to
    stamp the active ``op_id`` onto every event it sees
    for the current thread while the region is live. ``op_id`` is a
    process-local incrementing counter; (worker_id, op_id) is the
    key that a listener should use.

    The op_id is also encoded into the region name, so a later step can join the
    region to those events -- see ``batch_region``.
    """
    if capture_suppressed():
        yield
        return
    _ensure_global_metadata_emitted()
    op_id = next_op_id()
    marks.enter("op", op_id)
    try:
        with record_function(encode(KIND_STORAGE, **fields, op_id=op_id)):
            yield
    finally:
        marks.exit("op", op_id)


@contextmanager
def batch_region(**fields) -> Iterator[None]:
    """
    Open a ``batch|...`` region for DataLoader work (the __getitem__ wrapper, per-batch sync).

    Mirrors ``storage_op_region`` including the ``op`` enter /
    exit mark bookends, so kernel events that fire during the
    batch keep their (worker_id, op_id) attribution in a tracer that listens to marks.

    The op_id is also encoded into the region name, so a later step can join the region to
    those events on the same (worker_id, op_id) that the tracer stamped them with.
    """
    if capture_suppressed():
        yield
        return
    _ensure_global_metadata_emitted()
    op_id = next_op_id()
    marks.enter("op", op_id)
    try:
        with record_function(encode(KIND_BATCH, **fields, op_id=op_id)):
            yield
    finally:
        marks.exit("op", op_id)


@contextmanager
def checkpoint_region(**fields) -> Iterator[None]:
    """
    Open a ``checkpoint|...`` region around the save call.

    Use to bracket the actual save call so any nested storage events appear as
    descendants of the checkpoint node.

    ``op_id`` marks the region for attribution of kernel events.
    """
    if capture_suppressed():
        yield
        return
    _ensure_global_metadata_emitted()
    op_id = next_op_id()
    marks.enter("op", op_id)
    try:
        with record_function(encode(KIND_CHECKPOINT, **fields, op_id=op_id)), checkpoint_scope():
            yield
    finally:
        marks.exit("op", op_id)
