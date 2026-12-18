# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Monkey-patches torch.distributed.checkpoint.save to emit a checkpoint region.

The torch.save hook covers a single-process save of a whole object. Real
distributed training checkpoints through torch.distributed.checkpoint (DCP)
instead: every rank writes its own shard file, in parallel, into one checkpoint
directory. That path never reaches the torch.save hook in a useful shape -- DCP
calls torch.save once per write item into a stream it already opened, so the
hook would see hundreds of per-tensor "checkpoints" and no single save.

This module brackets the whole dcp.save call in one checkpoint region instead.
Inside it the per-item torch.save calls pass through (see torch_save_patch), and
the shard file's open / write / fsync / close land under the region as ordinary
fs storage_ops, because DCP opens its stream through pathlib -- which the posix
hook intercepts -- and writes to it from Python.

Current limitations -- both are the same defect, and both are measured, not
predicted. The checkpoint scope in _state is thread-local, so it does not reach
threads the save itself spawns:

  - thread_count > 1 on the FileSystemWriter fragments one logical save into one
    checkpoint region PER WRITER THREAD, because each writer thread misses the
    scope and its first per-item torch.save opens a region of its own. Measured
    at thread_count=4: 4 checkpoint regions and 4 ET thread roots instead of 1.
    The fs detail itself survives -- the same 157 sized write markers appear at
    thread_count=1 and at 4 -- so what is lost is attribution, not volume.
  - dcp.async_save stages the state dict and writes from a background executor
    thread. It is closer to working than the above: the bracket lands correctly,
    because async_save calls save() on that executor thread and this patch
    replaces the module attribute. Measured: 1 checkpoint region carrying all
    157 sized writes, on 2 ET thread roots.

Multiple ET thread roots are NOT fatal on their own -- trace_merge keeps one per
DataLoader worker on purpose, so each gets an independent data_deps spine. What
is unhandled is a secondary thread root inside MAIN's trace: trace_merge only
remaps the workers'.

Fixing both means making the checkpoint scope follow a save across the threads
it spawns, and extending trace_merge's secondary-thread-root remapping to main.
Until then, use the FileSystemWriter defaults (thread_count=1, sync_files=True),
which is what a bare dcp.save(state, checkpoint_id=path) already builds.

sync_files matters for a different reason and should not be turned off: it
fsyncs in the caller's context, which is the only reason a checkpoint's block
I/O is attributable at all. Buffered writeback is issued by kernel flusher
threads, which are outside the capture's tracked pids.
"""

from __future__ import annotations

import itertools
import os
import threading
from typing import Any

import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import state_dict_saver

from . import _hooks
from ._emit import checkpoint_region, emit_checkpoint
from ._patterns import file_uri
from ._state import capture_suppressed, in_checkpoint

_ORIG_DCP_SAVE: Any = None
_ORIG_PACKAGE_SAVE: Any = None
_BASE_DCP_SAVE: Any = None
_BASE_PACKAGE_SAVE: Any = None
_dcp_depth = threading.local()
_INSTALLED = False
# Module-level counter; ids are "dcp_save:<pid>:N". The pid keeps the ids of forked processes apart.
_CHECKPOINT_COUNTER = itertools.count()

# DCP names each rank's shard "__<rank>_<n>.distcp" (filesystem.py
# _StoragePrefix / DEFAULT_SUFFIX) and the coordinator rank additionally writes
# the checkpoint-wide ".metadata".
_SHARD_SUFFIX = ".distcp"
_METADATA_NAME = ".metadata"
_COORDINATOR_RANK = 0


def _target_dir(args, kwargs) -> str | None:
    """
    Return the checkpoint directory a dcp.save call writes into, or None.

    Either passed directly as checkpoint_id, or carried by the storage_writer
    the caller supplied instead. Torch still takes the writer as the second
    positional argument: ``dcp.save(state_dict, writer)``.
    """
    checkpoint_id = kwargs.get("checkpoint_id")
    if checkpoint_id is not None:
        return os.fspath(checkpoint_id)
    writer = args[1] if len(args) == 2 else kwargs.get("storage_writer")
    path = getattr(writer, "path", None)
    return os.fspath(path) if path is not None else None


def _shard_rank(kwargs) -> int:
    """
    Return the rank that names the shards of a dcp.save call: the rank in its process group.

    Without a process group, or with no_dist=True, DCP saves as rank 0, whatever RANK says.
    """
    if kwargs.get("no_dist") or not (dist.is_available() and dist.is_initialized()):
        return _COORDINATOR_RANK
    return dist.get_rank(kwargs.get("process_group"))


def _rank_files(directory: str, rank: int) -> dict[str, tuple[int, int, int]]:
    """
    Return (size, inode, mtime_ns) of each file of ``rank`` in the checkpoint directory, by name.

    The files of a rank are its shards, and the ``.metadata`` of the coordinator. Raise ``OSError``
    when the directory cannot be read.
    """
    prefix = f"__{rank}_"
    files = {}
    for name in os.listdir(directory):
        is_shard = name.startswith(prefix) and name.endswith(_SHARD_SUFFIX)
        is_metadata = name == _METADATA_NAME and rank == _COORDINATOR_RANK
        if is_shard or is_metadata:
            st = os.stat(os.path.join(directory, name))
            files[name] = (st.st_size, st.st_ino, st.st_mtime_ns)
    return files


def _bytes_written(directory: str | None, rank: int, before: dict[str, tuple[int, int, int]]) -> int:
    """
    Bytes THIS rank wrote into the checkpoint directory, or -1 if unknown.

    Per-rank rather than per-checkpoint: the marker rides in a per-rank trace,
    so summing the whole directory would report every rank's traffic on each of
    them. ``before`` is the ``_rank_files`` of the directory before the save: a file
    that the save did not create or change is of an earlier save, and does not count.
    """
    if directory is None:
        return -1
    try:
        after = _rank_files(directory, rank)
    except OSError:
        return -1
    return sum(stat[0] for name, stat in after.items() if before.get(name) != stat)


def _patched_dcp_save(*args, **kwargs):
    return _traced_save(_ORIG_DCP_SAVE, _BASE_DCP_SAVE, args, kwargs)


def _patched_package_save(*args, **kwargs):
    return _traced_save(_ORIG_PACKAGE_SAVE, _BASE_PACKAGE_SAVE, args, kwargs)


def _traced_save(original, base, args, kwargs):
    # A wrapper that another tool put on dcp.save can call state_dict_saver.save: that save is in the region.
    depth = getattr(_dcp_depth, "n", 0)
    if not _INSTALLED or depth:
        return (base or original)(*args, **kwargs)
    if capture_suppressed() or in_checkpoint():
        # Nested/suppressed: still call original (may be a user wrapper) under the depth guard.
        _dcp_depth.n = depth + 1
        try:
            return original(*args, **kwargs)
        finally:
            _dcp_depth.n = getattr(_dcp_depth, "n", 1) - 1
    _dcp_depth.n = depth + 1
    try:
        return _traced_save_body(original, args, kwargs)
    finally:
        _dcp_depth.n = getattr(_dcp_depth, "n", 1) - 1


def _traced_save_body(original, args, kwargs):
    directory = _target_dir(args, kwargs)
    uri = file_uri(directory) if directory is not None else "file:///<unknown>"
    cid = f"dcp_save:{os.getpid()}:{next(_CHECKPOINT_COUNTER)}"
    rank = _shard_rank(kwargs)
    try:
        # A directory that is not there yet has no files of an earlier save.
        before = _rank_files(directory, rank) if directory is not None else {}
    except OSError:
        before = {}
    total = -1
    try:
        with checkpoint_region(uri=uri, func="dcp.save", checkpoint_id=cid):
            result = original(*args, **kwargs)
        total = _bytes_written(directory, rank, before)
        return result
    finally:
        # Post-write metadata marker (zero-duration), like the torch.save hook's. A failed save
        # sends it too, with total_bytes -1: the merge needs one marker for each region, and the
        # files in the directory can be of an earlier save.
        emit_checkpoint(uri=uri, func="dcp.save", checkpoint_id=cid, total_bytes=total)


def install_dcp_patch() -> bool:
    """
    Patch both the package attribute and the module that defines it.

    A caller that imported `save` from either one is covered.

    Return True when this call installed the patch, False when it was installed before.
    """
    global _ORIG_DCP_SAVE, _ORIG_PACKAGE_SAVE, _BASE_DCP_SAVE, _BASE_PACKAGE_SAVE, _INSTALLED
    if _INSTALLED:
        return False
    # Each name keeps its own original: another tool can have wrapped the package attribute only.
    _ORIG_DCP_SAVE, dcp_fresh = _hooks.patch(state_dict_saver, "save", _patched_dcp_save, _ORIG_DCP_SAVE)
    if dcp_fresh or _BASE_DCP_SAVE is None:
        _BASE_DCP_SAVE = _ORIG_DCP_SAVE
    _ORIG_PACKAGE_SAVE, pkg_fresh = _hooks.patch(dcp, "save", _patched_package_save, _ORIG_PACKAGE_SAVE)
    if pkg_fresh or _BASE_PACKAGE_SAVE is None:
        _BASE_PACKAGE_SAVE = _ORIG_PACKAGE_SAVE
    _INSTALLED = True
    return True


def uninstall_dcp_patch() -> None:
    global _INSTALLED, _BASE_DCP_SAVE, _BASE_PACKAGE_SAVE
    if not _INSTALLED:
        return
    if _hooks.restore(dcp, "save", _patched_package_save, _ORIG_PACKAGE_SAVE) != "left":
        _BASE_PACKAGE_SAVE = None
    if _hooks.restore(state_dict_saver, "save", _patched_dcp_save, _ORIG_DCP_SAVE) != "left":
        _BASE_DCP_SAVE = None
    _INSTALLED = False
