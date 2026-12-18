# Copyright (c) 2026 Keysight Technologies, Inc.

"""Monkey-patches torch.save / torch.load to emit checkpoint + storage_op regions."""

from __future__ import annotations

import io
import itertools
import os
import threading
from typing import Any

import torch

from . import _hooks, posix_fallback
from ._emit import (
    checkpoint_region,
    emit_checkpoint,
    emit_fs_op_result,
    storage_op_region,
)
from ._patterns import file_uri
from ._state import (
    capture_suppressed,
    get_dataset_idx,
    in_checkpoint,
    suppress_capture,
)

_ORIG_SAVE: Any = None
_ORIG_LOAD: Any = None
_BASE_SAVE: Any = None
_BASE_LOAD: Any = None
_save_depth = threading.local()
_load_depth = threading.local()
_INSTALLED = False


def _depth_get(local: threading.local) -> int:
    return getattr(local, "n", 0)


def _depth_add(local: threading.local, delta: int) -> None:
    local.n = _depth_get(local) + delta
# Module-level counter so each torch.save call gets a unique checkpoint_id
# even when multiple saves go to the same path. itertools.count is thread-safe
# under CPython's GIL. Format: "torch_save:<pid>:N" so the source is grep-able. The pid keeps
# the ids of forked DataLoader workers apart: each worker starts from the count of main at the fork.
_CHECKPOINT_COUNTER = itertools.count()


def _is_path(f) -> bool:
    return isinstance(f, (str, bytes, os.PathLike))


def _path_of(f) -> str | None:
    """Return the path of a save or load target: the path itself, or the name of an open file. None for a buffer."""
    if _is_path(f):
        return os.fsdecode(f)
    name = getattr(f, "name", None)
    return os.fsdecode(name) if isinstance(name, (str, bytes)) else None


def _uri_of(f, path: str | None) -> str:
    """Return the file:// uri of a path, or the type of a buffer, e.g. ``<BytesIO>``."""
    return file_uri(path) if path is not None else f"<{type(f).__name__}>"


def _tell(f) -> int | None:
    try:
        return int(f.tell())
    except Exception:
        return None


def _path_size(f) -> int:
    try:
        return os.path.getsize(f)
    except OSError:
        return -1


def _saved_size(f, start: int | None) -> int:
    """
    Return the bytes that a save wrote, or -1 when unknown.

    For a path, the size of the file. For a file object, how far its position moved: the
    object can hold other data, and its last bytes can still be in a buffer.
    """
    if _is_path(f):
        return _path_size(f)
    end = _tell(f)
    return end - start if start is not None and end is not None else -1


def _load_size(f) -> int:
    """
    Return the bytes that a load reads, or -1 when unknown.

    For a path, the size of the file. For a file object, the bytes from its position to its end: the
    zip reader of torch reads up to the end. The position stays where it was.
    """
    if _is_path(f):
        return _path_size(f)
    start = _tell(f)
    if start is None:
        return -1
    try:
        f.seek(0, io.SEEK_END)
        end = int(f.tell())
        f.seek(start)
    except Exception:
        return -1
    return end - start


def _seed_inode(path) -> bool:
    """
    Create the file of a save to a path under a scoped root, and send its inode before the save writes.

    The page events of the first writes are gated on the inode scope. No O_TRUNC: torch truncates the
    file itself. Mode ``0o666`` matches a normal create: the process umask clears world/group write.
    A file that is already there keeps its mode. Return True when the mark was sent.
    """
    if not posix_fallback._in_scoped_root(path):
        return False
    try:
        # Same mode torch.save uses for a new path; umask applies. Not world-writable after umask.
        fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o666)  # codeql[py/overly-permissive-file]
    except OSError:
        return False
    try:
        posix_fallback._maybe_scope_inode(path, fd)
    finally:
        os.close(fd)
    return True


def _patched_save(obj, f, *args, **kwargs):
    if not _INSTALLED or _depth_get(_save_depth):
        return (_BASE_SAVE or _ORIG_SAVE)(obj, f, *args, **kwargs)
    _depth_add(_save_depth, 1)
    try:
        return _patched_save_body(obj, f, *args, **kwargs)
    finally:
        _depth_add(_save_depth, -1)


def _patched_save_body(obj, f, *args, **kwargs):
    if in_checkpoint():
        # torch.distributed.checkpoint calls torch.save once per write item into a
        # stream it already opened. Pass through: the writes the save issues on that
        # stream are captured by the posix hook and land under the enclosing region on
        # their own.
        return _ORIG_SAVE(obj, f, *args, **kwargs)
    uri = _uri_of(f, _path_of(f))
    start = None if _is_path(f) else _tell(f)
    cid = f"torch_save:{os.getpid()}:{next(_CHECKPOINT_COUNTER)}"
    size = -1
    # Bracket the save in a checkpoint_region with a child typed fs_op=write region that
    # carries the bytes of the save. The file ops of the save itself are suppressed, as in a
    # load: a write to an open file, or a legacy-format save, would count its bytes again.
    # checkpoint_id stamps all three so a converter can group by it when a path is overwritten.
    try:
        with (
            checkpoint_region(uri=uri, func="torch.save", checkpoint_id=cid),
            storage_op_region(
                storage_level="fs", fs_op="write", func="torch.save", pathname=uri, sync=True, checkpoint_id=cid
            ),
        ):
            with suppress_capture():
                # torch opens a path in C: the open hooks do not see it.
                seeded = _is_path(f) and _seed_inode(f)
                result = _ORIG_SAVE(obj, f, *args, **kwargs)
            if _is_path(f) and not seeded:
                posix_fallback.scope_inode(f)
            size = _saved_size(f, start)
            emit_fs_op_result(size)
            return result
    finally:
        # Post-write metadata marker (zero-duration; nothing nested under it). A failed save
        # sends it too: the merge needs one marker for each region.
        emit_checkpoint(uri=uri, func="torch.save", total_bytes=size, checkpoint_id=cid)


def _patched_load(f, *args, **kwargs):
    if not _INSTALLED or _depth_get(_load_depth):
        return (_BASE_LOAD or _ORIG_LOAD)(f, *args, **kwargs)
    _depth_add(_load_depth, 1)
    try:
        return _patched_load_body(f, *args, **kwargs)
    finally:
        _depth_add(_load_depth, -1)


def _patched_load_body(f, *args, **kwargs):
    if _is_path(f):
        # The load opens the file with capture suppressed: the open hooks send no inode mark.
        posix_fallback.scope_inode(f)
    fields: dict[str, object] = {
        "storage_level": "fs",
        "fs_op": "read",
        "func": "torch.load",
        "pathname": _uri_of(f, _path_of(f)),
        "size_bytes": _load_size(f),
    }
    didx = get_dataset_idx()
    if didx is not None:
        fields["idx"] = didx
    # Nested file ops are suppressed (suppress_capture below); this region
    # stands for the whole load.
    with storage_op_region(**fields), suppress_capture():
        return _ORIG_LOAD(f, *args, **kwargs)


def install_torch_save_patch() -> bool:
    """
    Patch torch.save and torch.load.

    Return True when this call installed the patch, False when it was installed before.
    """
    global _ORIG_SAVE, _ORIG_LOAD, _BASE_SAVE, _BASE_LOAD, _INSTALLED
    if _INSTALLED:
        return False
    _ORIG_SAVE, save_fresh = _hooks.patch(torch, "save", _patched_save, _ORIG_SAVE)
    if save_fresh or _BASE_SAVE is None:
        _BASE_SAVE = _ORIG_SAVE
    _ORIG_LOAD, load_fresh = _hooks.patch(torch, "load", _patched_load, _ORIG_LOAD)
    if load_fresh or _BASE_LOAD is None:
        _BASE_LOAD = _ORIG_LOAD
    _INSTALLED = True
    return True


def uninstall_torch_save_patch() -> None:
    global _INSTALLED, _BASE_SAVE, _BASE_LOAD
    if not _INSTALLED:
        return
    if _hooks.restore(torch, "save", _patched_save, _ORIG_SAVE) != "left":
        _BASE_SAVE = None
    if _hooks.restore(torch, "load", _patched_load, _ORIG_LOAD) != "left":
        _BASE_LOAD = None
    _INSTALLED = False
