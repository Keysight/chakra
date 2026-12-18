# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Tracks DDP rank/world_size by wrapping torch.distributed.init_process_group.

After install_rank_tracker(), every call to torch.distributed.init_process_group
populates a process-wide rank/world_size in the ``_state`` module, which
_emit writes once into the global metadata region.
"""

from __future__ import annotations

import threading

import torch.distributed as dist

from . import _hooks
from ._state import set_rank, set_world_size

_ORIG_INIT = None
_ORIG_DESTROY = None
_BASE_INIT = None
_BASE_DESTROY = None
_init_depth = threading.local()
_destroy_depth = threading.local()
_INSTALLED = False


def _wrapped_init(*args, **kwargs):
    depth = getattr(_init_depth, "n", 0)
    call = _BASE_INIT or _ORIG_INIT
    if not _INSTALLED or depth:
        return call(*args, **kwargs) if call else None
    _init_depth.n = depth + 1
    try:
        result = _ORIG_INIT(*args, **kwargs) if _ORIG_INIT else None
        if dist.is_initialized():
            try:
                set_rank(dist.get_rank())
                set_world_size(dist.get_world_size())
            except Exception:
                # Best-effort — never break the user's init_process_group call.
                pass
        return result
    finally:
        _init_depth.n = getattr(_init_depth, "n", 1) - 1


def _wrapped_destroy(*args, **kwargs):
    """
    Run the original destroy, then read the rank of the default group again.

    A destroy of a subgroup leaves the default group, and its rank, in place.
    """
    depth = getattr(_destroy_depth, "n", 0)
    call = _BASE_DESTROY or _ORIG_DESTROY
    if not _INSTALLED or depth:
        return call(*args, **kwargs) if call else None
    _destroy_depth.n = depth + 1
    try:
        try:
            return _ORIG_DESTROY(*args, **kwargs) if _ORIG_DESTROY else None
        finally:
            try:
                if dist.is_initialized():
                    set_rank(dist.get_rank())
                    set_world_size(dist.get_world_size())
                else:
                    set_rank(None)
                    set_world_size(None)
            except BaseException:
                # The result of the original destroy replaces the error.
                if not _ORIG_DESTROY:
                    raise
    finally:
        _destroy_depth.n = getattr(_destroy_depth, "n", 1) - 1


def install_rank_tracker() -> None:
    global _ORIG_INIT, _ORIG_DESTROY, _BASE_INIT, _BASE_DESTROY, _INSTALLED
    if _INSTALLED:
        return
    _ORIG_INIT, init_fresh = _hooks.patch(dist, "init_process_group", _wrapped_init, _ORIG_INIT)
    if init_fresh or _BASE_INIT is None:
        _BASE_INIT = _ORIG_INIT
    _ORIG_DESTROY, destroy_fresh = _hooks.patch(dist, "destroy_process_group", _wrapped_destroy, _ORIG_DESTROY)
    if destroy_fresh or _BASE_DESTROY is None:
        _BASE_DESTROY = _ORIG_DESTROY
    _INSTALLED = True
    # If init_process_group was called before install (rare but possible),
    # populate state now.
    if dist.is_initialized():
        try:
            set_rank(dist.get_rank())
            set_world_size(dist.get_world_size())
        except Exception:
            pass


def uninstall_rank_tracker() -> None:
    global _INSTALLED, _BASE_INIT, _BASE_DESTROY
    if not _INSTALLED:
        return
    if _hooks.restore(dist, "init_process_group", _wrapped_init, _ORIG_INIT) != "left":
        _BASE_INIT = None
    if _hooks.restore(dist, "destroy_process_group", _wrapped_destroy, _ORIG_DESTROY) != "left":
        _BASE_DESTROY = None
    set_rank(None)
    set_world_size(None)
    _INSTALLED = False
