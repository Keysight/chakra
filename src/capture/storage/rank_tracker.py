# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Tracks DDP rank/world_size by wrapping torch.distributed.init_process_group.

After install_rank_tracker(), every call to torch.distributed.init_process_group
populates a process-wide rank/world_size in the ``_state`` module, which
_emit writes once into the global metadata region.
"""

from __future__ import annotations

import torch.distributed as dist

from ._state import set_rank, set_world_size

_ORIG_INIT = None
_ORIG_DESTROY = None
_INSTALLED = False


def _wrapped_init(*args, **kwargs):
    result = _ORIG_INIT(*args, **kwargs) if _ORIG_INIT else None
    if dist.is_initialized():
        try:
            set_rank(dist.get_rank())
            set_world_size(dist.get_world_size())
        except Exception:
            # Best-effort — never break the user's init_process_group call.
            pass
    return result


def _wrapped_destroy(*args, **kwargs):
    """
    Run the original destroy, then read the rank of the default group again.

    A destroy of a subgroup leaves the default group, and its rank, in place.
    """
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


def install_rank_tracker() -> None:
    global _ORIG_INIT, _ORIG_DESTROY, _INSTALLED
    if _INSTALLED:
        return
    _ORIG_INIT = dist.init_process_group
    _ORIG_DESTROY = dist.destroy_process_group
    dist.init_process_group = _wrapped_init  # type: ignore[assignment]
    dist.destroy_process_group = _wrapped_destroy  # type: ignore[assignment]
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
    global _INSTALLED
    if not _INSTALLED:
        return
    dist.init_process_group = _ORIG_INIT  # type: ignore[assignment]
    dist.destroy_process_group = _ORIG_DESTROY  # type: ignore[assignment]
    set_rank(None)
    set_world_size(None)
    _INSTALLED = False
