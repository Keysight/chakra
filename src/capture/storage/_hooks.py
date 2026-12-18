# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Install and remove one hook on an attribute, without removing a wrapper that another tool put on top.

A tool can wrap a hooked attribute while the capture is on. The disable then leaves the hook in place
below that wrapper, and a hook that is not installed passes each call through. A later install must not
save that wrapper as the original and wrap it again: the wrapper calls the hook, which would call the wrapper.
"""

from __future__ import annotations

from typing import Any

# The (owner, name) of each hook that an uninstall left in place below a later wrapper.
_LEFT_IN_PLACE: set[tuple[int, str]] = set()


def patch(owner: Any, name: str, hook: Any, original: Any) -> Any:
    """
    Put `hook` on ``owner.name`` and return the original that the hook calls.

    `original` is the one that an earlier install saved, or None. A hook still in place keeps it.
    """
    key = (id(owner), name)
    current = getattr(owner, name, None)
    if current is hook or (key in _LEFT_IN_PLACE and current is not original):
        # The hook, or a wrapper that calls it, is there: the hook runs again when it is installed.
        return original
    _LEFT_IN_PLACE.discard(key)
    setattr(owner, name, hook)
    return current


def restore(owner: Any, name: str, hook: Any, original: Any) -> None:
    """Put `original` back on ``owner.name``, unless a later wrapper replaced `hook`: then leave the hook in place."""
    key = (id(owner), name)
    if getattr(owner, name, None) is hook:
        setattr(owner, name, original)
        _LEFT_IN_PLACE.discard(key)
    elif original is not None:
        _LEFT_IN_PLACE.add(key)
