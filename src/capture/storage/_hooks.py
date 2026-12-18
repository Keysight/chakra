# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Install and remove one hook on an attribute, without removing a wrapper that another tool put on top.

A tool can wrap a hooked attribute while the capture is on. The disable then leaves the hook in place
below that wrapper, and a hook that is not installed passes each call through to a stable base original.

A later install skips while any wrapper that still reaches the hook is on top (so it does not save the
wrapper as ``_ORIG_*`` and recurse). If the wrapper was replaced with one that no longer calls the hook,
or the hook was removed from the attribute entirely (for example a ``mock.patch`` ended), the install
puts the hook back.
"""

from __future__ import annotations

import functools
from typing import Any, Literal

try:
    from unittest.mock import DEFAULT as _MOCK_DEFAULT
except ImportError:  # pragma: no cover
    _MOCK_DEFAULT = object()

# (owner, name) -> wrapper left on top when uninstall left the hook under it.
_LEFT_IN_PLACE: dict[tuple[int, str], Any] = {}

RestoreStatus = Literal["removed", "left", "orphaned"]

# Cap the walk so getattr factories (xmlrpc method, mock.call) cannot recurse forever.
_MAX_DEPTH = 24
_MAX_SEEN = 64


def _value_reaches_hook(contents: Any, hook: Any, _seen: set[int], _depth: int) -> bool:
    """Return True when ``contents`` is ``hook`` or a structure that still reaches it."""
    if contents is hook:
        return True
    if contents is None or _depth > _MAX_DEPTH or len(_seen) > _MAX_SEEN:
        return False
    if isinstance(contents, (list, tuple, set, frozenset)):
        return any(_value_reaches_hook(x, hook, _seen, _depth + 1) for x in contents)
    if isinstance(contents, dict):
        return any(_value_reaches_hook(x, hook, _seen, _depth + 1) for x in contents.values())
    if callable(contents):
        return _calls_hook(contents, hook, _seen=_seen, _depth=_depth + 1)
    # Nested plain object (``self.state.orig``).
    if not isinstance(contents, type) and (hasattr(contents, "__dict__") or hasattr(type(contents), "__slots__")):
        return _instance_attrs_reach_hook(contents, hook, _seen, _depth + 1)
    return False


def _instance_attrs_reach_hook(  # noqa: C901 (one walk over instance, slots, and class attrs)
    obj: Any, hook: Any, _seen: set[int], _depth: int = 0
) -> bool:
    """Return True when an instance or class attribute still reaches ``hook``."""
    if obj is None or isinstance(obj, type) or _depth > _MAX_DEPTH or len(_seen) > _MAX_SEEN:
        return False
    values: list[Any] = []
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        values.extend(d.values())
    slots = getattr(type(obj), "__slots__", ())
    if isinstance(slots, str):
        slots = (slots,)
    for slot in slots or ():
        if slot.startswith("__") and slot.endswith("__"):
            continue
        try:
            values.append(getattr(obj, slot))
        except AttributeError:
            continue
    # Class attributes (``class W: fn = hook``).
    for cls in type(obj).__mro__:
        if cls is object:
            break
        for name, value in cls.__dict__.items():
            if name.startswith("__"):
                continue
            values.append(value)
    return any(_value_reaches_hook(contents, hook, _seen, _depth + 1) for contents in values)


def _calls_hook(  # noqa: C901 (one walk over each wrapper shape that can hold the hook)
    obj: Any,
    hook: Any,
    *,
    _seen: set[int] | None = None,
    _depth: int = 0,
) -> bool:
    """Return True when ``obj`` is ``hook`` or a thin wrapper that still calls ``hook``."""
    if obj is None:
        return False
    if obj is hook:
        return True
    if _depth > _MAX_DEPTH:
        return False
    oid = id(obj)
    if _seen is None:
        _seen = set()
    if oid in _seen or len(_seen) > _MAX_SEEN:
        return False
    _seen.add(oid)

    # Probe mock / wraps via object.__getattribute__ only. Plain getattr on xmlrpc
    # methods or mock.call fabricates a new object per name and never ends.
    def _own(name: str) -> tuple[bool, Any]:
        try:
            return True, object.__getattribute__(obj, name)
        except AttributeError:
            return False, None

    has_side, side = _own("side_effect")
    has_wraps, wraps = _own("_mock_wraps")
    if has_side or has_wraps:
        if has_side and side is not None and side is not _MOCK_DEFAULT:
            if callable(side):
                return _calls_hook(side, hook, _seen=_seen, _depth=_depth + 1)
            # Exception / iterable side_effect: wraps is not used.
            return False
        if wraps is not None and _calls_hook(wraps, hook, _seen=_seen, _depth=_depth + 1):
            return True

    has_wrapped, wrapped = _own("__wrapped__")
    if has_wrapped and wrapped is not None and _calls_hook(wrapped, hook, _seen=_seen, _depth=_depth + 1):
        return True

    if isinstance(obj, functools.partial):
        if _calls_hook(obj.func, hook, _seen=_seen, _depth=_depth + 1):
            return True
        for arg in obj.args:
            if _value_reaches_hook(arg, hook, _seen, _depth + 1):
                return True
        for arg in obj.keywords.values():
            if _value_reaches_hook(arg, hook, _seen, _depth + 1):
                return True

    # Bound method: ``Holder(hook).invoke`` keeps the hook on the instance, not in a closure.
    has_self, self_obj = _own("__self__")
    if (
        has_self
        and self_obj is not None
        and self_obj is not obj
        and (
            _instance_attrs_reach_hook(self_obj, hook, _seen, _depth + 1)
            or _calls_hook(self_obj, hook, _seen=_seen, _depth=_depth + 1)
        )
    ):
        return True
    has_func, func = _own("__func__")
    if has_func and func is not None and func is not obj and _calls_hook(func, hook, _seen=_seen, _depth=_depth + 1):
        return True

    # Default args (``def w(*a, _i=hook):``) and closure cells both keep the hook.
    has_defaults, defaults = _own("__defaults__")
    if has_defaults and isinstance(defaults, tuple):
        for contents in defaults:
            if _value_reaches_hook(contents, hook, _seen, _depth + 1):
                return True
    has_kw, kwdefaults = _own("__kwdefaults__")
    if has_kw and isinstance(kwdefaults, dict):
        for contents in kwdefaults.values():
            if _value_reaches_hook(contents, hook, _seen, _depth + 1):
                return True
    has_closure, closure = _own("__closure__")
    if has_closure and isinstance(closure, tuple):
        for cell in closure:
            try:
                contents = cell.cell_contents
            except (ValueError, AttributeError):
                continue
            if _value_reaches_hook(contents, hook, _seen, _depth + 1):
                return True

    # Module-level ``inner = hook; def w(): return inner()`` has no closure: the name is global.
    # Also ``state = {"delegate": hook}``: the dict lives in globals / closure and is walked above.
    has_code, code = _own("__code__")
    has_globals, globals_dict = _own("__globals__")
    if has_code and has_globals and code is not None and isinstance(globals_dict, dict):
        co_names = getattr(code, "co_names", ())
        if isinstance(co_names, tuple):
            for name in co_names:
                if name not in globals_dict:
                    continue
                if _value_reaches_hook(globals_dict[name], hook, _seen, _depth + 1):
                    return True

    # Callable instance that keeps the hook in an attribute (``self.fn = hook``).
    return bool(callable(obj) and not has_code and _instance_attrs_reach_hook(obj, hook, _seen, _depth + 1))


def patch(owner: Any, name: str, hook: Any, original: Any) -> tuple[Any, bool]:
    """
    Put `hook` on ``owner.name`` and return ``(original_for_hook, reinstalled)``.

    `original` is the one that an earlier install saved, or None. A hook still on top, or any wrapper
    that still reaches the hook, keeps the attribute as-is (``reinstalled=False``).
    """
    key = (id(owner), name)
    current = getattr(owner, name, None)
    if current is hook:
        return original, False
    if _calls_hook(current, hook):
        # Same leave-in-place wrapper, a stacked re-wrap, or any shape that still reaches the hook.
        _LEFT_IN_PLACE[key] = current
        return original, False
    _LEFT_IN_PLACE.pop(key, None)
    setattr(owner, name, hook)
    return current, True


def restore(owner: Any, name: str, hook: Any, original: Any) -> RestoreStatus:
    """
    Put `original` back on ``owner.name`` when `hook` is still on top.

    Returns:
        ``removed``: the hook was on top and was replaced with ``original``.
        ``left``: a wrapper that still calls the hook is on top; the hook stays under it.
        ``orphaned``: the attribute no longer reaches the hook (for example a mock ended).
    """
    key = (id(owner), name)
    current = getattr(owner, name, None)
    if current is hook:
        setattr(owner, name, original)
        _LEFT_IN_PLACE.pop(key, None)
        return "removed"
    if original is not None and _calls_hook(current, hook):
        _LEFT_IN_PLACE[key] = current
        return "left"
    _LEFT_IN_PLACE.pop(key, None)
    return "orphaned"
