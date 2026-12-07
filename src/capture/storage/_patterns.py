# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Encoding and parsing for record_function name strings the overlay emits.

Format: <kind>|<key>=<val>|<key>=<val>...
A '|' in a value is written as '%7C'. A reader does not change it back.
Keys must be ASCII identifiers.
"""

from __future__ import annotations

import re
from typing import Any

KIND_STORAGE = "storage_op"
KIND_BATCH = "batch"
KIND_CHECKPOINT = "checkpoint"
KIND_GLOBAL_METADATA = "chakra_global_metadata"
_KNOWN_KINDS = (KIND_STORAGE, KIND_BATCH, KIND_CHECKPOINT, KIND_GLOBAL_METADATA)


def encode(kind: str, **fields: Any) -> str:
    """
    Encode a structured record_function name.

    Args:
        kind: One of KIND_STORAGE, KIND_CHECKPOINT, or KIND_GLOBAL_METADATA.
        **fields: Key-value pairs to encode. Values are converted to strings.
                  A '|' in a value is written as '%7C', because a path can contain it.
                  A key must not be empty and must not contain '|' or '='.

    Returns:
        Encoded string of form: kind|key=val|key=val...

    Raises:
        ValueError: If kind is unknown, or if a key is empty or contains '|' or '='.
    """
    if kind not in _KNOWN_KINDS:
        raise ValueError(f"unknown overlay kind: {kind!r}")
    parts = [kind]
    for k, v in fields.items():
        if not k or "|" in k or "=" in k:
            raise ValueError(f"field name {k!r} is empty or contains '|' or '='")
        parts.append(f"{k}={str(v).replace('|', '%7C')}")
    return "|".join(parts)


def parse(name: str) -> tuple[str, dict[str, str]] | None:
    """
    Parse a structured record_function name.

    Args:
        name: String to parse.

    Returns:
        (kind, fields_dict) if the string matches the overlay format,
        None otherwise.

    The returned fields dict maps keys to string values.
    """
    if "|" not in name:
        return None
    head, _, rest = name.partition("|")
    if head not in _KNOWN_KINDS:
        return None
    fields: dict[str, str] = {}
    for part in rest.split("|"):
        if "=" not in part:
            return None
        k, _, v = part.partition("=")
        fields[k] = v
    return head, fields


# A worker_id field in a marker name, e.g. batch|dl_kind=produce|seq=4|worker_id=1.
_NAME_WORKER_ID_RE = re.compile(r"\|worker_id=(-?\d+)(?:\||$)")


def name_worker_id(node: dict) -> int | None:
    """Return the worker_id a marker's name carries (produce, getitem), or None."""
    m = _NAME_WORKER_ID_RE.search(node["name"])
    return None if m is None else int(m.group(1))
