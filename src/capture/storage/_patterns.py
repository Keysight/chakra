# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Encoding and parsing for record_function name strings the overlay emits.

Format: <kind>|<key>=<val>|<key>=<val>...
A value escapes each '%', '|', '"', backslash, control character and lone surrogate as the %XX of its
UTF-8 bytes. The trace observer writes a name between JSON quotes and escapes nothing, so a raw '"',
backslash or control character makes the host trace invalid JSON. A reader changes each %XX back.
Keys must be ASCII identifiers.
"""

from __future__ import annotations

import os
import re
import urllib.parse
from typing import Any

KIND_STORAGE = "storage_op"
KIND_BATCH = "batch"
KIND_CHECKPOINT = "checkpoint"
KIND_GLOBAL_METADATA = "chakra_global_metadata"
_KNOWN_KINDS = (KIND_STORAGE, KIND_BATCH, KIND_CHECKPOINT, KIND_GLOBAL_METADATA)

_UNSAFE = re.compile('[%|"\\\\\x00-\x1f\ud800-\udfff]')


def _escape_char(match: re.Match) -> str:
    char = match.group()
    try:
        # A path that os.fsdecode read from bytes that are not UTF-8 holds them as \udc80-\udcff.
        data = char.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:
        data = char.encode("utf-8", "surrogatepass")
    return "".join(f"%{byte:02X}" for byte in data)


def encode(kind: str, /, **fields: Any) -> str:
    """
    Encode a structured record_function name.

    Args:
        kind: One of KIND_STORAGE, KIND_CHECKPOINT, or KIND_GLOBAL_METADATA.
        **fields: Key-value pairs to encode. Values are converted to strings.
                  A '%', '|', '"', backslash, control character or lone surrogate in a value is written as %XX.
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
        parts.append(f"{k}={_UNSAFE.sub(_escape_char, str(v))}")
    return "|".join(parts)


def file_uri(path) -> str:
    """
    Return the file:// URI of a local path (str, bytes or os.PathLike).

    A relative path is made absolute. Each byte that a URI path cannot hold is %XX, so a '%' of the file name
    is %25 and a byte that is not UTF-8 stays a byte: the URI is ASCII.
    """
    return "file://" + urllib.parse.quote_from_bytes(os.path.abspath(os.fsencode(path)))


def decode_value(value: str) -> str:
    """Change each %XX of an escaped field value back. It reads the older '%25' and '%7C' escapes too."""
    return urllib.parse.unquote(value, errors="surrogateescape")


def parse(name: str) -> tuple[str, dict[str, str]] | None:
    """
    Parse a structured record_function name.

    Args:
        name: String to parse.

    Returns:
        (kind, fields_dict) if the string matches the overlay format,
        None otherwise.

    The returned fields dict maps keys to string values. A value is decoded: see ``decode_value``.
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
        fields[k] = decode_value(v)
    return head, fields


# A worker_id field in a marker name, e.g. batch|dl_kind=produce|seq=4|worker_id=1.
_NAME_WORKER_ID_RE = re.compile(r"\|worker_id=(-?\d+)(?:\||$)")


def name_worker_id(node: dict) -> int | None:
    """Return the worker_id a marker's name carries (produce, getitem), or None."""
    m = _NAME_WORKER_ID_RE.search(node["name"])
    return None if m is None else int(m.group(1))
