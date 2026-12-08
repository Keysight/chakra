"""
Sample-ID helpers shared by the linter and its rule families.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections.abc import Hashable, Iterable
from typing import TypeVar

Key = TypeVar("Key", bound=Hashable)

# Node IDs kept per defect so engineers can inspect the trace
SAMPLE_LIMIT = 3


def keep_sample(ids: list[int], node_id: int) -> None:
    """Keep the first two node IDs, then the latest as the last."""
    if len(ids) < SAMPLE_LIMIT:
        ids.append(node_id)
    else:
        ids[-1] = node_id


def add_sample(samples: dict[Key, list[int]], key: Key, node_id: int) -> None:
    """Keep the first few node IDs that show a defect."""
    ids = samples.setdefault(key, [])
    keep_sample(ids, node_id)


def merge_samples(ids: list[int], other: list[int]) -> None:
    """
    Fold the samples of a later span of nodes into those of an earlier span.

    Replaying the later samples through `keep_sample` keeps the first two IDs
    and the last one of the combined span, as one pass over both would.
    """
    for node_id in other:
        keep_sample(ids, node_id)


def merge_sample_dict(samples: dict[Key, list[int]], other: dict[Key, list[int]]) -> None:
    """Fold per-key samples of a later span into those of an earlier span."""
    for key, ids in other.items():
        merge_samples(samples.setdefault(key, []), ids)


def tally(hits: Iterable[tuple[int, int]]) -> tuple[int, list[int]]:
    """Sum per-node hit counts; keep the first few node IDs with a hit."""
    total, ids = 0, []
    for node_id, count in hits:
        total += count
        if count:
            keep_sample(ids, node_id)
    return total, ids
