"""
Read one trace with several processes, each decoding a byte range of nodes.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

import mmap
import multiprocessing
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from chakra.schema.protobuf.et_def_pb2 import Node

from . import catalog  # noqa: F401  (registers the families in a fresh worker)
from .index_builder import IndexBuilder, TraceIndex
from .replay_rules import exempt_matcher
from .rule_family import RuleFamily, build_families

# Smaller traces decode faster in one process than they start workers
MIN_PARALLEL_BYTES = 32 << 20

# Workers started at most, whatever the core count
MAX_JOBS = 8

# Byte ranges cut per worker; spare ranges balance uneven nodes
RANGES_PER_JOB = 2

# A protobuf length prefix of a node never needs more bytes than this
MAX_PREFIX_BYTES = 5

GZIP_MAGIC = b"\x1f\x8b"


@dataclass(frozen=True)
class Shard:
    """Whole nodes of the trace file: the bytes [start, end) and their count."""

    start: int
    end: int
    nodes: int


@dataclass
class ShardResult:
    """What one worker found in its shard."""

    index: TraceIndex
    families: list[RuleFamily]


def default_jobs() -> int:
    """Pick the worker count from the cores that this process may use."""
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:  # not available on every platform
        cores = os.cpu_count() or 1
    return max(1, min(cores, MAX_JOBS))


def read_prefix(data: mmap.mmap, pos: int) -> tuple[int, int]:
    """Decode the varint at `pos`; return (value, position after it)."""
    value = shift = 0
    for _ in range(MAX_PREFIX_BYTES):
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7
    raise ValueError("length prefix too long")


def split_trace(path: Path, ranges: int) -> list[Shard] | None:
    """
    Cut the node stream into about `ranges` byte ranges that hold whole nodes.

    Walks the length prefixes only, decoding no node. Returns None when the
    trace needs the one-pass reader: gzip, an empty header, a cut message.
    """
    try:
        with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if data[:2] == GZIP_MAGIC:
                return None
            total = len(data)
            size, pos = read_prefix(data, 0)
            if size == 0 or pos + size > total:
                return None
            pos += size  # the header message is not a node
            targets = [pos + (total - pos) * i // ranges for i in range(1, ranges)]
            cuts, counts, count, nxt = [pos], [], 0, 0
            stop = total
            while pos < total:
                node_start = pos
                size, pos = read_prefix(data, pos)
                if size == 0:
                    stop = node_start  # the reader stops at a zero prefix
                    break
                if pos + size > total:
                    return None
                pos += size
                count += 1
                if nxt < len(targets) and pos >= targets[nxt]:
                    cuts.append(pos)
                    counts.append(count)
                    count = 0
                    while nxt < len(targets) and pos >= targets[nxt]:
                        nxt += 1
            cuts.append(stop)
            counts.append(count)
    except (OSError, ValueError, IndexError):
        return None
    return [Shard(a, b, n) for a, b, n in zip(cuts[:-1], cuts[1:], counts, strict=True) if n]


def decode_nodes(chunk: bytes) -> Iterator[Node]:
    """Yield the nodes of a byte range that holds whole length-prefixed nodes."""
    view = memoryview(chunk)
    pos, end = 0, len(chunk)
    while pos < end:
        size = shift = 0
        while True:
            byte = chunk[pos]
            pos += 1
            size |= (byte & 0x7F) << shift
            if not byte & 0x80:
                break
            shift += 7
        node = Node()
        node.ParseFromString(view[pos : pos + size])
        pos += size
        yield node


def scan_shard(
    path: Path,
    shard: Shard,
    disabled: frozenset[str],
    patterns: Sequence[str],
    attr_kinds: Mapping[str, str],
) -> ShardResult:
    """Run the single-pass builder over one shard with fresh families."""
    families = build_families(disabled, exempt_matcher(patterns))
    builder = IndexBuilder(path, None, attr_kinds, families)
    with open(path, "rb") as handle:
        handle.seek(shard.start)
        chunk = handle.read(shard.end - shard.start)
    for node in decode_nodes(chunk):
        builder.add(node)
    return ShardResult(builder.index, families)


def scan_shards(
    path: Path,
    shards: Sequence[Shard],
    jobs: int,
    disabled: frozenset[str],
    patterns: Iterable[str],
    attr_kinds: Mapping[str, str],
) -> Iterator[ShardResult]:
    """Yield the result of each shard in file order while workers read ahead."""
    methods = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
    patterns = tuple(patterns)
    with ProcessPoolExecutor(max_workers=jobs, mp_context=context) as pool:
        futures = [pool.submit(scan_shard, path, s, disabled, patterns, attr_kinds) for s in shards]
        for future in futures:
            yield future.result()
