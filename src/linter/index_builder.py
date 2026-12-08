"""
Single-pass trace ingestion that builds the dictionaries rules read.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

import logging
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast

from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata, Node
from chakra.src.third_party.utils.protolib import decodeMessage, openFileRd

from .rule_config import Rule
from .rule_family import RuleFamily

if TYPE_CHECKING:
    from .parallel import ShardResult

LOG = logging.getLogger(__name__)

# Node count between progress callbacks
PROGRESS_STEP = 50_000

# Bytes read per block while counting nodes
SCAN_BLOCK = 1 << 22

# Stream that host (CPU) operators report; inferred from sample traces
DEFAULT_STREAM = 0

# Integer attributes whose values rules read
INT_ATTRS = ("rf_id", "scope", "fw_tid", "fw_parent", "comm_size", "comm_type")

# Attributes only PyTorch-derived traces carry; synthetic traces lack them
PYTORCH_ATTRS = ("rf_id", "tid")

# Attributes whose values the index stores
TRACKED_ATTRS = frozenset(("stream", "is_cpu_op", "op_schema", *INT_ATTRS))

# How the node loop treats an attribute: nothing, or store its value
ROLE_NONE, ROLE_INT, ROLE_STREAM, ROLE_CPU_OP, ROLE_SCHEMA = range(5)
ROLES = {"stream": ROLE_STREAM, "is_cpu_op": ROLE_CPU_OP, "op_schema": ROLE_SCHEMA}


# Fields that merge does not fold by type: the shard that opens the file owns
# them, or merge handles them by hand (masks follow `attr_bits`)
MERGE_SKIP = frozenset(
    (
        "path",
        "file_name",
        "file_size",
        "expected_nodes",
        "header",
        "error",
        "attr_bits",
        "attr_mask",
        "total",
        "elapsed",
    )
)


# Fields that map a key to a dictionary; merge folds the inner dictionaries
NESTED = frozenset(("int_attrs",))


def fold(mine: Any, theirs: Any, nested: bool) -> Any:
    """Fold the later span's value of one index field into the earlier span's."""
    if isinstance(mine, Counter):
        mine.update(theirs)
    elif isinstance(mine, dict) and nested:
        for key, values in theirs.items():
            mine.setdefault(key, {}).update(values)
    elif isinstance(mine, dict):
        mine.update(theirs)
    elif isinstance(mine, set):
        mine |= theirs
    elif isinstance(mine, list):
        mine += theirs
    elif isinstance(mine, bool):  # before int: a bool is an int
        return mine or theirs
    elif isinstance(mine, int):
        return mine + theirs
    else:
        raise TypeError(f"cannot fold index field of type {type(mine).__name__}; add it to MERGE_SKIP")
    return mine


class ShardConflict(Exception):
    """Shards of one trace cannot merge into the index of a single pass."""


@dataclass
class TraceIndex:
    """Compact per-node facts, one dictionary per fact, keyed by node ID."""

    path: Path = field(default_factory=Path)
    file_name: str = ""
    file_size: int = 0  # bytes
    expected_nodes: int | None = None  # prescan count; None if unscannable
    header: dict[str, object] = field(default_factory=dict)
    node_type: dict[int, int] = field(default_factory=dict)
    duration: dict[int, int] = field(default_factory=dict)
    name: dict[int, str] = field(default_factory=dict)
    ctrl_deps: dict[int, tuple[int, ...]] = field(default_factory=dict)
    data_deps: dict[int, tuple[int, ...]] = field(default_factory=dict)
    # Bit i is set when attribute attr_bits[i] is present on the node
    attr_mask: dict[int, int] = field(default_factory=dict)
    attr_bits: dict[str, int] = field(default_factory=dict)
    stream: dict[int, int] = field(default_factory=dict)
    cpu_op: dict[int, bool] = field(default_factory=dict)
    op_schema: dict[int, str] = field(default_factory=dict)  # non-empty only
    # Integer attribute values, by attribute name then node ID
    int_attrs: dict[str, dict[int, int]] = field(default_factory=dict)
    # Nodes with a wrongly typed or repeated attribute
    bad_attr: set[int] = field(default_factory=set)
    # Nodes recording neither input nor output values
    no_tensor_io: set[int] = field(default_factory=set)
    type_counts: Counter = field(default_factory=Counter)
    duplicate_ids: list[int] = field(default_factory=list)
    # A dependency on a higher ID; without one a graph cannot hold a cycle
    forward_ctrl: bool = False
    forward_data: bool = False
    pytorch_nodes: int = 0  # nodes carrying PyTorch-only attributes
    total: int = 0
    elapsed: float = 0.0
    error: Exception | None = None  # why the file could not be read

    @property
    def synthetic(self) -> bool:
        """Tell whether the trace was generated: no capture markers, no streams."""
        return not (self.header or self.pytorch_nodes or self.stream)

    def merge(self, later: "TraceIndex") -> None:
        """
        Fold in the index of the next span of nodes, in file order.

        Raises `ShardConflict` when a node ID repeats across the spans; the
        caller then reads the file in one pass, which orders such repeats.
        """
        if not self.node_type.keys().isdisjoint(later.node_type):
            raise ShardConflict("node ID repeats across shards")
        # Bit numbers follow first sight of a name, so renumber the later masks
        bits = self.attr_bits
        for name in later.attr_bits:
            if name not in bits:
                bits[name] = len(bits)
        if any(bits[name] != bit for name, bit in later.attr_bits.items()):
            renumbered = {}
            for old in set(later.attr_mask.values()):
                new = 0
                for name, bit in later.attr_bits.items():
                    if old >> bit & 1:
                        new |= 1 << bits[name]
                renumbered[old] = new
            later.attr_mask = {n: renumbered[m] for n, m in later.attr_mask.items()}
        self.attr_mask.update(later.attr_mask)
        for item in fields(self):
            if item.name not in MERGE_SKIP:
                mine, theirs = getattr(self, item.name), getattr(later, item.name)
                setattr(self, item.name, fold(mine, theirs, item.name in NESTED))

    def has_attr(self, node_id: int, name: str) -> bool:
        """Tell whether the node carries the named attribute."""
        bit = self.attr_bits.get(name)
        return bit is not None and bool(self.attr_mask[node_id] >> bit & 1)


class IndexBuilder:
    """Prescan a trace for its node count, then read it once into an index."""

    def __init__(
        self,
        path: Path,
        on_progress: Callable[[int, int], None] | None = None,
        attr_kinds: Mapping[str, str] | None = None,
        families: Sequence[RuleFamily] = (),
    ) -> None:
        """
        Bind the trace path and optional collaborators.

        `on_progress` receives (nodes read, total) and needs the prescan.
        `attr_kinds` maps attribute names to their required value field.
        `families` receive every node through `add` during the single pass.
        """
        self.on_progress = on_progress
        self.attr_kinds = attr_kinds or {}
        self.families = tuple(f for f in families if f.reads_nodes())
        # Families to call per node type; filled on first sight of a type
        self.dispatch: dict[int, tuple[RuleFamily, ...]] = {}
        self.index = TraceIndex(path=path, file_name=path.name)
        # Attribute name to (bit, PyTorch-only, value kind, role); see `plan_for`
        self.plan: dict[str, tuple[int, bool, str | None, int]] = {}
        for family in families:
            family.index = self.index

    @property
    def path(self) -> Path:
        """Trace file being processed."""
        return self.index.path

    @property
    def file_name(self) -> str:
        """Base name of the trace file."""
        return self.index.file_name

    @property
    def file_size(self) -> int:
        """Trace size in bytes."""
        return self.index.file_size

    @staticmethod
    def count_nodes(path: Path) -> int | None:
        """
        Count the nodes of a trace from its length prefixes, decoding none.

        The first message is the metadata header, so it does not count.
        Returns None when the file cannot be scanned; lint_trace reports why.
        """
        count = skip = 0
        try:
            with openFileRd(str(path)) as raw:
                handle = cast(BinaryIO, raw)  # opened "rb", so reads give bytes
                data, i = handle.read(SCAN_BLOCK), 0
                while True:
                    if skip:
                        step = min(skip, len(data) - i)
                        i, skip = i + step, skip - step
                    if i >= len(data):
                        data, i = handle.read(SCAN_BLOCK), 0
                        if not data:
                            # A cut final message is not a whole node
                            return max(count - 1 - bool(skip), 0)
                        continue
                    if len(data) - i < 10:
                        # A varint may span two blocks; join them
                        data, i = data[i:] + handle.read(SCAN_BLOCK), 0
                    size = shift = 0
                    while True:
                        byte = data[i]
                        i += 1
                        size |= (byte & 0x7F) << shift
                        shift += 7
                        if not byte & 0x80 or i >= len(data):
                            break
                    if size == 0:
                        return max(count - 1, 0)  # the decoder stops on size 0
                    count += 1
                    skip = size
        except (OSError, EOFError, IndexError, SystemExit):
            return None

    def prescan(self) -> None:
        """Record file size and count nodes from length prefixes, no decode."""
        index = self.index
        index.file_size = index.path.stat().st_size
        index.expected_nodes = self.count_nodes(index.path)

    def build(
        self,
        jobs: int = 1,
        rules: Mapping[str, Rule] | None = None,
    ) -> TraceIndex:
        """
        Decode every node once; a read failure leaves `error` on the index.

        `jobs` above 1 reads large traces with that many processes; each one
        builds fresh families from the `rules` settings.
        Any trouble in the parallel read falls back to one process.
        """
        try:
            if not (jobs > 1 and self.decode_parallel(jobs, rules or {})):
                self.decode()
        except SystemExit:  # the protobuf helper exits when a file will not open
            self.index.error = OSError(f"cannot open {self.index.path}")
        except Exception as exc:  # noqa: BLE001 - any decode error is a defect
            self.index.error = exc
        return self.index

    def read_header(self, handle: BinaryIO) -> None:
        """Decode the first message, the metadata header, into the index."""
        index = self.index
        metadata = GlobalMetadata()
        decodeMessage(handle, metadata)
        index.header = {a.name: _value(a) for a in metadata.attr}
        # The version is a field of the message, not an attribute
        if metadata.version:
            index.header["version"] = metadata.version

    def decode_parallel(self, jobs: int, rules: Mapping[str, Rule]) -> bool:
        """
        Read the nodes with worker processes; return False to read in one.

        The builder and its families change only after every shard merged, so
        a failed attempt leaves them clean for the one-pass reader.
        """
        from .parallel import MIN_PARALLEL_BYTES, RANGES_PER_JOB, scan_shards, split_trace

        index = self.index
        if index.path.stat().st_size < MIN_PARALLEL_BYTES:
            return False
        shards = split_trace(index.path, jobs * RANGES_PER_JOB)
        if not shards or len(shards) < 2:
            return False
        expected = sum(shard.nodes for shard in shards)
        if self.on_progress:
            index.file_size = index.path.stat().st_size
            index.expected_nodes = expected
        start = time.perf_counter()
        try:
            results = scan_shards(index.path, shards, jobs, rules, self.attr_kinds)
            merged = self.merge_shards(results, expected)
        except Exception as exc:  # noqa: BLE001 - the one-pass reader reports real defects
            LOG.debug("parallel read of %s failed (%s); reading in one process", index.path, exc)
            return False
        with openFileRd(str(index.path)) as raw:
            self.read_header(cast(BinaryIO, raw))
        self.adopt(merged)
        index.elapsed = time.perf_counter() - start
        index.total = index.type_counts.total()
        return True

    def merge_shards(self, results: Iterable["ShardResult"], expected: int) -> "ShardResult":
        """Fold the shard results, given in file order, into the first one."""
        merged = None
        for result in results:
            if merged is None:
                merged = result
            else:
                merged.index.merge(result.index)
                for mine, theirs in zip(merged.families, result.families, strict=True):
                    if mine.reads_nodes():
                        mine.merge(theirs)
            if self.on_progress:
                self.on_progress(merged.index.type_counts.total(), expected)
        if merged is None:
            raise ShardConflict("no shards")
        return merged

    def adopt(self, merged: "ShardResult") -> None:
        """Take the merged facts; the path, header and size stay as they are."""
        keep = {"path", "file_name", "file_size", "expected_nodes", "header", "error"}
        for item in fields(TraceIndex):
            if item.name not in keep:
                setattr(self.index, item.name, getattr(merged.index, item.name))
        built = {type(f): f for f in merged.families}
        for family in self.families:
            vars(family).update(vars(built[type(family)]))

    def decode(self) -> None:
        """Decode every node exactly once; prescan only for progress."""
        index = self.index
        if self.on_progress:
            self.prescan()
        handle = openFileRd(str(index.path))
        # The first message is the metadata header, not a node
        self.read_header(cast(BinaryIO, handle))
        expected = index.expected_nodes
        start = time.perf_counter()
        seen = 0
        # A fresh Node per read; a reused upb Node grows its arena unbounded
        while True:
            node = Node()
            if not decodeMessage(handle, node):
                break
            self.add(node)
            seen += 1
            # Progress needs the prescan total; skip it when unscannable
            if self.on_progress and expected and seen % PROGRESS_STEP == 0:
                self.on_progress(seen, expected)
        # Decode time only; the prescan runs before the timer starts
        index.elapsed = time.perf_counter() - start
        index.total = index.type_counts.total()

    def add(self, node: Node) -> None:
        """Copy the compact facts of one node into the index dictionaries."""
        index = self.index
        node_id = node.id
        index.type_counts[node.type] += 1
        if not (node.inputs.values or node.outputs.values):
            index.no_tensor_io.add(node_id)
        # A repeated ID overwrites the earlier node; record it for DAG rules
        if node_id in index.node_type:
            index.duplicate_ids.append(node_id)
        index.node_type[node_id] = node.type
        index.duration[node_id] = node.duration_micros
        # Intern names so repeated operators share one string object
        index.name[node_id] = sys.intern(node.name)
        # Most nodes have no dependencies; skip building a tuple for them
        ctrl, data = node.ctrl_deps, node.data_deps
        if ctrl:
            index.ctrl_deps[node_id] = tuple(ctrl)
            index.forward_ctrl |= max(ctrl) > node_id
        else:
            index.ctrl_deps[node_id] = ()
        if data:
            index.data_deps[node_id] = tuple(data)
            index.forward_data |= max(data) > node_id
        else:
            index.data_deps[node_id] = ()
        # One pass over attributes: presence bits plus the few values rules read
        index.attr_mask[node_id] = self._add_attrs(node)
        families = self.dispatch.get(node.type)
        if families is None:
            families = self.dispatch[node.type] = tuple(
                f for f in self.families if f.node_types is None or node.type in f.node_types
            )
        for family in families:
            family.add(node)

    def plan_for(self, name: str) -> tuple[int, bool, str | None, int]:
        """Build, once per attribute name, everything the node loop needs."""
        bits = self.index.attr_bits
        if name not in bits:
            bits[name] = len(bits)
        role = ROLES.get(name, ROLE_INT if name in TRACKED_ATTRS else ROLE_NONE)
        entry = (1 << bits[name], name in PYTORCH_ATTRS, self.attr_kinds.get(name), role)
        self.plan[name] = entry
        return entry

    def _add_attrs(self, node: Node) -> int:  # noqa: C901 - the hot loop stays inline
        """Record attribute facts of one node; return its presence mask."""
        index = self.index
        node_id = node.id
        mask = 0
        bad = pytorch = False
        plan = self.plan
        attrs = node.attr
        for attr in attrs:
            name = attr.name
            entry = plan.get(name) or self.plan_for(name)
            bit, is_pytorch, kind, role = entry
            mask |= bit
            pytorch |= is_pytorch
            # Untracked attributes without a declared kind need no value read
            if not (kind or role):
                continue
            which = attr.WhichOneof("value")
            if kind:
                bad |= which != kind
            if role == ROLE_INT:
                if which == "int64_val":
                    values = index.int_attrs.get(name)
                    if values is None:
                        values = index.int_attrs[name] = {}
                    values[node_id] = attr.int64_val
            elif role == ROLE_STREAM:
                index.stream[node_id] = attr.int64_val
            elif role == ROLE_CPU_OP:
                index.cpu_op[node_id] = bool(getattr(attr, which)) if which else False
            elif role == ROLE_SCHEMA:
                schema = getattr(attr, which) if which else None
                if schema:  # empty schema is absent
                    index.op_schema[node_id] = sys.intern(str(schema))
        # A repeated name sets its bit twice, so the set bits fall short
        bad |= mask.bit_count() != len(attrs)
        if bad:
            index.bad_attr.add(node_id)
        index.pytorch_nodes += pytorch
        return mask


def _value(attr: object) -> object:
    """Return the populated value of a Chakra attribute."""
    kind = attr.WhichOneof("value")  # type: ignore[attr-defined]
    return getattr(attr, kind) if kind else None
