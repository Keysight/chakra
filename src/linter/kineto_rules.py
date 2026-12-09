"""
Kineto device-link rules fed by the single pass over a trace.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections import Counter
from collections.abc import Iterable

from chakra.schema.protobuf.et_def_pb2 import METADATA_NODE, Node

from .index_builder import TraceIndex
from .origin import TraceOrigin
from .rule_config import ERROR, WARNING
from .rule_family import Hit, RuleFamily, rule
from .sampling import Samples, tally

# Stream that host (CPU) operators report; inferred from sample traces
DEFAULT_STREAM = 0


class KinetoRules(RuleFamily):
    """Device links of captured traces: streams and host parents."""

    prefix = "KIN"
    attr_kinds = {"stream": "int64_val"}
    stored_attrs = frozenset(("stream",))
    placeholders = {"stream": "Default stream ID (0) that host operators report."}

    # Rule IDs; each names the `@rule` that declares it
    KIN001 = "KIN001"  # no stream attribute on any node
    KIN002 = "KIN002"  # device node without host parent
    KIN003 = "KIN003"  # device node with several host parents

    def __init__(self, disabled: Iterable[str] = ()) -> None:
        """Start with no stream data."""
        super().__init__(disabled)
        self.streams: Counter = Counter()
        self.no_stream_ids = Samples()
        self.device_parents: dict[int, tuple[int, ...]] = {}  # off the default stream

    def facts(self, index: TraceIndex) -> dict[str, object]:
        """Supply the default stream to messages."""
        return {"stream": DEFAULT_STREAM}

    def add(self, node: Node, index: TraceIndex) -> None:
        """Record the stream and parents of one node."""
        # The metadata node describes the trace; it executes nothing
        if node.type == METADATA_NODE:
            return
        node_id = node.id
        if not index.has_attr(node_id, "stream"):
            self.no_stream_ids.keep(node_id)
            return
        # A mistyped stream reads as the default stream; ATT002 reports it
        stream = index.value("stream", node_id, DEFAULT_STREAM)
        self.streams[stream] += 1
        if stream != DEFAULT_STREAM:
            self.device_parents[node_id] = index.ctrl_deps[node_id]

    @rule(
        KIN001,
        name="kineto-no-stream",
        severity=ERROR,
        message="no node has a stream attribute (no device data); disable KIN001 for CPU-only captures",
        description=(
            "No node has a stream attribute. The trace holds no device data, so the host trace was not linked "
            "to the Kineto device trace. A genuine CPU-only capture also triggers this rule; disable it for "
            "such traces."
        ),
    )
    def no_streams(self, index: TraceIndex) -> list[Hit]:
        """Report a trace in which no node has a stream attribute."""
        if index.origin is TraceOrigin.SYNTHETIC or self.streams:
            return []
        return [Hit(self.KIN001, self.no_stream_ids, {})]

    def parent_hit(self, rule_id: str, multi: bool, index: TraceIndex) -> list[Hit]:
        """Report device nodes with no parent, or several."""
        if index.origin is TraceOrigin.SYNTHETIC or not self.streams:
            return []
        ids = index.ctrl_deps
        if multi:
            count, sample = tally((n, sum(p in ids for p in ps) > 1) for n, ps in self.device_parents.items())
        else:
            count, sample = tally((n, not any(p in ids for p in ps)) for n, ps in self.device_parents.items())
        return [Hit(rule_id, sample, {"count": count})] if count else []

    @rule(
        KIN002,
        name="kineto-orphan",
        severity=WARNING,
        message="device node has no host parent",
        description=(
            "A device node (a GPU operation on a stream other than 0) has no host parent in the trace, so it "
            "is an orphan. The link between host operator and device kernel is lost. TIM001 reports a trace "
            "without durations."
        ),
    )
    def orphan_device_nodes(self, index: TraceIndex) -> list[Hit]:
        """Report device nodes with no parent."""
        return self.parent_hit(self.KIN002, multi=False, index=index)

    @rule(
        KIN003,
        name="kineto-multi-parent",
        severity=WARNING,
        message="device node has multiple host parents",
        description=(
            "A device node has more than one host parent. The link between host operator and device kernel "
            "is ambiguous. TIM001 reports a trace without durations."
        ),
    )
    def multi_parent_device_nodes(self, index: TraceIndex) -> list[Hit]:
        """Report device nodes with several parents."""
        return self.parent_hit(self.KIN003, multi=True, index=index)
