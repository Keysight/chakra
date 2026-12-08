"""
Timing rules fed by the single pass over a trace.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections import Counter
from collections.abc import Iterable

from chakra.schema.protobuf.et_def_pb2 import (
    COMM_COLL_NODE,
    COMM_RECV_NODE,
    COMM_SEND_NODE,
    COMP_NODE,
    METADATA_NODE,
    Node,
)

from .index_builder import TraceIndex
from .rule_config import WARNING
from .rule_family import Hit, RuleFamily, register, rule
from .sampling import add_sample, keep_sample, merge_sample_dict, merge_samples

# Share of zero-duration nodes above which timing is absent for a trace
ZERO_WARN_RATIO = 0.5

# Share above which timing is partial; healthy samples stay below 5%
ZERO_PARTIAL_RATIO = 0.05

# Node types whose durations must not all be zero
CHECKED_TYPES = {
    COMP_NODE: "compute",
    COMM_COLL_NODE: "collective",
    COMM_SEND_NODE: "send",
    COMM_RECV_NODE: "receive",
}


@register
class TimingRules(RuleFamily):
    """Zero durations and missing start times of captured traces."""

    order = 85

    # Rule IDs; each names the `@rule` that declares it
    TIM001 = "TIM001"  # no node has a duration
    TIM002 = "TIM002"  # some nodes lack a duration
    TIM003 = "TIM003"  # synthetic trace without durations
    TIM004 = "TIM004"  # node without a start time

    def __init__(self, disabled: Iterable[str] = ()) -> None:
        """Start with no timing data."""
        super().__init__(disabled)
        self.counted = 0  # nodes judged here: every node but metadata
        self.zero = 0  # nodes with zero duration
        self.zero_by_type: Counter = Counter()
        self.zero_node_ids: list[int] = []
        self.zero_type_ids: dict[int, list[int]] = {}
        self.no_start = 0  # nodes whose start_time_micros is missing or 0
        self.no_start_ids: list[int] = []

    def merge(self, later: "TimingRules") -> None:  # type: ignore[override]
        """Fold in the counters of the next span of nodes."""
        self.counted += later.counted
        self.zero += later.zero
        self.zero_by_type.update(later.zero_by_type)
        merge_samples(self.zero_node_ids, later.zero_node_ids)
        merge_sample_dict(self.zero_type_ids, later.zero_type_ids)  # type: ignore[arg-type]
        self.no_start += later.no_start
        merge_samples(self.no_start_ids, later.no_start_ids)

    def add(self, node: Node) -> None:
        """Record the duration and start time of one node."""
        # The metadata node describes the trace; it executes nothing
        if node.type == METADATA_NODE:
            return
        self.counted += 1
        if node.start_time_micros == 0:
            self.no_start += 1
            keep_sample(self.no_start_ids, node.id)
        if node.duration_micros == 0:
            self.zero += 1
            self.zero_by_type[node.type] += 1
            keep_sample(self.zero_node_ids, node.id)
            add_sample(self.zero_type_ids, node.type, node.id)  # type: ignore[arg-type]

    def absent_types(self, index: TraceIndex) -> list[tuple[int, int]]:
        """List (type, count) of checked types whose nodes all lack duration."""
        # A trace with no durations at all reports once, at trace level
        if index.synthetic or self.zero == self.counted:
            return []
        return [
            (node_type, count)
            for node_type, count in index.type_counts.items()
            if node_type in CHECKED_TYPES and self.zero_by_type[node_type] == count
        ]

    @rule(
        TIM001,
        name="timing-absent",
        severity=WARNING,
        message="zero duration; timing absent",
        description=(
            "Timing is absent. More than 50% of all nodes have zero duration, or every node of one checked "
            "type does (compute, collective, send or receive). The merge of host and device data likely did "
            "not complete. Analysis cannot use the trace, so it grades this rule as an error, and the "
            "simulator needs review. OPS004 reports compute nodes that lack both I/O and duration."
        ),
    )
    def timing_absent(self, index: TraceIndex) -> list[Hit]:
        """Report types with no durations first, then trace-wide absence."""
        if not self.counted:
            return []
        absent = self.absent_types(index)
        hits = [
            Hit(self.TIM001, self.zero_type_ids.get(t, []), {"count": count, "total": count}, t) for t, count in absent
        ]
        if index.synthetic:
            return hits
        ratio = {"count": self.zero, "total": self.counted}
        # Per-type reports already cover the trace; only a full-zero trace adds one
        if self.zero == self.counted or (not absent and self.zero / self.counted > ZERO_WARN_RATIO):
            hits.append(Hit(self.TIM001, self.zero_node_ids, ratio))
        return hits

    @rule(
        TIM002,
        name="timing-partial",
        severity=WARNING,
        message="zero duration; timing partial",
        description=(
            "Timing is partial. Between 5% and 50% of all nodes have zero duration; healthy traces stay at or "
            "below 5%. Analysis fidelity drops, while replay and simulation still work."
        ),
    )
    def timing_partial(self, index: TraceIndex) -> list[Hit]:
        """Report a share of zero durations between the partial and absent bars."""
        if index.synthetic or not self.counted or self.absent_types(index):
            return []
        if self.zero / self.counted > ZERO_WARN_RATIO or self.zero / self.counted <= ZERO_PARTIAL_RATIO:
            return []
        return [Hit(self.TIM002, self.zero_node_ids, {"count": self.zero, "total": self.counted})]

    @rule(
        TIM003,
        name="synthetic-timing-unknown",
        severity=WARNING,
        message="zero duration on all nodes; modeled values unknown",
        description=(
            "A synthetic (generated) trace has zero duration on every node. The linter cannot tell whether "
            "the generator models durations, so a reviewer decides whether analysis applies."
        ),
    )
    def synthetic_timing(self, index: TraceIndex) -> list[Hit]:
        """Report a generated trace whose every duration is zero."""
        if index.synthetic and self.counted and self.zero == self.counted:
            return [Hit(self.TIM003, self.zero_node_ids, {"count": self.zero, "total": self.counted})]
        return []

    @rule(
        TIM004,
        name="start-time-missing",
        severity=WARNING,
        message="start_time_micros missing or 0",
        description=(
            "A node of a captured trace has a start_time_micros that is missing or 0. The protobuf schema "
            "stores both cases as 0, so the linter cannot tell them apart. Analysis cannot place the node on "
            "the timeline or order it against other nodes. Replay and simulation do not use it. Synthetic "
            "traces are exempt, because generators often omit timestamps."
        ),
    )
    def start_time_missing(self, index: TraceIndex) -> list[Hit]:
        """Report nodes of a captured trace with no start time."""
        if index.synthetic or not self.no_start:
            return []
        return [Hit(self.TIM004, self.no_start_ids, {"count": self.no_start, "total": self.counted})]
