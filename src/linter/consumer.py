"""
Grading of a trace per consumer; policy comes from the consumer file.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections import Counter
from dataclasses import dataclass, field

from chakra.schema.protobuf.et_def_pb2 import NodeType

from .consumer_config import Consumer, shipped_consumers
from .rule_config import (  # noqa: F401  (names are re-exported)
    NOT_SUITABLE,
    READY,
    REVIEW,
)
from .rule_family import Hit
from .sampling import SAMPLE_LIMIT

# Impact value to rank; the worst impact across findings wins
SEVERITY = {READY: 0, REVIEW: 1, NOT_SUITABLE: 2}

# --- Findings and issues -------------------------------------------------


class Sampled:
    """Mixin for records that render a message with sample node IDs."""

    @staticmethod
    def sample_text(message: str, ids: list[int] | None) -> str:
        """Append the count and sample node IDs, as (17 nodes, 9, 41...65)."""
        count = getattr(message, "total", None)
        ids = ids or []
        parts = []
        if count:
            noun = getattr(message, "noun", ("node", "nodes"))[count != 1]
            parts.append(f"{count:,} {noun}")
        if count and count > len(ids) and len(ids) == SAMPLE_LIMIT:
            parts.append(f"{ids[0]}, {ids[1]}...{ids[2]}")  # head, second, last
        elif ids:
            parts.append(", ".join(map(str, ids)))
        return f"{message} ({', '.join(parts)})" if parts else str(message)


@dataclass
class Finding(Sampled):
    """One CLI finding; node_ids is empty for a trace-level finding."""

    severity: str
    message: str
    rule: str
    node_ids: list[int] = field(default_factory=list)

    def text(self) -> str:
        """Return the message with its node count and sample node IDs."""
        return self.sample_text(self.message, self.node_ids)


@dataclass
class Issue(Sampled):
    """An integrity defect or warning with a rule ID and sample node IDs."""

    rule: str
    message: str
    ids: list[int] = field(default_factory=list)

    def text(self) -> str:
        """Return the message with its sample node IDs."""
        return self.sample_text(self.message, self.ids)


# --- Gaps ----------------------------------------------------------------


@dataclass
class Gap(Sampled):
    """A capability gap: a finding of a rule at its effective severity."""

    message: str
    severity: str
    node_type: int | None = None
    ids: list[int] = field(default_factory=list)  # sample affected node IDs
    rule: str = ""  # stable rule ID for CLI output

    def text(self) -> str:
        """Return the message, led by the node type the gap concerns."""
        text = self.sample_text(self.message, self.ids)
        if self.node_type is None:
            return text
        return f"{self.type_name(self.node_type)}: {text}"

    @staticmethod
    def type_name(node_type: int) -> str:
        """Name a node type, tolerating values missing from the schema."""
        try:
            return NodeType.Name(node_type)
        except ValueError:
            return f"UNKNOWN({node_type})"

    @classmethod
    def from_hit(cls, hit: Hit, message: str) -> "Gap":
        """Turn a family hit and its rendered message into a gap."""
        return cls(message, hit.severity, hit.node_type, ids=hit.ids, rule=hit.rule)


# --- Trace result --------------------------------------------------------


@dataclass
class TraceResult:
    """Outcome of linting one trace."""

    problems: list[str] = field(default_factory=list)
    values: dict[str, object] = field(default_factory=dict)  # trace-wide placeholders
    total: int = 0
    elapsed: float = 0.0
    type_counts: Counter = field(default_factory=Counter)
    gaps: list[Gap] = field(default_factory=list)
    notes: list[Issue] = field(default_factory=list)  # informational only
    synthetic: bool = False  # generated, not captured; no device merge
    pytorch_nodes: int = 0  # nodes carrying PyTorch-only attributes
    fatal_rule: str = ""  # rule that stopped the scan, if any
    findings: list[Finding] = field(default_factory=list)  # shown hits
    consumers: dict[str, Consumer] = field(default_factory=shipped_consumers)

    def impact_of(self, consumer: str, gap: Gap) -> str:
        """Return the impact a gap sets for a consumer, per the consumer file."""
        return self.consumers[consumer].impact(gap.rule, gap.severity)

    def status(self, consumer: str) -> tuple[str, list[str]]:
        """Return a consumer's impact and the reasons for it."""
        hits = []
        # A fatal finding stops the scan and rules out every consumer
        if self.problems:
            hits.append((NOT_SUITABLE, self.problems[0]))
        hits += [(i, g.text()) for g in self.gaps if (i := self.impact_of(consumer, g)) != READY]
        if not hits:
            return READY, []
        worst = max((impact for impact, _ in hits), key=SEVERITY.__getitem__)
        return worst, [reason for impact, reason in hits if impact == worst]

    def causes(self, consumer: str) -> list[str]:
        """Return the distinct rule IDs that set a consumer's impact."""
        impact = self.status(consumer)[0]
        if impact == READY:
            return []
        rules = []
        # A fatal finding sets NOT SUITABLE, so it causes only that impact
        if impact == NOT_SUITABLE and self.problems:
            rules.append(self.fatal_rule)
        rules += [g.rule for g in self.gaps if self.impact_of(consumer, g) == impact]
        return list(dict.fromkeys(rules))
