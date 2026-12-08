"""
Grading of a trace per use case; policy comes from the config file.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from chakra.schema.protobuf.et_def_pb2 import NodeType

from .linter_config import UseCase, shipped_use_cases
from .messages import Message
from .rule_config import (  # noqa: F401  (names are re-exported)
    INFO,
    NOT_SUITABLE,
    PASSED,
    READY,
    REVIEW,
    Rule,
)
from .rule_family import GradedHit, Hit

# Impact value to rank; the worst impact across findings wins
SEVERITY = {READY: 0, REVIEW: 1, NOT_SUITABLE: 2}

# --- Findings and issues -------------------------------------------------


class Sampled:
    """Mixin for records that render a message with sample node IDs."""

    @staticmethod
    def sample_text(message: str, ids: list[int] | None) -> str:
        """Append the count and sample node IDs, as (17 nodes; samples 9, 41, 65)."""
        count = getattr(message, "total", None)
        ids = ids or []
        parts = []
        # Skip a count that the message already states
        if count and not re.search(rf"(?<![\d,])(?<!\d\.){count:,}(?![\d,]|\.\d)", message):
            noun = getattr(message, "noun", ("node", "nodes"))[count != 1]
            parts.append(f"{count:,} {noun}")
        if ids:
            parts.append(f"sample{'s' if len(ids) > 1 else ''} {', '.join(map(str, ids))}")
        return f"{message} ({'; '.join(parts)})" if parts else str(message)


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
    def from_hit(cls, hit: GradedHit, message: str) -> "Gap":
        """Turn a family hit and its rendered message into a gap."""
        return cls(message, hit.severity, hit.node_type, ids=hit.ids, rule=hit.rule)


# --- Trace result --------------------------------------------------------


@dataclass
class TraceResult:
    """Outcome of linting one trace."""

    problems: list[Message] = field(default_factory=list)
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
    use_cases: dict[str, UseCase] = field(default_factory=shipped_use_cases)

    def impact_of(self, use_case: str, gap: Gap) -> str:
        """Return the impact a gap sets for a use case, per the config file."""
        return self.use_cases[use_case].impact(gap.rule, gap.severity)

    def status(self, use_case: str) -> tuple[str, list[str]]:
        """Return a use case's impact and the reasons for it."""
        hits = []
        # A fatal finding stops the scan and rules out every use case
        if self.problems:
            hits.append((NOT_SUITABLE, self.problems[0]))
        hits += [(i, g.text()) for g in self.gaps if (i := self.impact_of(use_case, g)) != READY]
        if not hits:
            return READY, []
        worst = max((impact for impact, _ in hits), key=SEVERITY.__getitem__)
        return worst, [reason for impact, reason in hits if impact == worst]

    def causes(self, use_case: str) -> list[str]:
        """Return the distinct rule IDs that set a use case's impact."""
        impact = self.status(use_case)[0]
        if impact == READY:
            return []
        rules = []
        # A fatal finding sets NOT SUITABLE, so it causes only that impact
        if impact == NOT_SUITABLE and self.problems:
            rules.append(self.fatal_rule)
        rules += [g.rule for g in self.gaps if self.impact_of(use_case, g) == impact]
        return list(dict.fromkeys(rules))


# --- Grading -------------------------------------------------------------


@dataclass
class Graded:
    """What the hits of one trace become: shown findings, notes and gaps."""

    findings: list[Finding] = field(default_factory=list)
    notes: list[Issue] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)


def assign_severity(hits: Sequence[Hit], rules: Mapping[str, Rule]) -> list[GradedHit]:
    """Give each hit the severity of its rule in the effective settings."""
    return [GradedHit.of(hit, rules[hit.rule].severity) for hit in hits]


def finding_for(hit: GradedHit, message: Message) -> Finding:
    """Turn a hit into a CLI finding; a node type prefixes the message."""
    if hit.node_type is not None:
        message = Message(f"{Gap.type_name(hit.node_type)}: {message}", message.total, message.noun)
    return Finding(hit.severity, message, hit.rule, hit.ids)


def grade(
    hits: Sequence[GradedHit],
    rules: Mapping[str, Rule],
    use_cases: Mapping[str, UseCase],
    say: Callable[[GradedHit], Message],
) -> Graded:
    """
    Sort graded hits into findings, notes and gaps; `say` words each hit.

    A use case may grade a rule above its global severity, so its hits
    stay gaps even when the global severity is not one.
    """
    regraded = {rule_id for use_case in use_cases.values() for rule_id in use_case.severity}
    graded = Graded()
    for hit in hits:
        message = say(hit)
        if hit.severity != PASSED:
            graded.findings.append(finding_for(hit, message))
        if hit.severity in (INFO, PASSED):
            # Info and pass lower no use case impact; they only inform
            graded.notes.append(Issue(hit.rule, message, hit.ids))
        if rules[hit.rule].is_gap() or (hit.severity != PASSED and hit.rule in regraded):
            graded.gaps.append(Gap.from_hit(hit, message))
    return graded
