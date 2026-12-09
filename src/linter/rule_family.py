"""
Base class and registry for rule families fed by one pass over a trace.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self, TypeVar

from chakra.schema.protobuf.et_def_pb2 import Node

from .rule_config import Rule, RuleConfigError, check_rule, disabled_rules

if TYPE_CHECKING:
    from .index_builder import TraceIndex

# Check method: reads the shared index, returns the defects it found
Check = Callable[..., "list[Hit]"]


@dataclass(frozen=True)
class Hit:
    """One defect found by a check; grading gives it a severity."""

    rule: str
    ids: list[int] = field(default_factory=list)  # sample node IDs
    values: Mapping[str, object] = field(default_factory=dict)  # placeholders
    node_type: int | None = None  # node type the finding concerns, if any


@dataclass(frozen=True)
class GradedHit:
    """A hit with the severity its rule has in this run."""

    rule: str
    severity: str
    ids: list[int]
    values: Mapping[str, object]
    node_type: int | None

    @classmethod
    def of(cls, hit: Hit, severity: str) -> "GradedHit":
        """Grade a hit at `severity`."""
        return cls(hit.rule, severity, hit.ids, hit.values, hit.node_type)


def rule(
    rule_id: str,
    *,
    name: str,
    severity: str,
    message: str,
    description: str,
    enabled: bool = True,
    required: bool = False,
    exempt: Iterable[str] = (),
    noun: tuple[str, str] = ("node", "nodes"),
) -> Callable[[Check], Check]:
    """
    Mark a family method as the check of one rule and declare the rule.

    The arguments are the rule's shipped defaults; a user overrides them with
    `--set` or the config file. Which use cases read the rule is set in the config file.
    """
    spec = Rule(
        id=rule_id,
        name=name,
        description=description,
        enabled=enabled,
        severity=severity,
        message=message,
        exempt=list(exempt),
        required=required,
        noun=noun,
    )

    def mark(method: Check) -> Check:
        method.rule_id = rule_id  # type: ignore[attr-defined]
        method.rule_spec = spec  # type: ignore[attr-defined]
        return method

    return mark


class RuleFamily:
    """
    Rules that share accumulators during the single pass over a trace.

    Methods marked with `@rule` are the checks, and the decorator carries the
    rule's name, text and severity; `finish` dispatches enabled rules by ID. The
    builder calls `add` once per node, then `finish` once. A family keeps its
    own counters and never retains `node`.
    """

    # Rule ID letters of the family, such as TIM; every rule ID starts with it
    prefix: str = ""

    # Rule ID to check method name, in report order; built per subclass
    checks: dict[str, str] = {}

    # Rule ID to the rule declared by its `@rule`; built per subclass
    rules: dict[str, Rule] = {}

    # Report position among families; lower runs first, integrity first
    order: int = 100

    # A gate family grades first; its fatal findings stop the scan
    gate: bool = False

    # Value field each attribute must use, by name; the builder flags others
    attr_kinds: Mapping[str, str] = {}

    # Integer attributes whose values the index stores for this family
    int_attrs: frozenset[str] = frozenset()

    # Node types `add` needs; None means every node. Others skip the call.
    node_types: frozenset[int] | None = None

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Collect `@rule` methods and validate their IDs."""
        super().__init_subclass__(**kwargs)
        cls.checks, cls.rules = {}, {}
        if not re.fullmatch(r"[A-Z]{2,3}", cls.prefix):
            raise TypeError(f"{cls.__name__} needs a prefix of two or three capital letters")
        for name, method in vars(cls).items():
            spec = getattr(method, "rule_spec", None)
            if spec is None:
                continue
            if spec.id in cls.checks:
                raise TypeError(f"{cls.__name__} repeats rule ID {spec.id}")
            try:
                check_rule(spec)
            except RuleConfigError as exc:
                raise TypeError(f"{cls.__name__}: {exc}") from exc
            if spec.id[:-3] != cls.prefix:
                raise TypeError(f"{cls.__name__}: rule {spec.id} lacks prefix {cls.prefix}")
            cls.checks[spec.id] = name
            cls.rules[spec.id] = spec
        if not cls.checks:
            raise TypeError(f"{cls.__name__} declares no rules")

    def __init__(self, disabled: Iterable[str] = ()) -> None:
        """Bind the family's rules; `disabled` IDs are skipped."""
        self.enabled = frozenset(self.checks) - frozenset(disabled)

    def __getstate__(self) -> dict[str, object]:
        """Drop the name matcher; it does not cross processes."""
        return {k: v for k, v in vars(self).items() if k != "skip"}

    def merge(self, later: Self) -> None:
        """
        Fold in the counters of a family that scanned the next span of nodes.

        Families that read nodes must override this; spans merge in file order.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot merge scans")

    @classmethod
    def reads_nodes(cls) -> bool:
        """Tell whether the family overrides `add`; no-op families skip it."""
        return cls.add is not RuleFamily.add

    @classmethod
    def create(cls, disabled: Iterable[str], rules: Mapping[str, Rule]) -> Self:
        """Build the family for a scan; override to read its rule settings."""
        return cls(disabled)

    def add(self, node: Node, index: "TraceIndex") -> None:
        """Update accumulators from one node; `index` holds its facts."""

    def resolve(self, index: "TraceIndex") -> None:
        """Derive facts that need the whole index; runs once, before `finish`."""

    def facts(self) -> Mapping[str, object]:
        """Return trace-wide message placeholders this family counted."""
        return {}

    def finish(self, index: "TraceIndex") -> list[Hit]:
        """Run each enabled rule's check over the shared index."""
        hits: list[Hit] = []
        for rule_id, name in self.checks.items():
            if rule_id in self.enabled:
                hits += getattr(self, name)(index)
        return hits


# Registered family classes, in registration order
FAMILIES: list[type[RuleFamily]] = []
FamilyT = TypeVar("FamilyT", bound=RuleFamily)


def register(cls: type[FamilyT]) -> type[FamilyT]:
    """Class decorator that records a family; rule IDs must stay unique."""
    taken = {rule_id for family in FAMILIES for rule_id in family.checks}
    if any(family.prefix == cls.prefix for family in FAMILIES):
        raise TypeError(f"{cls.__name__} reuses rule prefix {cls.prefix}")
    clash = sorted(taken & set(cls.checks))
    if clash:
        raise TypeError(f"{cls.__name__} reuses rule IDs {', '.join(clash)}")
    names = {r.name for family in FAMILIES for r in family.rules.values()}
    reused = sorted(names & {r.name for r in cls.rules.values()})
    if reused:
        raise TypeError(f"{cls.__name__} reuses rule names {', '.join(reused)}")
    FAMILIES.append(cls)
    return cls


def build_families(rules: Mapping[str, Rule]) -> list[RuleFamily]:
    """Instantiate every registered family in report order, with its rule settings."""
    disabled = disabled_rules(rules)
    return [family.create(disabled, rules) for family in sorted(FAMILIES, key=lambda f: f.order)]
