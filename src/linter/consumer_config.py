"""
Consumer definitions: loaded from a file, applied to rule findings.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from .rule_config import ERROR, FATAL, NOT_SUITABLE, READY, REVIEW, Rule, RuleConfigError

# Consumer file shipped with the linter; --consumers names another
CONSUMERS_FILE = Path(__file__).with_name("consumers.toml")

# Consumer ID: SUI and three digits, such as SUI001
CONSUMER_ID = re.compile(r"SUI[0-9]{3}")

# Keys a consumer table may hold
CONSUMER_KEYS = frozenset({"id", "name", "description", "suitable", "review"})


@dataclass(frozen=True)
class Consumer:
    """One consumer of a trace: its text and the rules it reads."""

    key: str  # table name in the file, such as replay
    id: str
    name: str
    description: str
    suitable: frozenset[str] = frozenset()  # error: NOT SUITABLE; warning: REVIEW
    review: frozenset[str] = frozenset()  # error or warning: REVIEW

    def impact(self, rule_id: str, severity: str) -> str:
        """Return the impact a finding of `rule_id` at `severity` sets."""
        if rule_id in self.suitable:
            return NOT_SUITABLE if severity in (ERROR, FATAL) else REVIEW
        if rule_id in self.review:
            return REVIEW
        return READY


def read_rule_list(where: str, table: object, rules: Mapping[str, Rule]) -> list[str]:
    """Return the rule IDs of one section; reject a bad shape, ID or repeat."""
    if not isinstance(table, dict) or set(table) - {"rules"}:
        raise RuleConfigError(f"{where}: expected a table with one key, rules")
    listed = table.get("rules", [])
    if not isinstance(listed, list) or not all(isinstance(r, str) for r in listed):
        raise RuleConfigError(f"{where}.rules: expected a list of rule IDs")
    unknown = [r for r in listed if r not in rules]
    if unknown:
        raise RuleConfigError(f"{where}.rules: unknown rule ID {unknown[0]}")
    repeated = [r for r in dict.fromkeys(listed) if listed.count(r) > 1]
    if repeated:
        raise RuleConfigError(f"{where}.rules: rule {repeated[0]} is listed twice")
    return listed


def read_consumer(key: str, table: object, rules: Mapping[str, Rule]) -> Consumer:
    """Build one consumer from its table; reject a malformed entry."""
    if not isinstance(table, dict):
        raise RuleConfigError(f"consumer {key}: expected a table")
    extra = sorted(set(table) - CONSUMER_KEYS)
    if extra:
        raise RuleConfigError(f"consumer {key}: unknown key {extra[0]}")
    for text in ("id", "name", "description"):
        if not isinstance(table.get(text), str) or not table[text].strip():
            raise RuleConfigError(f"consumer {key}: {text} must be a non-empty string")
    if not CONSUMER_ID.fullmatch(table["id"]):
        raise RuleConfigError(f"consumer {key}: bad ID {table['id']!r}; expected SUI and three digits")
    suitable = read_rule_list(f"consumer {key}.suitable", table.get("suitable", {}), rules)
    review = read_rule_list(f"consumer {key}.review", table.get("review", {}), rules)
    both = sorted(set(suitable) & set(review))
    if both:
        raise RuleConfigError(f"consumer {key}: rule {both[0]} is in both suitable and review")
    return Consumer(
        key, table["id"], table["name"], table["description"].strip(), frozenset(suitable), frozenset(review)
    )


def load_consumers(path: Path, rules: Mapping[str, Rule]) -> dict[str, Consumer]:
    """Read the consumer file; consumers keep the order of the file."""
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except OSError as exc:
        raise RuleConfigError(f"cannot read consumer file {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise RuleConfigError(f"consumer file {path} is malformed: {exc}") from exc
    consumers = {key: read_consumer(key, table, rules) for key, table in data.items()}
    if not consumers:
        raise RuleConfigError(f"consumer file {path} defines no consumer")
    for field_name in ("id", "name"):
        values = [getattr(c, field_name) for c in consumers.values()]
        repeated = [v for v in dict.fromkeys(values) if values.count(v) > 1]
        if repeated:
            raise RuleConfigError(f"consumer file {path}: {field_name} {repeated[0]!r} is used twice")
    return consumers


@cache
def shipped_consumers() -> dict[str, Consumer]:
    """Return the consumers of the shipped file, built once."""
    from .catalog import shipped_rules

    return load_consumers(CONSUMERS_FILE, shipped_rules())
