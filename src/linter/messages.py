"""
Rule message rendering: templates, placeholders and trace-wide values.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

import re
import string
from collections.abc import Mapping
from functools import cache
from importlib.metadata import PackageNotFoundError, version

from .catalog import shipped_rules
from .rule_config import DEFAULT_STREAM, LOG, Rule, RuleConfigError, master_placeholders

# Message template per rule ID
Messages = dict[str, str]


def rule_messages(rules: Mapping[str, Rule]) -> Messages:
    """Return the template per rule."""
    return {rule_id: rule.message for rule_id, rule in rules.items()}


@cache
def default_messages() -> Messages:
    """Return the templates of the shipped rules, built once."""
    return rule_messages(shipped_rules())


class Message(str):
    """Rule text that remembers how many items it covers."""

    total: int | None
    noun: tuple[str, str]

    def __new__(
        cls,
        text: str,
        total: int | None = None,
        noun: tuple[str, str] = ("node", "nodes"),
    ) -> "Message":
        message = super().__new__(cls, text)
        message.total, message.noun = total, noun
        return message


def sample_text(message: str, ids: list[int] | None) -> str:
    """Append the count and sample node IDs, as (17 nodes; samples 9, 41, 65)."""
    count = getattr(message, "total", None)
    ids = ids or []
    parts = []
    # Skip a count that the message already states
    if count and not re.search(rf"(?<![\d,])(?<!\d\.){count:,}(?![\d,]|\.\d)", message):
        parts.append(f"{count:,} {getattr(message, 'noun', ('node', 'nodes'))[count != 1]}")
    if ids:
        parts.append(f"sample{'s' if len(ids) > 1 else ''} {', '.join(map(str, ids))}")
    return f"{message} ({'; '.join(parts)})" if parts else str(message)


# Stand-in for a placeholder that a finding cannot fill
NOT_AVAILABLE = "n/a"


def placeholder_text(value: object) -> str:
    """Format one placeholder value; integers get thousands separators."""
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return str(value)


def render(
    messages: Messages,
    rule_id: str,
    *,
    facts: Mapping[str, object],
    noun: tuple[str, str] = ("node", "nodes"),
    **values: object,
) -> Message:
    """
    Fill a rule's message template; keep the count and its `noun` for the CLI suffix.

    Every placeholder of the schema list is available to every message:
    the finding's own values win, then the trace-wide `facts` (start, finish,
    total, schema), then the version and stream, then `n/a`. A template field
    that none of them fills is logged, because the check should have given it.
    """
    merged = {name: NOT_AVAILABLE for name in master_placeholders()}
    merged |= {"version": chakra_version(), "stream": DEFAULT_STREAM}
    merged |= {**facts, **values}
    used = {name for _, name, _, _ in string.Formatter().parse(messages[rule_id]) if name}
    unfilled = sorted(used - {"version", "stream"} - facts.keys() - values.keys())
    if unfilled:
        LOG.warning("rule %s message has no value for %s", rule_id, ", ".join(unfilled))
    text = {key: placeholder_text(value) for key, value in merged.items()}
    count = values.get("count")
    try:
        body = messages[rule_id].format(**text)
    except KeyError as exc:
        raise RuleConfigError(f"rule {rule_id} message uses unknown placeholder {{{exc.args[0]}}}") from exc
    return Message(
        body,
        count if isinstance(count, int) and not isinstance(count, bool) else None,
        noun,
    )


def package_version(name: str) -> str:
    """Return an installed package version, or 'not installed'."""
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


@cache
def chakra_version() -> str:
    """Return the Chakra version; PyPI says mlc-chakra, source says chakra."""
    found = (package_version(name) for name in ("mlc-chakra", "chakra"))
    return next((v for v in found if v != "not installed"), "not installed")
