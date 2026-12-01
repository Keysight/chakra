"""Hits become gaps; the consumer file turns each gap into a level."""

from dataclasses import replace

import pytest
from chakra.src.linter import consumer, linter, messages, rule_config
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.rule_family import Hit


def gap(rule: str) -> consumer.Gap:
    """Build the gap of a bare hit."""
    hit = Hit(rule, [1], {"count": 1, "total": 1, "family": "f"})
    hit = replace(hit, severity=shipped_rules()[rule].severity)
    return consumer.Gap.from_hit(hit, messages.render(messages.default_messages(), rule, **hit.values))


def impacts(rule: str) -> dict[str, str]:
    """Return the non-READY impact of a bare gap per shipped consumer."""
    found = gap(rule)
    result = consumer.TraceResult()
    levels = {c: result.impact_of(c, found) for c in result.consumers}
    return {c: level for c, level in levels.items() if level != "READY"}


def test_every_family_gap_rule_is_a_gap_in_the_catalog() -> None:
    from chakra.src.linter import rule_family

    notes = {"OPS002", "MET012", "MET013", "MET014"}  # notes, not gaps
    needed = {rule for family in rule_family.FAMILIES for rule in family.checks} - notes
    # Fatal findings stop the scan before grading
    needed -= {"MET009", "MET010"}
    rules = shipped_rules()
    assert {r for r in needed if rules[r].is_gap()} == needed


def test_each_case_is_its_own_rule_with_a_flat_impact() -> None:
    assert impacts("OPS001") == {"replay": "REVIEW"}
    assert impacts("OPS005") == {"replay": "NOT SUITABLE"}
    assert impacts("OPS003") == {"replay": "NOT SUITABLE"}
    assert impacts("OPS006") == {"replay": "REVIEW"}
    assert impacts("KIN003") == {"simulator": "REVIEW", "analysis": "REVIEW"}
    assert impacts("KIN005") == {"simulator": "REVIEW", "analysis": "NOT SUITABLE"}


def test_a_suitable_rule_at_warning_gives_review() -> None:
    assert impacts("KIN007") == {"simulator": "REVIEW", "analysis": "REVIEW"}


def test_every_gap_rule_is_read_by_at_least_one_consumer() -> None:
    result = consumer.TraceResult()
    for rule in shipped_rules().values():
        if rule.is_gap() and rule.severity != "fatal":  # fatal stops the scan
            assert any(c.impact(rule.id, rule.severity) != "READY" for c in result.consumers.values()), rule.id


def test_consumers_load_in_order_with_stable_ids() -> None:
    shipped = consumer.TraceResult().consumers
    assert list(shipped) == ["replay", "simulator", "analysis"]
    assert [a.id for a in shipped.values()] == ["SUI001", "SUI002", "SUI003"]


def test_consumer_impact_is_no_longer_a_settable_field(caplog) -> None:
    rules = rule_config.apply_overrides(shipped_rules(), ["DAG001.consumer_impact.replay=READY"])
    assert rules == shipped_rules()
    assert "unknown field" in caplog.text


@pytest.mark.parametrize("severity", ["info", "pass"])
def test_info_and_pass_hits_lower_no_consumer_level(tmp_path, severity) -> None:
    """Grading ignores info and pass hits, as it ignores a rule with no hit."""
    from families import node, write_trace

    path = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    assert linter.lint_trace(path).gaps  # the bare trace has gaps to ignore
    settings = [f"{rule.id}.severity={severity}" for rule in shipped_rules().values() if not rule.required]
    result = linter.lint_trace(path, rules=rule_config.apply_overrides(shipped_rules(), settings))
    assert not result.gaps
    assert all(result.status(c)[0] == consumer.READY for c in result.consumers)
    assert bool(result.findings) == (severity == "info")
