"""
Chakra trace linter: scan one trace and grade its findings per use case.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections.abc import Callable, Mapping
from pathlib import Path

from .attribute_rules import AttributeRules
from .catalog import shipped_rules
from .grading import TraceResult, assign_severity, grade
from .index_builder import IndexBuilder
from .linter_config import UseCase, shipped_use_cases
from .messages import Message, render, rule_messages
from .rule_config import FATAL, Rule
from .rule_family import GradedHit, build_families


def lint_trace(
    path: Path,
    rules: Mapping[str, Rule] | None = None,
    use_cases: Mapping[str, UseCase] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    jobs: int = 1,
) -> TraceResult:
    """
    Scan one trace; the config file turns each finding into an impact.

    The trace origin (PyTorch capture or synthetic) is inferred from content.
    `rules` holds the effective rule settings, the shipped ones by default;
    a disabled rule reports nothing, and each rule's severity and message
    come from here. `use_cases` lists the rules each use case reads; the
    shipped file by default.
    `on_progress` receives (nodes read, total) every PROGRESS_STEP nodes; the
    total comes from a fast scan once the header decodes.
    `jobs` above 1 lets large traces decode in that many processes.
    """
    rules = rules or shipped_rules()
    use_cases = use_cases or shipped_use_cases()
    # Registered families in report order: findings list in this order
    families = build_families(rules)
    index = IndexBuilder(path, on_progress, AttributeRules.ATTR_KINDS, families).build(jobs, rules)
    for family in families:
        family.resolve(index)
    header = index.header
    facts = {
        k: v
        for k, v in {
            "start": header.get("start_ts"),
            "finish": header.get("finish_ts"),
            "total": index.type_counts.total(),
            **{k: v for f in families for k, v in f.facts().items()},
        }.items()
        if v is not None
    }
    result = TraceResult(
        use_cases=dict(use_cases),
        values=facts,
        total=index.type_counts.total(),
        type_counts=index.type_counts,
        elapsed=index.elapsed,
        pytorch_nodes=index.pytorch_nodes,
        # No capture markers and no device data: generated, so no merge applies
        synthetic=index.synthetic,
    )
    messages = rule_messages(rules)

    def say(hit: GradedHit) -> Message:
        return render(messages, hit.rule, facts=facts, noun=rules[hit.rule].noun, **hit.values)

    # A fatal hit from a gate family stops the scan before grading
    hits = assign_severity([h for f in families if f.gate for h in f.finish(index)], rules)
    fatal = [h for h in hits if h.severity == FATAL]
    if fatal:
        result.problems = [say(h) for h in fatal]
        result.fatal_rule = fatal[0].rule
        return result
    # Integrity ran first; the rest follow in report order
    hits += assign_severity([h for f in families if not f.gate for h in f.finish(index)], rules)
    graded = grade(hits, rules, result.use_cases, say)
    result.findings, result.notes, result.gaps = graded.findings, graded.notes, graded.gaps
    return result
