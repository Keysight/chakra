"""
Shipped rule catalog: every family's rules, in report order.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from functools import cache

from . import (
    attribute_rules,  # noqa: F401  (registers its family)
    comm_rules,  # noqa: F401  (registers its family)
    dag_rules,  # noqa: F401  (registers its family)
    kineto_rules,  # noqa: F401  (registers its family)
    metadata_rules,  # noqa: F401  (registers its family)
    replay_rules,  # noqa: F401  (registers its family)
    storage_rules,  # noqa: F401  (registers its family)
    timing_rules,  # noqa: F401  (registers its family)
)
from .rule_config import Rule
from .rule_family import FAMILIES


@cache
def shipped_rules() -> dict[str, Rule]:
    """Return the rules declared by the families, in report order."""
    rules: dict[str, Rule] = {}
    for family in sorted(FAMILIES, key=lambda f: f.order):
        rules.update(sorted(family.rules.items()))
    return rules
