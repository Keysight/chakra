"""
JSON report, after ESLint's json formatter.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

import json
from pathlib import Path

from ..grading import TraceResult
from ..rule_config import ERROR, WARNING
from .common import trace_findings


def render_json(results: list[tuple[Path, TraceResult]]) -> str:
    """Render findings per trace, following ESLint's json formatter layout."""
    entries = []
    for trace, result in results:
        findings = trace_findings(result)
        messages = [
            {
                "nodeId": f.node_ids[0] if f.node_ids else None,
                "sampleNodeIds": f.node_ids,
                "severity": f.severity,
                "message": str(f.message),
                "count": getattr(f.message, "total", None),
                "ruleId": f.rule,
            }
            for f in findings
        ]
        entries.append(
            {
                "filePath": str(trace),
                "messages": messages,
                "errorCount": sum(f.severity == ERROR for f in findings),
                "warningCount": sum(f.severity == WARNING for f in findings),
                "suitability": {c: result.status(c)[0] for c in result.use_cases},
            }
        )
    return json.dumps(entries, indent=2)
