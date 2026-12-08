"""
Command line of the Chakra trace linter.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

import argparse
import logging
import sys
from pathlib import Path

from .catalog import shipped_rules
from .grading import TraceResult
from .inventory import rule_inventory, use_case_inventory
from .linter import lint_trace
from .linter_config import LINTER_FILE, UseCase, load_rule_settings, load_use_cases, shipped_use_cases
from .parallel import default_jobs
from .reports import CLI_FORMATS, REPORT_FORMATS, stylish_block, stylish_summary, trace_findings
from .rule_config import ERROR, Rule, RuleConfigError, apply_overrides

# Verbosity choices of --log-level, quietest last
LOG_LEVELS = ("debug", "info", "warning", "error", "critical")


def collect_traces(paths: list[Path], recursive: bool = False) -> list[Path]:
    """Expand directories into their .et files, at any depth when recursive."""
    pattern = "**/*.et" if recursive else "*.et"
    traces: list[Path] = []
    for path in paths:
        traces.extend(sorted(path.glob(pattern)) if path.is_dir() else [path])
    return traces


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line options."""
    parser = argparse.ArgumentParser(description="Chakra trace linter.")
    parser.add_argument("paths", nargs="*", type=Path, help="traces or dirs")
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="descend into subdirectories to find .et traces",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        metavar="FILE",
        help="write the report to FILE, or - for stdout; omit for no report",
    )
    parser.add_argument(
        "--report-format",
        choices=tuple(REPORT_FORMATS),
        default="markdown",
        help="format of the report (default: %(default)s)",
    )
    parser.add_argument(
        "--cli-color",
        choices=("auto", "always", "never"),
        default="auto",
        help="color CLI output (default: %(default)s, on for a terminal)",
    )
    parser.add_argument(
        "--cli-output",
        type=Path,
        metavar="FILE",
        help="also save the CLI output, uncolored, to FILE",
    )
    parser.add_argument(
        "--cli-format",
        choices=tuple(CLI_FORMATS),
        default="text",
        help="format of the --cli-output file (default: %(default)s)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        metavar="FILE",
        help=f"read use cases and rule settings from FILE (default: {LINTER_FILE.name}); "
        "a copy of the shipped file is the place to start",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="settings",
        metavar="ID.FIELD=VALUE",
        help="override a rule field for this run, for example STO007.severity=info; the ID may be a "
        "name or prefix; fields: enabled, severity, message, exempt; repeatable; wins over the config file",
    )
    parser.add_argument(
        "--log-level",
        type=str.lower,
        choices=LOG_LEVELS,
        default="warning",
        help="verbosity of messages on stderr (default: %(default)s); settings the linter cannot honor log at warning",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        metavar="N",
        help="processes that decode a large trace (default: 0, one per core up to 8; 1 reads in one process)",
    )
    parser.add_argument(
        "--list-rules",
        action="store_true",
        help="list every rule with its effective settings, then exit",
    )
    parser.add_argument(
        "--list-use-cases",
        action="store_true",
        help="list every use case with the rules it reads, then exit",
    )
    return parser


def lint_traces(
    traces: list[Path],
    rules: dict[str, Rule],
    use_cases: dict[str, UseCase],
    color: bool,
    show_cli: bool,
    jobs: int = 1,
) -> list[tuple[Path, TraceResult]]:
    """Lint each trace in order; print its rows as soon as it is graded."""
    # A full scan takes minutes; show progress on a terminal only
    progress = sys.stderr.isatty()

    def show_progress(text: str) -> None:
        if progress:
            sys.stderr.write(f"\r\033[K{text}")
            sys.stderr.flush()

    results = []
    for index, trace in enumerate(traces, 1):
        label = f"Linting {index}/{len(traces)}: {trace}"

        def on_progress(done: int, total: int, label: str = label) -> None:
            show_progress(f"{label} ({done:,}/{total:,} nodes)")

        show_progress(label)
        try:
            result = lint_trace(trace, rules, use_cases, on_progress, jobs)
        finally:
            show_progress("")
        results.append((trace, result))
        if show_cli:
            print(*stylish_block(trace, result, color), sep="\n", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    """Run the linter; return 0 clean, 1 on any error finding, 2 on bad usage."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s: %(message)s", force=True)
    if not args.paths and not (args.list_rules or args.list_use_cases):
        parser.error("the following arguments are required: paths")

    # Fail before any scan when the rule file or overrides are unusable
    try:
        config = args.config or LINTER_FILE
        settings = [*load_rule_settings(config), *args.settings]
        rules = apply_overrides(shipped_rules(), settings)
        use_cases = load_use_cases(config, shipped_rules()) if args.config else shipped_use_cases()
    except RuleConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.list_rules:
        print(rule_inventory(rules))
        return 0
    if args.list_use_cases:
        color = args.cli_color == "always" or (args.cli_color == "auto" and sys.stdout.isatty())
        print(use_case_inventory(use_cases, color))
        return 0

    # The report on stdout replaces the CLI output
    show_cli = str(args.report_output) != "-"
    color = args.cli_color == "always" or (args.cli_color == "auto" and sys.stdout.isatty())
    traces = collect_traces(args.paths, args.recursive)
    jobs = args.jobs if args.jobs > 0 else default_jobs()
    results = lint_traces(traces, rules, use_cases, color, show_cli, jobs)
    if args.cli_output:
        args.cli_output.write_text(CLI_FORMATS[args.cli_format](results, rules) + "\n")
    if args.report_output:
        report = REPORT_FORMATS[args.report_format](results, rules)
        if show_cli:
            args.report_output.write_text(report + "\n")
        else:
            print(report)
    if show_cli:
        print(stylish_summary(results, color))
    # Nonzero exit on any error, as linters do, so CI can gate on it
    return 1 if any(f.severity == ERROR for _, r in results for f in trace_findings(r)) else 0
