# The Chakra Linter

## Purpose

- Measure how usable each Chakra execution trace (`.et` file) is before teams rely on it.
- Grade usability per use case, because a trace serves some uses fully and others partially or not at all.
- Detect defects automatically, without manual inspection in a UI.
- Give engineers a suitability verdict per use case with a specific reason for each gap.

## Contents

- [Problem Statement](#problem-statement)
- [Goals](#goals)
- [Position in the Toolchain](#position-in-the-toolchain)
- [Methodology](#methodology)
- [Architecture](#architecture)
  - [Module Interaction](#module-interaction)
- [Rule Configuration](#rule-configuration)
  - [The `@rule` Decorator](#the-rule-decorator)
  - [Source of Truth](#source-of-truth)
  - [Traceability](#traceability)
  - [Validation](#validation)
  - [Usage](#usage)
  - [Rule ID Policy](#rule-id-policy)
- [Extending the Linter](#extending-the-linter)
  - [1. Change a Rule](#1-change-a-rule)
  - [2. Add a Rule](#2-add-a-rule)
  - [3. Add a Family](#3-add-a-family)
  - [4. Add a Shared Fact](#4-add-a-shared-fact)
  - [Verification Checklist](#verification-checklist)

## Problem Statement

- Teams share Chakra traces without a standard check of what each trace supports.
- Trace quality varies with the producer, the conversion pipeline, and the capture method.
- Defects surface late, often as misleading results in a downstream tool.
- Consumers have no fast way to determine whether a trace fits their purpose.
- Trace authors receive no structured feedback on what to correct.

## Goals

- Provide a quick, standalone linter for Chakra traces.
- Scan a set of traces and report how usable each one is per use case.
- Detect structural, semantic, and completeness defects.
- Provide specific evidence that helps trace authors and consumers resolve gaps.
- Serve as a quality gate for tools that require well-formed traces, such as replay.

## Position in the Toolchain

- The linter reads `.et` files only. It runs standalone and needs no other Chakra tool.
- Standalone use: lint any `.et` file or directory, whatever produced it (converter, generator, or another tool).
- Pipeline use: it runs last, after conversion and before any consumer reads the traces.

| Stage   | Tool                | Input                          | Output                    |
|---------|---------------------|--------------------------------|---------------------------|
| Trace   | PyTorch profilers   | Workload run                   | Host trace, device trace  |
| Link    | `chakra_trace_link` | Host trace, device trace       | Merged host-device JSON   |
| Convert | `chakra_converter`  | Merged host-device JSON        | Chakra `.et` files        |
| Lint    | `chakra_linter`     | `.et` files or directories     | Usability report          |

Standalone example:

```bash
chakra_linter traces/ --report-output report.md
```

Pipeline example:

```bash
# 1. Trace: capture host and device traces per rank (PyTorch profilers)

# 2. Link: merge host and device traces
chakra_trace_link \
    --chakra-host-trace host_trace_0.json \
    --chakra-device-trace device_trace_0.json \
    --rank 0 \
    --output-file linked_0.json

# 3. Convert: encode the merged trace as protobuf
chakra_converter PyTorch --input linked_0.json --output traces/chakra.0.et

# 4. Lint: grade every trace in the directory per use case
chakra_linter traces/ --report-output report.md
```

- In a pipeline, run the lint stage after every conversion to detect defects at the stage that introduced them.
- Use the report as a gate before replay, simulation, or analysis starts.
- Share the report with the trace so consumers see the supported uses.

## Methodology

- Usability is a degree, not a yes or no answer. Every trace receives one usability value per use case.
- Each use case lists the rules it reads; a rule's severity and the list set the value, and the worst value wins.
- Rules for decode failure, empty traces, schema violations, and DAG validity set `NOT SUITABLE` for every use case.
- Use cases (full definitions live in [linter.toml](linter.toml); the report prints the same text):
  - **Replay:** re-executes operators; requires collective and point-to-point communication attributes, read from the host-side `record_param_comms` operators (no device-side communication node needed), and replay units: the outermost CPU nodes (`is_cpu_op` true) that carry a non-empty `op_schema`, with I/O that fits it. Replay runs a unit with its whole subtree, so descendants are not graded. GPU kernels need no schema; replay runs the CPU operator that launches them. Durations may be zero, because replay runs the operator rather than modeling its time.
  - **Simulator:** models timing from the graph; requires communication attributes and a duration or I/O for each compute node.
  - **Analysis:** reads timing and structure; requires nonzero durations, a device link, and capture metadata (`pid`, `time`, `start_ts`, `finish_ts`).
- Synthetic traces skip the timing and Kineto checks, so they favor simulator suitability. No separate flag applies.
- Example: a replay unit lacks `op_schema` but has a duration above zero. Replay cannot call it; simulator and analysis are `READY`.
- A replay unit with an `op_schema` and readable I/O that fits the schema is replayable, whatever its duration.

## Architecture

- One logical pass over the `.et` file feeds every rule family; no rule re-reads the file.
- A trace of 32 MiB or more splits into byte ranges of whole nodes. Worker processes decode the ranges, each with fresh families, and the linter merges the results in file order.
- The linter falls back to one process for a smaller trace, a gzip trace, or a node ID that repeats across ranges. The result never depends on the worker count.
- Each rule's text and severity sit in the `@rule` decorator of its check in `*_rules.py`.
- Each use case's text, the rules it reads and its severity overrides sit in [linter.toml](linter.toml).
- Global rule settings (`enabled`, `severity`, `message`, `exempt`) sit in the `[rules.<selector>]` tables of the same file.
- Each module has one job:

| Module | Job |
|--------|-----|
| `linter.py` | Library entry point: `lint_trace` builds the families, scans, collects hits, and grades them. |
| `cli.py` | Command line: parses options, loads the rule settings, lints each trace, prints reports; the `chakra_linter` entry point. |
| `*_rules.py` | One rule family each; fills accumulators and returns hits. |
| `index_builder.py` | Makes the pass over one trace or one byte range, merges range results, and holds the shared `TraceIndex`: generic node facts plus the attribute values that families ask it to store. |
| `parallel.py` | Splits a large trace into byte ranges, decodes them in worker processes, and yields the results in file order. |
| `io_fields.py` | Parses and counts the I/O fields of a node; shared by the replay and communication families. |
| `rule_family.py` | Defines the `@rule` decorator, `Hit` and `GradedHit`, the `RuleFamily` base class with its self-merging accumulators, and the cross-family checks. |
| `exempt.py` | Matches annotation names against the shell-style patterns of a rule's `exempt` list. |
| `sampling.py` | `Samples` and `SampleMap` keep a few sample node IDs per defect and merge themselves across byte ranges. |
| `origin.py` | Infers the trace origin (`PYTORCH`, `CAPTURED`, `SYNTHETIC`) once, from the header and the attribute names seen. |
| `environment.py` | Reports the installed Chakra and package versions. |
| `grading.py` | Grades hits: `run_checks` runs the gate families first and stops on a fatal hit; `assign_severity` and `grade` sort them into findings, notes and gaps; holds the single `Finding` record and `TraceResult` and the per-use-case impact. |
| `linter_config.py` | Loads and validates `linter.toml`; maps a rule and severity to an impact per use case, honoring its severity overrides. |
| `linter.toml` | Holds the global rule settings and each use case: the rules it reads, in `suitable` and `review` lists, and its severity overrides. |
| `messages.py` | Fills message templates from the rule catalog, with the values of the hit and the trace-wide facts passed in, and appends the count and sample node IDs (`sample_text`). |
| `reports/` | One module per format: `markdown.py`, `html_page.py`, `stylish.py` (CLI text), `json_report.py`, `sarif.py`; `common.py` holds the shared rows, and `__init__.py` registers the formats. |
| `inventory.py` | Prints the `--list-rules` and `--list-use-cases` listings. |
| `rule_config.py` | Defines `Rule` and the common placeholders, validates them, and applies rule setting overrides. |
| `catalog.py` | Lists the shipped families in report order and builds them; it holds the shipped rules. |

- A hit carries a severity: `fatal` stops the scan; `error`, `warning`, and `info` show the message; `pass` shows nothing. For suitability, `info` counts as `pass`: it lowers no use case impact. A use case reads a rule through its `suitable` or `review` list: a `suitable` rule gives `NOT SUITABLE` at `error` and `REVIEW` at `warning`; a `review` rule gives `REVIEW` at either severity.

### Module Interaction

- Participants are modules; arrows follow one lint run in order.
- Orange blocks mark where each recipe in [Extending the Linter](#extending-the-linter) touches the flow.

```mermaid
sequenceDiagram
    autonumber
    participant CLI as cli.py, linter.py<br/>main, lint_trace
    participant CFG as rule_config.py, catalog.py<br/>Rule, overrides, shipped rules
    participant FAM as *_rules.py<br/>RuleFamily subclasses
    participant IDX as index_builder.py, parallel.py<br/>IndexBuilder, TraceIndex, shards
    participant POL as grading.py, messages.py<br/>gap policy, render

    CLI->>CFG: shipped_rules(), apply_overrides()
    CFG-->>CLI: effective rules, message templates

    rect rgb(255, 224, 178)
    Note over CFG: Recipe 2, step 2: declare any new placeholder<br/>in the family's placeholders before a message uses it
    end

    CLI->>FAM: build_families(rules) in catalog order, one per family; a family reads its own rule settings
    FAM->>CFG: import time: check_rule() validates each @rule

    rect rgb(255, 224, 178)
    Note over FAM: Recipe 2, step 3: add an @rule("ID") method to a family<br/>Recipe 3: or add a new RuleFamily subclass<br/>with a unique prefix, listed in catalog.py
    end

    CLI->>IDX: IndexBuilder(path, families).build(jobs, rules)
    Note over IDX: a large trace splits into byte ranges,<br/>workers decode them, results merge in file order

    loop once per node (the only read of the file)
        IDX->>IDX: decode node, fill TraceIndex facts
        IDX->>FAM: add(node, index), only for the node types it declares
        Note over FAM: update counters and samples only,<br/>never retain node
    end

    rect rgb(255, 224, 178)
    Note over IDX: Recipe 4: a value a family needs<br/>joins its stored_attrs and the builder fills it here
    end

    IDX-->>CLI: TraceIndex

    loop each family
        CLI->>FAM: finish(index)
        Note over FAM: run enabled @rule checks,<br/>resolve cross-node checks here
        FAM-->>CLI: list of Hit
    end

    CLI->>POL: assign_severity(hits), then grade(hits, say)
    POL->>CFG: message template by rule ID

    rect rgb(255, 224, 178)
    Note over POL: Recipe 2, step 4: list the rule in the suitable or review<br/>section of each use case in linter.toml
    end

    POL-->>CLI: Finding lists
    CLI->>CLI: TraceResult, then render reports
```

## Rule Configuration

- Every rule is declared once, in the `@rule` decorator of the check that implements it.
- `catalog.py` imports every family and lists the shipped rules in report order.
- A user changes rules in the `[rules.<selector>]` tables of `linter.toml`, or for one run with `--set`.

### The `@rule` Decorator

```python
@rule(
    ABC001,
    name="abc-example",
    severity=ERROR,
    message="{count} nodes have the defect",
    description="What the rule checks and why it matters.",
)
def example(self, index: TraceIndex) -> list[Hit]: ...
```

| Argument      | Required | Constraint                                                          |
|---------------|----------|---------------------------------------------------------------------|
| ID (positional) | Yes    | Two or three capital letters plus three digits, such as `ABC001`.   |
| `name`        | Yes      | Kebab-case label, unique across rules.                              |
| `severity`    | Yes      | `fatal`, `error`, `warning`, `info`, or `pass`. One fixed value; a case that differs is a separate rule. |
| `message`     | Yes      | Report text. `{placeholders}` must be common or declared by the family. |
| `description` | Yes      | What the rule checks and why it matters. Ends with a period.        |
| `enabled`     | No       | Default `True`; `False` drops the rule's findings before grading.   |
| `required`    | No       | `True` for rules that cannot be disabled or re-graded. |
| `exempt`      | No       | Shell-style name patterns exempt from the check.                    |
| `noun`        | No       | Singular and plural of what the finding counts; default `("node", "nodes")`. |

- The ID prefix groups rules by area. `chakra_linter --list-rules` shows every rule.
- IDs stay stable and are never reused for a different rule.
- A class constant such as `ABC001 = "ABC001"` names the ID once for the decorator and for `Hit`.

### Source of Truth

- Rule family modules (`*_rules.py`) own detection and the rule declarations. Each family class fills accumulators during the single pass over the trace, and its `@rule` methods turn them into findings.
- `COMMON_PLACEHOLDERS` in `rule_config.py` lists the placeholders every message may use (`count`, `total`, `type`, `name`). A family declares any other placeholder it supplies in its `placeholders` mapping, with a description, and supplies trace-wide values from `facts(index)`.
- `linter.toml` holds one entry per use case: its ID, name, text, the rules it reads in `[<use_case>.suitable]` and `[<use_case>.review]`, and optional severity overrides in `[<use_case>.severity]`.
- `linter.toml` also holds the global rule settings in `[rules.<selector>]` tables; `rules` is not a use case name.
- Each rule has one default severity. A check never overrides it. A case that differs is a separate rule.
- A use case may grade a rule at another severity through `[<use_case>.severity]`; the report and the exit code keep the global severity.
- A rule listed in no section of a use case is ignored by that use case. A rule in two sections of one use case is rejected at load.
- `assign_severity` gives each hit the severity of its rule in the effective rules, so `[rules.*]` and `--set` severity changes reach grading. A `Hit` has no severity; a `GradedHit` does.
- `lint_trace` passes the trace-wide facts to `render` explicitly; no module state carries them.

| Concern                   | Defined in                      |
|---------------------------|---------------------------------|
| Rule ID, name, wording    | `@rule` in `*_rules.py`         |
| Severity                  | `@rule` in `*_rules.py`         |
| Use cases and the rules each reads | `linter.toml`       |
| Global rule settings, per-use-case severity | `linter.toml` |
| Enabled by default        | `@rule(enabled=...)`            |
| Exempt annotation names   | `exempt=` on the rule that uses them |
| Detection logic           | `*_rules.py` (one family per category) |
| Placeholder names, meaning | `COMMON_PLACEHOLDERS` in `rule_config.py`, or `placeholders` on the family class |
| Report order of families  | `FAMILIES` in `catalog.py`      |
| Rule ID prefix of a family | `prefix` on the family class   |

### Traceability

One rule ID links a Hit to its outputs.

- `rule ID`: joins the Hit to its `@rule` declaration.
- Config file: joins the rule to the verdict through the `suitable` and `review` lists, with the finding's severity, or the use case's severity override.
- Values, best to worst: `READY`, `REVIEW`, `NOT SUITABLE`.
- `info` and `pass` Hits lower no use case. `fatal` stops the scan.
- `TraceResult.status` takes the worst value per use case across all findings.
- The CLI and the report show the same rows: findings, then one suitability row per use case.

### Validation

- Import time: each `@rule` is validated when its family class is created. A bad ID, name, severity, description or message placeholder raises `TypeError`, and the linter does not start.
- Config file: `load_use_cases` rejects an unknown rule ID, a rule listed twice or in both sections, a duplicate use case ID or name, an unknown key, a bad or `fatal` severity override, an override of a required rule, and a malformed file. `load_rule_settings` rejects a `rules` entry that is not a table per rule. The linter exits with code 2.
- Family: `RuleFamily` rejects a rule ID outside its `prefix`, a stored attribute without a declared kind, a placeholder that shadows a common one, and a message that uses an undeclared placeholder.
- Catalog: `check_families` rejects a reused prefix, rule ID, rule name or placeholder when `catalog.py` loads.
- Rule settings: `[rules.*]` entries and `--set` entries are checked before any trace scan; an unsupported entry logs a warning and is skipped. An unreadable config file stops the run.
- `tests/linter/test_rule_catalog.py` enforces the criteria that the decorator cannot express:
  - IDs and names are unique.
  - Prefix groups are contiguous and numbered from 001.
  - Placeholder names are declared by a family. A check that omits a value prints `n/a`; a test that renders the message catches it.
  - `exempt` belongs to one rule only.
  - Required rules are exactly the fatal ones.
- `tests/linter/test_rule_inventory.py` confirms that the catalog and the CLI agree.
- `tests/linter/test_rule_overrides.py` covers the override syntax, the `[rules.*]` tables and their errors.
- `tests/linter/test_linter_config.py` covers use case loading and per-use-case severity.
- `tests/linter/test_parallel_scan.py` confirms that a multiprocess scan equals a one-process scan.

### Usage

- `paths` lists traces or directories; a directory yields its `.et` files, and `--recursive` descends into subdirectories.
- `--report-output FILE` writes the report to `FILE`, or `-` for stdout; without it, no report is written.
- `--report-format {markdown,html}` selects the report format; the default is `markdown`.
- `--cli-color {auto,always,never}` colors the CLI output; `auto` colors a terminal only.
- `--cli-output FILE` also saves the uncolored CLI output to `FILE`.
- `--cli-format {text,json,sarif}` selects the format of the `--cli-output` file; the default is `text`.
- `--list-rules` prints every rule grouped under its family, with its severity and enabled state, as overridden for the run, then exits. A trailing `(set: ...)` names each field that differs from the shipped default.
- `--list-use-cases` prints each use case with its ID, a one-line summary, the rules it reads in `suitable` and `review`, and its severity overrides, as loaded from `--config`, then exits.
- `--config FILE` reads the use cases and rule settings from `FILE`, in the format of `linter.toml`; copy the shipped file to start. A custom file replaces the shipped use cases.
- `--set SELECTOR.FIELD=VALUE` overrides one field for one run; it repeats and wins over the config file.
  - `SELECTOR` is a rule ID, name, or prefix, such as `DAG`.
  - `FIELD` is `enabled`, `severity`, `message`, or `exempt` (comma-separated patterns).
  - A required rule rejects `enabled` and `severity` changes.
  - A setting the linter cannot honor is logged as a warning and skipped whole; the run continues. Causes: malformed syntax, an unknown selector or field, a bad value, a required-rule change.
- Rule settings in `linter.toml` replace the former `--set-file`, `--enable-rule` and `--disable-rule` options:

```toml
[rules.STO007]            # selector: ID, name or prefix
severity = "info"
enabled = false

[analysis.severity]       # per use case; the rule keeps its global severity
TIM004 = "error"
```

- `[<use_case>.severity]` maps a rule ID to `error`, `warning`, `info` or `pass` for that use case only. `info` and `pass` give `READY`. `pass` shows a note only and adds no finding row.
- A rule listed in a severity table still needs a `suitable` or `review` entry for the use case to read it.
- `--log-level {debug,info,warning,error,critical}` sets the verbosity of messages on stderr; the default is `warning`.
- `--jobs N` sets the processes that decode a trace of 32 MiB or more; the default `0` uses one per core up to 8, and `1` reads in one process. The result does not depend on `N`.
  - `warning` shows each ignored setting or selector.
  - `info` also lists each applied setting.
  - `error` silences the warnings.
- Example: disable one rule and downgrade another for a run.

```bash
chakra_linter traces/ --set KIN001.enabled=false --set STO007.severity=info
```

### Rule ID Policy

- Rule IDs are a prefix of two or three capital letters plus three digits, such as `STO007`.
  - Prefixes in use: `MET`, `DAG`, `KIN` (device links), `TIM` (timing), `COM`, `STO`, `OPS`, `ATT`.
  - A prefix groups rules by topic, and each family class owns one prefix, so `--list-rules` groups match the prefixes.
- The linter evolves with tracing. New rules, retired rules and renamed rules are expected between releases.
- Severity policy: a missing or undefined value is an error, a zero size is a warning because the size may be missing, and an unknown enum value is an error. Counts and notes use `info` or `pass`.
- A retired ID is never reassigned; a new meaning takes a new ID.
- No alias or deprecation map exists. A stale `[rules.*]` or `--set` entry logs a warning and is skipped, so a config file does not stop a run.
- Consumers of the output, such as SARIF dashboards, key on the rule ID. Record any renumbering in the release notes.
- Run the linter continuously against current traces so that a stale setting surfaces as a warning.
- Run the linter tests after every change.

## Extending the Linter

- Four tasks cover every extension. Pick one recipe and follow its steps in order.

| Task                     | Recipe                                  | Typical size       |
|--------------------------|-----------------------------------------|--------------------|
| Change an existing rule  | [1. Change a Rule](#1-change-a-rule)    | One edit           |
| Add a rule to a family   | [2. Add a Rule](#2-add-a-rule)          | Three files, 20 lines |
| Add a rule family        | [3. Add a Family](#3-add-a-family)      | One new module     |
| Add a fact several families need | [4. Add a Shared Fact](#4-add-a-shared-fact) | One field |

- Terms used below:
  - **Family:** a `RuleFamily` subclass in a `*_rules.py` module. It counts defects during the pass and turns the counts into findings.
  - **Accumulator:** a counter, sample list, or scalar that a family updates in `add`.
  - **Hit:** one finding of one rule, with sample node IDs and message values.
  - **Use case:** a consumer purpose (replay, simulator, analysis) graded from the hits.

### 1. Change a Rule

- Wording, severity, or default state for all use cases: edit the rule's `@rule(...)` call in `*_rules.py`.
- Severity for one use case only: add the ID to `[<use_case>.severity]` in `linter.toml`.
- Whether a use case reads the rule: move the ID between the `suitable` and `review` lists of `linter.toml`, or remove it from both.
- Confirm with `chakra_linter --list-rules` and `chakra_linter --list-use-cases`.

### 2. Add a Rule

1. **Choose the ID.**
   - Run `chakra_linter --list-rules`, find the prefix of the area, and take the next number. Numbers stay contiguous from `001`.
   - Never reuse the ID of a retired rule.
2. **Declare any new placeholder.**
   - Add the name and a description to the `placeholders` mapping of the family; a placeholder name has one owner across all families.
   - Supply its value in the `Hit` values, or from the family's `facts(index)` for a trace-wide value.
   - Skip this step when the message uses only common placeholders, such as `{count}`.
3. **Write the check in the family.**
   - Name the ID as a class constant.
   - Update accumulators in `add`. Call `flag` or the family's counting helper, and never keep `node`.
   - Add a `@rule` method that returns the hits. Each hit carries the ID of its own rule; `finish` raises `TypeError` for any other ID, and `flag` raises `KeyError` for an ID without a `@rule`. Resolve cross-node checks in this method, which runs from `finish`.
4. **Grade the rule per use case.**
   - Add the ID to the `suitable` or `review` list of each use case that depends on it, in `linter.toml`.
   - A rule in no list never changes a verdict.
5. **Test and verify.** See [Verification Checklist](#verification-checklist).

Illustrative example (STO013 does not exist): a storage node with an empty name, added to `StorageRules` in [storage_rules.py](storage_rules.py).

```python
# 1. Constant in the class body, next to STO012
STO013 = "STO013"  # storage node without a name


# 2. Detection in `add`; `flag` counts the node and keeps sample IDs
def add(self, node: Node, index: TraceIndex) -> None:
    ...
    if node.type == STORAGE_NODE and not node.name:
        self.flag(self.STO013, node)


# 3. Declaration and result; `hits` builds one Hit per node type
@rule(
    STO013,
    name="sto-unnamed-node",
    severity=WARNING,
    message="storage node without a name",
    description="A storage node has an empty name. Reports cannot identify it.",
)
def unnamed_node(self, index: TraceIndex) -> list[Hit]:
    """Report storage nodes with an empty name."""
    return self.hits(self.STO013)
```

```toml
# 4. In linter.toml, under the use cases that read the rule
[analysis.review]
rules = [
    "STO013", # warning: sto-unnamed-node
]
```

- `add` and the counters carry the detection; the `@rule` method and `linter.toml` carry the policy.
- The new rule needs no merge code: `counts` is a `Counter` and `ids` is a `SampleMap`, and the base class folds both. A new accumulator of a supported type folds the same way.

### 3. Add a Family

1. Create `<area>_rules.py` with a `RuleFamily` subclass.
   - Set a unique `prefix` (the letters of its rule IDs).
   - Set `node_types` to the node types that `add` needs; `None` reads every node.
2. Declare at least one `@rule` method. A family without rules raises `TypeError`.
3. Implement the family contract:
   - `__init__` creates the accumulators and calls `super().__init__(disabled)`.
   - `add(node, index)` runs once per node; it keeps only counters, samples, and scalars. `index` holds the facts of that node.
   - Set `attr_kinds` (attribute name to required value field) and `stored_attrs` (attributes whose values the index stores, each with a kind) when the family reads attributes; the builder takes the union over all families. Read a stored value with `index.value(name, node_id, default)`.
   - Call `super().__init__(disabled)`; `build_families` rejects a family that enables a disabled rule.
   - Do not write `merge`. The base class folds every public attribute set in `__init__` by its type: numbers add, flags combine with or, `Counter` adds per key, `set` and `list` extend, and `Samples`, `SampleMap` and any object with its own `merge` fold themselves. A plain `dict` must not repeat a key across shards (a node-ID map never does); a repeat raises `TypeError`. Keep a maximum in a `Peak` (`peak.see(value)`); a bare number would add across shards. A name that starts with an underscore holds configuration or a cache and is skipped.
   - Use `index.origin` (a `TraceOrigin`) to branch on captured versus generated traces; never re-derive it.
   - `resolve(index)` and `facts(index)` are optional hooks for derived facts and trace-wide placeholders; `facts` may supply only the placeholders the family declares.
   - `finish(index)` runs once after the pass; the default runs every enabled `@rule` method.
   - Override `create(disabled, rules)` only when the family needs a setting of its rules, as `ReplayRules` reads the `exempt` list of OPS001. `exempt` takes a tuple of patterns, and only OPS001 uses it today; another owner also needs `EXEMPT_OWNER` in `test_rule_catalog.py`.
4. Add the class to `FAMILIES` in `catalog.py`. Its position sets where its rules appear in the report.
5. List the rules in `linter.toml`, as in recipe 2, step 4.
6. Read [storage_rules.py](storage_rules.py) as the reference family: it holds counters in `add` and builds hits in one helper.

### 4. Add a Shared Fact

- Use this recipe for a value that every family reads from every node, such as a node name or a dependency list.
- A value of one attribute needs no index change: list the attribute in `stored_attrs` of the family and read it with `index.value`.
- Otherwise add a field to `TraceIndex` and fill it in `IndexBuilder` in [index_builder.py](index_builder.py).
- Declare the field with `fact(mode, factory)` and name how ranges fold (`update`, `nested`, `counter`, `union`, `extend`). `update` is for maps keyed by node ID: a repeated key sends the scan to one pass. Use `counter` for counts.
- Declare a value that the builder sets itself, such as a header fact, with `held(...)`; the parallel read keeps it. Use `own(...)` only for values that `merge` handles by hand.
- Read a stored attribute with `index.value`; the name must be in `stored_attrs` of a family, or the call raises `KeyError`.
  - A field without a declared mode fails `test_every_index_field_declares_how_spans_merge`.
- A fact that one family alone needs belongs in that family as an accumulator, not in the index.
- Never copy nodes into a family as a substitute.

### Verification Checklist

- Run the linter tests from the repository root: `.venv/bin/python -m pytest tests/linter`.
- Add a test beside the family, such as [test_storage_rules.py](../../tests/linter/test_storage_rules.py).
  - Build a minimal `Node`, run the family, and assert on the rule IDs that fire.
  - Cover one clean node and one defective node.
- `test_rule_catalog.py` fails on a duplicate ID or name, a gap in the numbering, a placeholder name that no family declares, or a required rule that is not fatal.
- `test_parallel_scan.py` confirms that shards merge to the one-pass result, and that every accumulator of every family has a type that `merge` can fold.
- `tests/linter/conftest.py` fails any test whose rendered message lacks a value for a template field; a check must supply every placeholder its message uses.
- Run `chakra_linter --list-rules` and confirm the new rule, severity, and state.
- Run `chakra_linter --list-use-cases` and confirm each use case lists the rule.
- Run the linter on a trace that shows the defect and confirm the finding and the verdict.

