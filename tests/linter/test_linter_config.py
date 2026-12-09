"""The config file: use cases, per-use-case severity and the grading they drive."""

from pathlib import Path

import pytest
from chakra.src.linter import cli, linter
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.linter_config import LINTER_FILE, UseCase, load_use_cases, shipped_use_cases
from chakra.src.linter.rule_config import RuleConfigError
from families import node, write_trace

HEAD = 'id = "SUI001"\nname = "Replay"\ndescription = "Replay text."\n'


def write(tmp_path: Path, text: str) -> Path:
    """Write a config file and return its path."""
    path = tmp_path / "linter.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_shipped_file_lists_only_known_rules_once_per_use_case() -> None:
    for use_case in shipped_use_cases().values():
        assert not use_case.suitable & use_case.review, use_case.key
        assert (use_case.suitable | use_case.review) <= set(shipped_rules()), use_case.key


def test_impact_follows_section_and_severity() -> None:
    use_case = UseCase("c", "SUI009", "C", "text", frozenset({"DAG001"}), frozenset({"MET001"}))
    assert use_case.impact("DAG001", "error") == "NOT SUITABLE"
    assert use_case.impact("DAG001", "warning") == "REVIEW"
    assert use_case.impact("MET001", "error") == "REVIEW"
    assert use_case.impact("MET001", "warning") == "REVIEW"
    assert use_case.impact("COM001", "error") == "READY"  # unlisted rule is ignored


def test_severity_replaces_the_rule_severity_for_one_use_case() -> None:
    use_case = UseCase("c", "SUI009", "C", "t", frozenset({"TIM004"}), severity={"TIM004": "error"})
    assert use_case.impact("TIM004", "warning") == "NOT SUITABLE"
    softer = UseCase("c", "SUI009", "C", "t", frozenset({"DAG001"}), severity={"DAG001": "info"})
    assert softer.impact("DAG001", "error") == "READY"
    assert UseCase("c", "SUI009", "C", "t", frozenset({"DAG001"})).impact("DAG001", "info") == "READY"


def test_the_rules_table_is_not_a_use_case(tmp_path) -> None:
    text = f"[rules.TIM004]\nseverity = 'error'\n[a]\n{HEAD}"
    assert list(load_use_cases(write(tmp_path, text), shipped_rules())) == ["a"]


def test_a_use_case_severity_loads(tmp_path) -> None:
    text = f"[a]\n{HEAD}[a.severity]\nTIM004 = 'error'\n"
    assert load_use_cases(write(tmp_path, text), shipped_rules())["a"].severity == {"TIM004": "error"}


def test_a_use_case_severity_escalates_a_warning_end_to_end(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    base = f"[analysis]\n{HEAD.replace('Replay', 'Analysis')}[analysis.review]\nrules = ['MET001']\n"
    plain = linter.lint_trace(path, use_cases=load_use_cases(write(tmp_path, base), shipped_rules()))
    assert plain.status("analysis")[0] == "REVIEW"
    strict = base.replace("[analysis.review]", "[analysis.suitable]") + "[analysis.severity]\nMET001 = 'error'\n"
    result = linter.lint_trace(path, use_cases=load_use_cases(write(tmp_path, strict), shipped_rules()))
    assert result.status("analysis")[0] == "NOT SUITABLE"
    assert result.causes("analysis") == ["MET001"]


def test_a_use_case_severity_keeps_an_info_rule_in_play(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    text = f"[a]\n{HEAD}[a.suitable]\nrules = ['MET013']\n[a.severity]\nMET013 = 'error'\n"
    result = linter.lint_trace(path, use_cases=load_use_cases(write(tmp_path, text), shipped_rules()))
    assert result.status("a")[0] == "NOT SUITABLE"


def test_a_valid_file_loads_in_file_order(tmp_path) -> None:
    other = HEAD.replace("SUI001", "SUI002").replace("Replay", "Other")
    text = f"[b]\n{HEAD}\n[b.suitable]\nrules = ['DAG001']\n\n[a]\n{other}"
    use_cases = load_use_cases(write(tmp_path, text), shipped_rules())
    assert list(use_cases) == ["b", "a"]
    assert use_cases["b"].suitable == {"DAG001"} and use_cases["a"].review == frozenset()


@pytest.mark.parametrize(
    ("body", "text"),
    [
        ("", "defines no use case"),
        ("[r\n", "malformed"),
        (f"[r]\n{HEAD}toaster = 1\n", "unknown key toaster"),
        (f"[r]\n{HEAD.replace('SUI001', 'X1')}", "bad ID"),
        ('[r]\nid = "SUI001"\nname = "R"\n', "description must be"),
        (f"[r]\n{HEAD}[r.suitable]\nrules = ['NOPE01']\n", "unknown rule ID NOPE01"),
        (f"[r]\n{HEAD}[r.suitable]\nrules = ['DAG001', 'DAG001']\n", "listed twice"),
        (
            f"[r]\n{HEAD}[r.suitable]\nrules = ['DAG001']\n[r.review]\nrules = ['DAG001']\n",
            "in both suitable and review",
        ),
        (f"[r]\n{HEAD}[r.suitable]\nrules = 'DAG001'\n", "list of rule IDs"),
        (f"[r]\n{HEAD}[r.suitable]\nimpact = 1\n", "one key"),
        (f"[r]\n{HEAD}[r.severity]\nNOPE01 = 'error'\n", "unknown rule ID NOPE01"),
        (f"[r]\n{HEAD}[r.severity]\nDAG001 = 'loud'\n", "not in"),
        (f"[r]\n{HEAD}[r.severity]\nDAG001 = 'fatal'\n", "not in"),
        (f"[r]\n{HEAD}[r.severity]\nMET009 = 'info'\n", "required and cannot be re-graded"),
        (f"[r]\n{HEAD}[s]\n{HEAD.replace('Replay', 'S')}", "id 'SUI001' is used twice"),
        (f"[r]\n{HEAD}[s]\n{HEAD.replace('SUI001', 'SUI002')}", "name 'Replay' is used twice"),
    ],
)
def test_a_bad_file_is_rejected(tmp_path, body, text) -> None:
    with pytest.raises(RuleConfigError, match=text):
        load_use_cases(write(tmp_path, body), shipped_rules())


def test_a_missing_file_is_rejected(tmp_path) -> None:
    with pytest.raises(RuleConfigError, match="cannot read config file"):
        load_use_cases(tmp_path / "absent.toml", shipped_rules())


def test_the_shipped_file_is_beside_the_code() -> None:
    assert LINTER_FILE.is_file()


def test_a_custom_file_changes_the_verdict(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    assert linter.lint_trace(path).status("replay")[0] != "READY"
    quiet = write(tmp_path, f"[replay]\n{HEAD}")
    result = linter.lint_trace(path, use_cases=load_use_cases(quiet, shipped_rules()))
    assert list(result.use_cases) == ["replay"]
    assert result.status("replay") == ("READY", [])


def test_the_cli_reads_a_use_case_file(tmp_path, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    quiet = write(tmp_path, f"[replay]\n{HEAD}")
    cli.main([str(trace), "--config", str(quiet), "--cli-color", "never"])
    out = capsys.readouterr().out
    assert "SUI001" in out and "SUI002" not in out


def test_the_cli_rejects_a_bad_use_case_file(tmp_path, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1)])
    assert cli.main([str(trace), "--config", str(write(tmp_path, "[r\n"))]) == 2
    assert "malformed" in capsys.readouterr().err


def test_a_rule_no_use_case_reads_can_only_stop_the_scan_or_inform() -> None:
    read = set()
    for use_case in shipped_use_cases().values():
        read |= use_case.suitable | use_case.review | set(use_case.severity)
    unread = {r.id: r.severity for rule_id, r in shipped_rules().items() if rule_id not in read}
    assert {s for s in unread.values()} <= {"fatal", "info", "pass"}, unread
