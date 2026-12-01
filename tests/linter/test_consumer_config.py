"""The consumer file: loading, validation and the grading it drives."""

from pathlib import Path

import pytest
from chakra.src.linter import linter
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.consumer_config import CONSUMERS_FILE, Consumer, load_consumers, shipped_consumers
from chakra.src.linter.rule_config import RuleConfigError
from families import node, write_trace

HEAD = 'id = "SUI001"\nname = "Replay"\ndescription = "Replay text."\n'


def write(tmp_path: Path, text: str) -> Path:
    """Write a consumer file and return its path."""
    path = tmp_path / "consumers.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_shipped_file_lists_only_known_rules_once_per_consumer() -> None:
    for consumer in shipped_consumers().values():
        assert not consumer.suitable & consumer.review, consumer.key
        assert (consumer.suitable | consumer.review) <= set(shipped_rules()), consumer.key


def test_impact_follows_section_and_severity() -> None:
    consumer = Consumer("c", "SUI009", "C", "text", frozenset({"DAG001"}), frozenset({"MET001"}))
    assert consumer.impact("DAG001", "error") == "NOT SUITABLE"
    assert consumer.impact("DAG001", "warning") == "REVIEW"
    assert consumer.impact("MET001", "error") == "REVIEW"
    assert consumer.impact("MET001", "warning") == "REVIEW"
    assert consumer.impact("COM001", "error") == "READY"  # unlisted rule is ignored


def test_a_valid_file_loads_in_file_order(tmp_path) -> None:
    other = HEAD.replace("SUI001", "SUI002").replace("Replay", "Other")
    text = f"[b]\n{HEAD}\n[b.suitable]\nrules = ['DAG001']\n\n[a]\n{other}"
    consumers = load_consumers(write(tmp_path, text), shipped_rules())
    assert list(consumers) == ["b", "a"]
    assert consumers["b"].suitable == {"DAG001"} and consumers["a"].review == frozenset()


@pytest.mark.parametrize(
    ("body", "text"),
    [
        ("", "defines no consumer"),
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
        (f"[r]\n{HEAD}[s]\n{HEAD.replace('Replay', 'S')}", "id 'SUI001' is used twice"),
        (f"[r]\n{HEAD}[s]\n{HEAD.replace('SUI001', 'SUI002')}", "name 'Replay' is used twice"),
    ],
)
def test_a_bad_file_is_rejected(tmp_path, body, text) -> None:
    with pytest.raises(RuleConfigError, match=text):
        load_consumers(write(tmp_path, body), shipped_rules())


def test_a_missing_file_is_rejected(tmp_path) -> None:
    with pytest.raises(RuleConfigError, match="cannot read consumer file"):
        load_consumers(tmp_path / "absent.toml", shipped_rules())


def test_the_shipped_file_is_beside_the_code() -> None:
    assert CONSUMERS_FILE.is_file()


def test_a_custom_file_changes_the_verdict(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    assert linter.lint_trace(path).status("replay")[0] != "READY"
    quiet = write(tmp_path, f"[replay]\n{HEAD}")
    result = linter.lint_trace(path, consumers=load_consumers(quiet, shipped_rules()))
    assert list(result.consumers) == ["replay"]
    assert result.status("replay") == ("READY", [])


def test_the_cli_reads_a_consumer_file(tmp_path, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    quiet = write(tmp_path, f"[replay]\n{HEAD}")
    linter.main([str(trace), "--consumers", str(quiet), "--cli-color", "never"])
    out = capsys.readouterr().out
    assert "SUI001" in out and "SUI002" not in out


def test_the_cli_rejects_a_bad_consumer_file(tmp_path, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1)])
    assert linter.main([str(trace), "--consumers", str(write(tmp_path, "[r\n"))]) == 2
    assert "malformed" in capsys.readouterr().err
