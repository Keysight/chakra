"""The exit code gate: only NOT SUITABLE for the chosen use case returns 1."""

from pathlib import Path

import pytest
from chakra.src.linter import cli
from families import node, write_trace

HEAD = 'id = "SUI001"\nname = "Gate"\ndescription = "Gate text."\n'


def use_case(tmp_path: Path, section: str) -> str:
    """Write a use case that lists MET001 under `section`; return its path."""
    path = tmp_path / "gate.toml"
    listing = f"[{section}]\nrules = ['MET001']\n" if section else ""
    path.write_text(HEAD + listing, encoding="utf-8")
    return str(path)


def run(tmp_path: Path, *extra: str) -> int:
    """Lint a trace that lacks the Chakra version (MET001, a warning)."""
    trace = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    return cli.main([str(trace), "--cli-color", "never", *extra])


def test_a_ready_verdict_returns_0(tmp_path) -> None:
    assert run(tmp_path, "--use-case", use_case(tmp_path, "")) == 0


def test_a_review_verdict_returns_0(tmp_path) -> None:
    assert run(tmp_path, "--use-case", use_case(tmp_path, "review")) == 0


def test_a_warning_on_a_suitable_rule_is_review_and_returns_0(tmp_path) -> None:
    assert run(tmp_path, "--use-case", use_case(tmp_path, "suitable")) == 0


def test_a_not_suitable_verdict_returns_1(tmp_path) -> None:
    path = use_case(tmp_path, "suitable")
    assert run(tmp_path, "--use-case", path, "--set", "MET001.severity=error") == 1


def test_an_error_finding_the_use_case_ignores_returns_0(tmp_path) -> None:
    path = use_case(tmp_path, "")
    assert run(tmp_path, "--use-case", path, "--set", "MET001.severity=error") == 0


def test_the_worst_trace_decides(tmp_path) -> None:
    path = use_case(tmp_path, "suitable")
    good = write_trace(tmp_path / "good.et", [node(1)])
    bad = write_trace(tmp_path / "bad.et", [])
    argv = [str(good), str(bad), "--use-case", path, "--cli-color", "never"]
    assert cli.main(argv) == cli.main([str(bad), "--use-case", path, "--cli-color", "never"])


def test_no_use_case_returns_2(tmp_path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        run(tmp_path)
    assert exc.value.code == 2
    assert "--use-case" in capsys.readouterr().err


def test_an_unknown_use_case_returns_2(tmp_path, capsys) -> None:
    assert run(tmp_path, "--use-case", "nope") == 2
    assert "unknown use case" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--list-rules", "--list-use-cases"])
def test_the_listings_need_no_use_case(flag) -> None:
    assert cli.main([flag]) == 0
