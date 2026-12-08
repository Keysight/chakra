# Copyright (c) 2026 Keysight Technologies, Inc.

"""Run the storage capture with real DataLoader worker processes.

Each test starts ``_capture_child.py`` in a child interpreter. The child runs one
scenario with 2 ``fork`` workers and prints what it saw as the last line of its output.
The test then reads the files that the child wrote.

A hang is a failure: the child gets a time limit and the test fails with the output.
"""

from __future__ import annotations

import json
import multiprocessing
import sys
from pathlib import Path
from typing import Any

import _capture_child
import pytest
from chakra.src.capture.storage._patterns import name_worker_id, parse
from chakra.src.capture.storage.trace_merge import MAIN_PROCESS_WORKER_ID

_CHILD = Path(__file__).with_name("_capture_child.py")
_TIMEOUT_SECONDS = 120
_NUM_ITEMS = 8
_NUM_BATCHES = 4
_MAIN_PROCESS = MAIN_PROCESS_WORKER_ID

pytestmark = pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason=f"the platform {sys.platform} has no fork start method, and the workers need it",
)


def _run_scenario(scenario: str, out: Path) -> dict[str, Any]:
    """Run one scenario in a child interpreter. Return what the child printed on its last line."""
    command = [sys.executable, str(_CHILD), scenario, str(out)]
    try:
        (done,) = _capture_child.run_children([command], timeout=_TIMEOUT_SECONDS)
    except _capture_child.ChildHang as hang:
        pytest.fail(f"scenario {scenario!r} hung\n{hang}")
    assert done.returncode == 0, f"scenario {scenario!r} exited with {done.returncode}\nstderr:\n{done.stderr}"
    return json.loads(done.stdout.strip().splitlines()[-1])


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _marks(nodes: list[dict], dl_kind: str) -> list[dict[str, str]]:
    """Return the fields of every ``batch|dl_kind=<dl_kind>`` marker, in node order."""
    return [fields for node in nodes if (fields := _mark_fields(node, dl_kind)) is not None]


def _mark_fields(node: dict, dl_kind: str) -> dict[str, str] | None:
    """Return the fields of the node when it is a ``batch|dl_kind=<dl_kind>`` marker, else None."""
    parsed = parse(node["name"])
    if parsed is not None and parsed[0] == "batch" and parsed[1].get("dl_kind") == dl_kind:
        return parsed[1]
    return None


def _process_ids(nodes: list[dict]) -> set[int]:
    """Return the worker_id of every process that has a node: from the name, or from the stamped attr."""
    ids = set()
    for node in nodes:
        named = name_worker_id(node)
        if named is not None:
            ids.add(named)
            continue
        ids.update(attr["value"] for attr in node["attrs"] if attr["name"] == "worker_id")
    return ids


def _worker_id(node: dict) -> int:
    """Return the worker_id of the process that ran the node: from its name, or from the stamped attr."""
    named = name_worker_id(node)
    if named is not None:
        return named
    (value,) = (attr["value"] for attr in node["attrs"] if attr["name"] == "worker_id")
    return value


def _storage_ops(nodes: list[dict]) -> list[tuple[dict, dict[str, str]]]:
    """Return every ``storage_op`` node with its parsed fields, in node order."""
    found = []
    for node in nodes:
        parsed = parse(node["name"])
        if parsed is not None and parsed[0] == "storage_op":
            found.append((node, parsed[1]))
    return found


def _assert_worker_files_parse(out: Path) -> None:
    for kind in ("host", "device"):
        for worker in (0, 1):
            _load(out / f"{kind}_rank0_w{worker}.json")


@pytest.mark.integration
def test_normal_run_merges_both_workers(tmp_path):
    seen = _run_scenario("normal", tmp_path)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert seen["merge_error"] is None
    assert seen["merged"] == ["host_rank0_merged.json"]
    assert sorted(seen["items"]) == list(range(_NUM_ITEMS))
    assert seen["batches"] == _NUM_BATCHES
    assert seen["files"] == [
        "device_rank0.json",
        "device_rank0_w0.json",
        "device_rank0_w1.json",
        "host_rank0.json",
        "host_rank0_merged.json",
        "host_rank0_w0.json",
        "host_rank0_w1.json",
    ]
    _assert_worker_files_parse(tmp_path)

    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    assert _process_ids(nodes) == {_MAIN_PROCESS, 0, 1}
    getitems = _marks(nodes, "getitem")
    assert sorted(int(m["idx"]) for m in getitems) == list(range(_NUM_ITEMS))
    # Round robin: batch K goes to worker K mod 2, and a batch has 2 items.
    assert {int(m["idx"]): int(m["worker_id"]) for m in getitems} == {idx: (idx // 2) % 2 for idx in range(_NUM_ITEMS)}
    assert [int(m["seq"]) for m in _marks(nodes, "consume")] == list(range(_NUM_BATCHES))
    assert sorted(int(m["seq"]) for m in _marks(nodes, "produce")) == list(range(_NUM_BATCHES))
    assert [int(m["epoch"]) for m in _marks(nodes, "iter")] == [0]
    assert len(_marks(nodes, "recipe")) == 1

    # Each item is read in its worker: one open, one read and one close of its file. Each worker
    # fetches each of its indexes once, and an item has one read call, so the counts are exact.
    ops = _storage_ops(nodes)
    assert len(ops) == 3 * _NUM_ITEMS
    for idx in range(_NUM_ITEMS):
        mine = [(node, fields) for node, fields in ops if fields["idx"] == str(idx)]
        assert [fields["fs_op"] for _, fields in mine] == ["open", "read", "close"]
        assert {_worker_id(node) for node, _ in mine} == {(idx // 2) % 2}
        assert {fields["pathname"].endswith(f"/data/{idx}.bin") for _, fields in mine} == {True}
        assert mine[1][1]["size_bytes"] == "16"

    # The merge takes the timestamp and the duration of each worker node from the kineto trace
    # of its worker. A storage op runs on the main thread of the worker, so kineto sees it.
    for node, _ in ops:
        assert node["ts"] > 0
        assert node["exclusive_dur"] > 0

    # Each consume mark depends on the last node under its produce: the same batch, in the worker
    # that made it. Its id is not below the id of the produce mark.
    produce_by_seq = {int(m["seq"]): node for node in nodes if (m := _mark_fields(node, "produce")) is not None}
    node_by_id = {node["id"]: node for node in nodes}
    for node in nodes:
        mark = _mark_fields(node, "consume")
        if mark is None:
            continue
        produce = produce_by_seq[int(mark["seq"])]
        dependency = node_by_id[node["inter_thread_dep"]]
        assert dependency["id"] >= produce["id"]
        assert _worker_id(dependency) == _worker_id(produce) == int(mark["seq"]) % 2


@pytest.mark.integration
def test_early_stop_keeps_the_worker_files_valid(tmp_path):
    seen = _run_scenario("early_stop", tmp_path)

    assert seen["error"] is None
    assert seen["batches"] == 1
    assert seen["items"] == [0, 1]
    assert seen["not_restored"] == []
    _assert_worker_files_parse(tmp_path)
    main_nodes = _load(tmp_path / "host_rank0.json")["nodes"]
    assert [int(m["seq"]) for m in _marks(main_nodes, "consume")] == [0]

    # This assert records the observed behaviour. The workers have fetched batches that main never
    # consumed, so the merge refuses the trace. This is a known limit of the product: the error
    # text of the merge names the case ("left early"). A product fix must change this test.
    assert seen["merged"] is None
    assert seen["merge_error"]["type"] == "ValueError"
    assert "batch produce and consume seqs do not match" in seen["merge_error"]["text"]
    assert not (tmp_path / "host_rank0_merged.json").exists()


@pytest.mark.integration
def test_persistent_workers_keep_one_set_of_files_over_two_epochs(tmp_path):
    seen = _run_scenario("persistent", tmp_path)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert seen["merge_error"] is None
    assert seen["merged"] == ["host_rank0_merged.json"]
    assert seen["batches"] == 2 * _NUM_BATCHES
    assert sorted(seen["items"]) == sorted(list(range(_NUM_ITEMS)) * 2)
    assert [name for name in seen["files"] if "_w" in name] == [
        "device_rank0_w0.json",
        "device_rank0_w1.json",
        "host_rank0_w0.json",
        "host_rank0_w1.json",
    ]
    _assert_worker_files_parse(tmp_path)

    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    assert _process_ids(nodes) == {_MAIN_PROCESS, 0, 1}
    getitems = _marks(nodes, "getitem")
    assert sorted(int(m["idx"]) for m in getitems) == sorted(list(range(_NUM_ITEMS)) * 2)
    assert [int(m["epoch"]) for m in _marks(nodes, "iter")] == [0, 1]
    assert [int(m["seq"]) for m in _marks(nodes, "consume")] == list(range(2 * _NUM_BATCHES))
    assert len(_marks(nodes, "recipe")) == 1


@pytest.mark.integration
def test_getitem_error_in_a_worker_reaches_main(tmp_path):
    seen = _run_scenario("getitem_error", tmp_path)

    assert seen["error"]["type"] == "ValueError"
    assert "chakra test error at index 5" in seen["error"]["text"]
    # Index 5 is in batch 2, and worker 0 fetches batch 2.
    assert "Caught ValueError in DataLoader worker process 0" in seen["error"]["text"]
    assert seen["items"] == [0, 1, 2, 3]
    assert seen["not_restored"] == []

    # These asserts record the observed behaviour. The worker that raised goes on and
    # finalizes its files, so every file parses. The merge refuses the trace, because
    # the workers fetched batches that main never consumed. This is a known limit of the
    # product: the error text of the merge names the case. A product fix must change this test.
    _assert_worker_files_parse(tmp_path)
    _load(tmp_path / "host_rank0.json")
    assert seen["merged"] is None
    assert seen["merge_error"]["type"] == "ValueError"
    assert "batch produce and consume seqs do not match" in seen["merge_error"]["text"]


@pytest.mark.integration
def test_worker_that_dies_raises_in_main_and_does_not_hang(tmp_path):
    seen = _run_scenario("worker_dies", tmp_path)

    assert seen["error"]["type"] == "RuntimeError"
    assert "exited unexpectedly" in seen["error"]["text"]
    # The child kills worker 0 only after main got batch 0 and is in the consume loop. So main
    # gets 1 or 2 batches before the error:
    #   1 batch: main sees the death of worker 0 before it reads batch 1 of worker 1.
    #   2 batches: main reads batch 1 first. Batch 2 is the batch of worker 0 that never comes,
    #     and batch 3 of worker 1 is held back, because the loader gives the batches in order.
    # Batch 0 always comes, so 0 batches cannot occur.
    assert seen["batches"] in (1, 2)
    assert seen["items"] == [0, 1, 2, 3][: 2 * seen["batches"]]
    assert seen["not_restored"] == []

    # These asserts record the observed behaviour. Index 5 is in batch 2, and worker 0 fetches
    # it, so worker 0 dies. Its host file has no closing brackets and does not parse, and it
    # wrote no device file. Worker 1 and main finish their files. The merge fails on the host
    # file of worker 0: one broken worker file stops the merge of the whole rank. This is the
    # observed behaviour.
    assert "device_rank0_w0.json" not in seen["files"]
    with pytest.raises(json.JSONDecodeError):
        _load(tmp_path / "host_rank0_w0.json")
    _load(tmp_path / "host_rank0_w1.json")
    _load(tmp_path / "device_rank0_w1.json")
    _load(tmp_path / "host_rank0.json")
    assert seen["merged"] is None
    assert seen["merge_error"]["type"] == "JSONDecodeError"


@pytest.mark.integration
def test_iterable_dataset_reaches_main_once_per_item_but_the_merge_fails(tmp_path):
    seen = _run_scenario("iterable", tmp_path)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert sorted(seen["items"]) == list(range(_NUM_ITEMS))
    assert seen["batches"] == _NUM_BATCHES
    _assert_worker_files_parse(tmp_path)
    _load(tmp_path / "host_rank0.json")

    # This assert records a KNOWN BUG of the product. With workers, an IterableDataset run can
    # never be merged, also when the run is clean. The last fetch of each worker ends with
    # StopIteration, and the fetch patch marks it as a produce. Main never consumes it, so the
    # merge refuses the trace (produce seqs 4 and 5). A product fix must change this test.
    assert seen["merged"] is None
    assert seen["merge_error"]["type"] == "ValueError"
    assert "2 produce seqs have no consume (first [4, 5])" in seen["merge_error"]["text"]


def test_child_symbol_list_equals_the_patched_symbols_fixture(patched_symbols):
    assert _capture_child._symbols().keys() == patched_symbols().keys()
