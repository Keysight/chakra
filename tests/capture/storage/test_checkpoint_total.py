# Copyright (c) 2026 Keysight Technologies, Inc.

"""Tests for chakra.src.capture.storage.checkpoint_total -- one checkpoint node per save."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chakra.src.capture.storage import trace_merge
from chakra.src.capture.storage.checkpoint_total import fold_checkpoint_totals

_PROC_NAME = "[pytorch|profiler|execution_trace|process]"
_THREAD_NAME = "[pytorch|profiler|execution_trace|thread]"

DCP_REGION = "checkpoint|uri=file:///ck/step10|func=dcp.save|checkpoint_id=dcp_save:0|op_id=700"
DCP_MARKER = "checkpoint|uri=file:///ck/step10|func=dcp.save|checkpoint_id=dcp_save:0|total_bytes=4096"
DCP_FOLDED = DCP_REGION + "|total_bytes=4096"
# torch_save_patch emits its marker's fields in a different order than its region's.
TORCH_REGION = "checkpoint|uri=file:///ck/m.pt|func=torch.save|checkpoint_id=torch_save:0|op_id=5"
TORCH_MARKER = "checkpoint|uri=file:///ck/m.pt|func=torch.save|total_bytes=-1|checkpoint_id=torch_save:0"
TORCH_FOLDED = TORCH_REGION + "|total_bytes=-1"
TORCH_WRITE = (
    "storage_op|storage_level=fs|fs_op=write|func=torch.save|pathname=file:///ck/m.pt|"
    "sync=True|checkpoint_id=torch_save:0"
)


def _node(node_id: int, name: str, ctrl: int) -> dict:
    return {"id": node_id, "name": name, "ctrl_deps": ctrl, "inputs": {}, "outputs": {}, "attrs": []}


def _roots() -> list[dict]:
    return [_node(1, _PROC_NAME, -1), _node(2, _THREAD_NAME, 1)]


def test_merge_leaves_one_node_per_save_carrying_total_bytes(tmp_path):
    nodes = _roots() + [
        _node(3, DCP_REGION, 2),
        _node(4, "aten::clone", 3),
        _node(5, DCP_MARKER, 2),
        _node(6, TORCH_REGION, 2),
        _node(7, TORCH_WRITE, 6),
        _node(8, TORCH_MARKER, 2),
    ]
    (tmp_path / "host_rank0.json").write_text(json.dumps({"schema": "1.1.1-chakra.0.0.4", "nodes": nodes}))

    merged = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())

    by_id = {node["id"]: node for node in merged["nodes"]}
    assert sorted(by_id) == [1, 2, 3, 4, 6, 7]
    assert by_id[3]["name"] == DCP_FOLDED
    assert by_id[6]["name"] == TORCH_FOLDED
    assert (by_id[4]["ctrl_deps"], by_id[7]["ctrl_deps"]) == (3, 6)


def test_the_marker_of_a_save_that_began_before_the_profiler_is_dropped_with_a_warning():
    """The profiler started during the dcp save: the trace has its total_bytes marker and not its region."""
    nodes = _roots() + [_node(3, DCP_MARKER, 2), _node(4, TORCH_REGION, 2), _node(5, TORCH_MARKER, 2)]

    with pytest.warns(UserWarning, match=r"markers without a region \['dcp_save:0'\]"):
        assert fold_checkpoint_totals(nodes) == 1

    assert [node["name"] for node in nodes] == [_PROC_NAME, _THREAD_NAME, TORCH_FOLDED]


def test_a_region_whose_save_ended_after_the_profiler_keeps_no_total_bytes_with_a_warning():
    nodes = _roots() + [_node(3, DCP_REGION, 2)]

    with pytest.warns(UserWarning, match=r"regions without a marker \['dcp_save:0'\]"):
        assert fold_checkpoint_totals(nodes) == 0

    assert [node["name"] for node in nodes] == [_PROC_NAME, _THREAD_NAME, DCP_REGION]


@pytest.mark.parametrize(
    "extra, match",
    [
        (
            [_node(3, DCP_REGION, 2), _node(4, DCP_MARKER, 2), _node(5, DCP_MARKER, 2)],
            "'dcp_save:0' has two total_bytes markers: nodes 4 and 5",
        ),
        (
            [
                _node(3, DCP_REGION, 2),
                _node(4, DCP_REGION.replace("op_id=700", "op_id=701"), 2),
                _node(5, DCP_MARKER, 2),
            ],
            "'dcp_save:0' has two regions: nodes 3 and 4",
        ),
        (
            [_node(3, DCP_REGION, 2), _node(4, DCP_MARKER, 2), _node(5, "aten::clone", 4)],
            "node 5 is a ctrl child of total_bytes marker 4",
        ),
        (
            [_node(3, DCP_REGION, 2), _node(4, DCP_MARKER.replace("step10", "step20"), 2)],
            r"marker 4 disagrees with its region 3 on \['uri'\]",
        ),
        ([_node(3, DCP_FOLDED, 2)], "node 3 is neither a region"),
    ],
    ids=[
        "two-markers",
        "two-regions",
        "marker-with-child",
        "field-mismatch",
        "already-folded",
    ],
)
def test_a_save_that_does_not_pair_one_region_with_one_marker_is_refused(extra, match):
    with pytest.raises(ValueError, match=match):
        fold_checkpoint_totals(_roots() + extra)


def test_a_checkpoint_name_of_the_workload_without_a_checkpoint_id_stays_as_it_is(tmp_path, recwarn):
    """Every capture record has a checkpoint_id. A workload can label its own step with record_function."""
    labels = ["checkpoint|step=1", "checkpoint|uri=file:///ck|func=dcp.save|op_id=1", "checkpoint|total_bytes=9"]
    nodes = _roots() + [_node(3 + i, label, 2) for i, label in enumerate(labels)]
    nodes += [_node(6, DCP_REGION, 3), _node(7, DCP_MARKER, 2)]
    (tmp_path / "host_rank0.json").write_text(json.dumps({"schema": "1.1.1-chakra.0.0.4", "nodes": nodes}))

    merged = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())

    assert [node["name"] for node in merged["nodes"]] == [_PROC_NAME, _THREAD_NAME, *labels, DCP_FOLDED]
    assert not [w for w in recwarn.list if "do not pair up by checkpoint_id" in str(w.message)]
