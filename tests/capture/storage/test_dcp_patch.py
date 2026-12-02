# Copyright (c) 2026 Keysight Technologies, Inc.

"""torch.distributed.checkpoint capture: one region per save, real fs detail under it.

Exercises the three things a DCP save needs from the overlay that a torch.save
does not: interception of the pathlib open DCP uses for its shard stream,
suppression of the per-write-item torch.save bracketing, and an fsync marker
emitted from outside any dataset region.
"""

import os
import sys

import pytest
import torch
import torch.distributed.checkpoint as dcp
from chakra.src.capture.storage._patterns import parse
from chakra.src.capture.storage.enable import disable_storage_capture, enable_storage_capture


@pytest.fixture
def captured(monkeypatch, capture_record_function):
    """record_function names emitted during the test, in order, as merged."""
    return capture_record_function(monkeypatch)


@pytest.fixture
def saved(captured, tmp_path):
    """One single-process dcp.save of a two-tensor state dict, captured.

    no_dist keeps it off a process group; the write path under test is the same
    one every rank runs.
    """
    checkpoint_dir = tmp_path / "checkpoint"
    enable_storage_capture(checkpoint_root=checkpoint_dir.as_posix())
    try:
        state_dict = {"w": torch.ones(1024, 128), "b": torch.zeros(4096)}
        dcp.save(state_dict, checkpoint_id=checkpoint_dir.as_posix(), no_dist=True)
    finally:
        disable_storage_capture()
    return captured, checkpoint_dir


def _of_kind(names, kind, **match):
    out = []
    for name in names:
        parsed = parse(name)
        if parsed is None or parsed[0] != kind:
            continue
        if all(parsed[1].get(k) == v for k, v in match.items()):
            out.append(parsed[1])
    return out


def test_one_checkpoint_region_per_save(saved):
    """The per-write-item torch.save calls must not each open a region.

    DCP calls torch.save once per tensor; without the in_checkpoint() guard this
    would be one region per tensor plus one per save.
    """
    names, _ = saved
    regions = [n for n in names if n.startswith("checkpoint|") and "op_id=" in n]
    assert len(regions) == 1, regions
    assert "func=dcp.save" in regions[0], regions[0]
    assert not _of_kind(names, "checkpoint", func="torch.save"), names


def test_shard_writes_captured_with_sizes(saved):
    """DCP opens its shard through pathlib, so the fs hook only sees these
    writes if io.open is patched alongside builtins.open."""
    names, checkpoint_dir = saved
    writes = _of_kind(names, "storage_op", storage_level="fs", fs_op="write")
    assert writes, names
    # The state dict is 1024*128 + 4096 fp32 elements; the payload writes alone
    # must account for it, so a hook that caught only the zip headers fails here.
    assert sum(int(w["size_bytes"]) for w in writes) >= (1024 * 128 + 4096) * 4
    # The shard carries the tensors; the coordinator's .metadata is written
    # through the same stream path and is captured with it.
    assert all(w["pathname"].startswith(f"file://{checkpoint_dir}/") for w in writes), writes
    assert any(w["pathname"].endswith(".distcp") for w in writes), writes


# The fd hooks read the path of an fd from /proc/self/fd, which only Linux has.
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the fd hooks need /proc/self/fd (Linux)")
def test_shard_open_and_fsync_captured(saved):
    """fsync is issued from the training loop, outside any dataset region: it is
    emitted only because the fd hooks gate on the resolved path."""
    names, _ = saved
    assert _of_kind(names, "storage_op", storage_level="fs", fs_op="open"), names
    assert _of_kind(names, "storage_op", storage_level="fs", fs_op="fsync"), names


def test_total_bytes_marker_matches_bytes_on_disk(saved):
    names, checkpoint_dir = saved
    markers = [f for f in _of_kind(names, "checkpoint", func="dcp.save") if "total_bytes" in f]
    assert len(markers) == 1, markers
    on_disk = sum(
        os.path.getsize(checkpoint_dir / name)
        for name in os.listdir(checkpoint_dir)
        if name.startswith("__0_") or name == ".metadata"
    )
    assert int(markers[0]["total_bytes"]) == on_disk


def test_checkpoint_id_ties_region_to_marker(saved):
    names, _ = saved
    ids = {f["checkpoint_id"] for f in _of_kind(names, "checkpoint", func="dcp.save")}
    assert len(ids) == 1, ids
