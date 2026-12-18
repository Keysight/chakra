# Copyright (c) 2026 Keysight Technologies, Inc.

"""make_worker_init_fn must stamp worker files with the live DDP rank.

A DataLoader built before ``init_process_group`` must not freeze rank 0 into the
callable: at worker start, prefer ``process_rank()`` (process group, then stored
rank, then ``RANK``) and use the construction-time value only as a fallback.
"""

from unittest.mock import MagicMock

import chakra.src.capture.storage.dataloader_tracker as dlt
import pytest
import torch.distributed as dist
from chakra.src.capture.storage import marks
from chakra.src.capture.storage._state import batch_position, set_rank, set_worker_capture_on
from chakra.src.capture.storage.enable import disable_storage_capture, enable_storage_capture


def test_captures_rank_from_process_rank(monkeypatch):
    monkeypatch.setattr(dlt, "process_rank", lambda: 1)
    fn = dlt.make_worker_init_fn("/tmp/x")
    assert fn._rank == 1


def test_falls_back_to_rank_env(monkeypatch):
    set_rank(None)
    monkeypatch.setenv("RANK", "3")
    assert not dist.is_initialized()
    fn = dlt.make_worker_init_fn("/tmp/x")
    assert fn._rank == 3


def test_defaults_to_zero(monkeypatch):
    set_rank(None)
    monkeypatch.delenv("RANK", raising=False)
    assert not dist.is_initialized()
    fn = dlt.make_worker_init_fn("/tmp/x")
    assert fn._rank == 0


@pytest.mark.parametrize("value", ["", " "])
def test_an_empty_rank_env_defaults_to_zero(monkeypatch, value):
    set_rank(None)
    monkeypatch.setenv("RANK", value)
    assert not dist.is_initialized()
    assert dlt.make_worker_init_fn("/tmp/x")._rank == 0


def test_none_output_dir_returns_none():
    assert dlt.make_worker_init_fn(None) is None


def test_worker_call_prefers_live_process_rank_over_frozen(monkeypatch, tmp_path):
    """DataLoader built before init_process_group must not keep host_rank0_* names."""
    monkeypatch.delenv("RANK", raising=False)
    set_rank(None)
    set_worker_capture_on(True)
    fake_et = MagicMock()
    fake_prof = MagicMock()
    fake_prof.__enter__ = MagicMock(return_value=fake_prof)
    fake_prof.__exit__ = MagicMock(return_value=False)
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker.ExecutionTraceObserver",
        lambda: fake_et,
    )
    monkeypatch.setattr("torch.profiler.profile", lambda *a, **_kw: fake_prof)

    fn = dlt.make_worker_init_fn(str(tmp_path))
    assert fn._rank == 0
    store = dist.HashStore()
    dist.init_process_group(backend="fake", store=store, rank=1, world_size=2)
    try:
        batch_position.loader = 0
        batch_position.iterator = 0
        fn(0)
        path = fake_et.register_callback.call_args[0][0]
        assert path.endswith("host_rank1_l0_i0_w0.json"), path
    finally:
        dlt._WORKER_PROFILE = None
        dlt._WORKER_DEVICE_PATH = None
        dist.destroy_process_group()
        set_worker_capture_on(False)


def test_process_rank_uses_dist_when_rank_env_unset(monkeypatch):
    """Programmatic init_process_group(rank=1) without RANK must not stamp worker files as rank 0."""
    monkeypatch.delenv("RANK", raising=False)
    set_rank(None)
    store = dist.HashStore()
    dist.init_process_group(backend="fake", store=store, rank=1, world_size=2)
    try:
        seen = []

        class L(marks.Listener):
            def on_scope(self, kind, fields):
                seen.append((kind, fields))

        listener = L()
        marks.subscribe(listener)
        try:
            enable_storage_capture()
            fn = dlt.make_worker_init_fn("/tmp/fake_out")
            assert dist.get_rank() == 1
            assert fn._rank == 1
            assert ("rank", {"rank": 1}) in seen
        finally:
            disable_storage_capture()
            marks.unsubscribe(listener)
    finally:
        dist.destroy_process_group()
