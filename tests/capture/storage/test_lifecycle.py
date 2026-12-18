# Copyright (c) 2026 Keysight Technologies, Inc.

"""Another tool wraps a hooked symbol while the capture is on, and unwraps it after the disable."""

from __future__ import annotations

import builtins
import io
import os

import pytest
import torch
import torch.autograd.profiler as autograd_profiler
import torch.distributed.checkpoint as dcp
import torch.utils.data._utils.fetch as fetch
import torch.utils.data._utils.worker as worker
from chakra.src.capture.storage.enable import disable_storage_capture, enable_storage_capture
from torch.distributed.checkpoint import state_dict_saver
from torch.utils.data import DataLoader, TensorDataset

_TARGETS = [
    (builtins, "open"),
    (io, "open"),
    (os, "open"),
    (os, "read"),
    (os, "write"),
    (os, "close"),
    (os, "fsync"),
    (os, "pread"),
    (os, "pwrite"),
    (torch, "save"),
    (torch, "load"),
    (dcp, "save"),
    (state_dict_saver, "save"),
    (DataLoader, "__iter__"),
    (worker, "_worker_loop"),
    (fetch._MapDatasetFetcher, "fetch"),
    (fetch._IterableDatasetFetcher, "fetch"),
]
if hasattr(os, "fdatasync"):
    _TARGETS.append((os, "fdatasync"))
if hasattr(autograd_profiler, "_run_on_profiler_start"):
    _TARGETS.append((autograd_profiler, "_run_on_profiler_start"))


@pytest.mark.parametrize(("owner", "name"), _TARGETS, ids=[f"{getattr(o, '__name__', o)}.{n}" for o, n in _TARGETS])
def test_a_later_wrapper_survives_the_disable_and_a_second_enable_does_not_wrap_the_hook_again(owner, name):
    original = getattr(owner, name)
    enable_storage_capture()
    try:
        hook = getattr(owner, name)
        assert hook is not original

        def tool_wrapper(*args, **kwargs):
            return hook(*args, **kwargs)

        setattr(owner, name, tool_wrapper)
        disable_storage_capture()
        assert getattr(owner, name) is tool_wrapper

        setattr(owner, name, hook)  # the tool unwraps: it puts back what it saw
        enable_storage_capture()
        assert getattr(owner, name) is hook
        disable_storage_capture()
        assert getattr(owner, name) is original
    finally:
        disable_storage_capture()
        if getattr(owner, name) is not original:
            setattr(owner, name, original)


def _capture_names(prof) -> list[str]:
    return [e.name for e in prof.events() if e.name.startswith(("checkpoint|", "storage_op|", "batch|"))]


def test_a_hook_that_a_wrapper_kept_in_place_records_nothing_while_disabled(tmp_path):
    real_save, real_iter = torch.save, DataLoader.__iter__
    enable_storage_capture()
    capture_save, capture_iter = torch.save, DataLoader.__iter__
    torch.save = lambda *a, **k: capture_save(*a, **k)
    DataLoader.__iter__ = lambda self: capture_iter(self)
    try:
        disable_storage_capture()
        # The tool unwraps after the disable: the capture hooks are back, and the capture is off.
        torch.save, DataLoader.__iter__ = capture_save, capture_iter
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            torch.save({"a": 1}, tmp_path / "a.pt")
            assert sum(1 for _ in DataLoader(TensorDataset(torch.arange(4)), batch_size=2)) == 2
        assert _capture_names(prof) == []

        enable_storage_capture()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            torch.save({"a": 1}, tmp_path / "b.pt")
            assert sum(1 for _ in DataLoader(TensorDataset(torch.arange(4)), batch_size=2)) == 2
        names = _capture_names(prof)
        assert any(n.startswith("checkpoint|") for n in names)
        assert any(n.startswith("batch|dl_kind=consume") for n in names)
        disable_storage_capture()
        assert (torch.save, DataLoader.__iter__) == (real_save, real_iter)
    finally:
        disable_storage_capture()
        torch.save, DataLoader.__iter__ = real_save, real_iter
