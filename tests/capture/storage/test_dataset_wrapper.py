# Copyright (c) 2026 Keysight Technologies, Inc.

import torch
from chakra.src.capture.storage.dataset_wrapper import wrap_dataset
from torch.utils.data import Dataset


class _Toy(Dataset):
    def __init__(self):
        self.calls = 0

    def __len__(self):
        return 10

    def __getitem__(self, idx):
        self.calls += 1
        return torch.tensor([idx])


def _captured_record_function_names(monkeypatch):
    captured = []

    class _RFCtx:
        def __init__(self, name):
            captured.append(name)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(
        "chakra.src.capture.storage._emit.record_function",
        lambda name: _RFCtx(name),
    )
    return captured


def test_wrap_emits_canonical_getitem_region(monkeypatch):
    captured = _captured_record_function_names(monkeypatch)
    ds = wrap_dataset(_Toy())
    out = ds[3]
    assert int(out.item()) == 3
    # Canonical getitem marker: dl_kind=getitem + the sample idx (worker_id lives
    # on the enclosing batch_produce, not the getitem).
    assert any("batch|dl_kind=getitem" in n for n in captured), captured
    assert any("idx=3" in n for n in captured), captured
    # func attr names the user dataset's __getitem__ method qualified with
    # the inner Dataset class.
    assert any("func=_Toy.__getitem__" in n for n in captured), captured


def test_wrap_passes_through_len(monkeypatch):
    ds = wrap_dataset(_Toy())
    assert len(ds) == 10


def test_wrap_sets_thread_local_dataset_idx_during_call(monkeypatch):
    from chakra.src.capture.storage._state import get_dataset_idx

    seen: list = []

    class _Probe(Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            seen.append(get_dataset_idx())
            return idx

    ds = wrap_dataset(_Probe())
    ds[7]
    assert seen == [7]
