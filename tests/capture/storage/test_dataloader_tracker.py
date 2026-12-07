# Copyright (c) 2026 Keysight Technologies, Inc.

import base64
import contextlib
import json

import torch
from chakra.src.capture.storage._state import get_batch_id
from chakra.src.capture.storage.dataloader_tracker import (
    install_dataloader_tracker,
    uninstall_dataloader_tracker,
)
from torch.utils.data import DataLoader, Dataset, DistributedSampler


class _Toy(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, idx):
        return torch.tensor([idx])


def test_batch_id_increments_across_iterations():
    install_dataloader_tracker()
    try:
        seen_inside = []

        class _Spy(Dataset):
            def __len__(self):
                return 8

            def __getitem__(self, idx):
                seen_inside.append((idx, get_batch_id()))
                return torch.tensor([idx])

        loader = DataLoader(_Spy(), batch_size=4, num_workers=0)
        for _ in loader:
            pass
    finally:
        uninstall_dataloader_tracker()
    # We expect batch_id to have been 0 for first 4 items, 1 for next 4.
    batch_ids = [b for _, b in seen_inside]
    assert batch_ids == [0, 0, 0, 0, 1, 1, 1, 1], seen_inside


def test_install_uninstall_idempotent():
    install_dataloader_tracker()
    install_dataloader_tracker()
    uninstall_dataloader_tracker()
    uninstall_dataloader_tracker()


class _RecipeDataset(Dataset):
    """A dataset exposing replay_kwargs, so recipe_json builds a full recipe.
    Not wrapped via wrap_dataset here: this test exercises the iterator emit
    sequence, not the getitem/marker path (covered by test_dataset_wrapper)."""

    def __len__(self):
        return 16

    def __getitem__(self, idx):
        return torch.tensor([idx])

    @property
    def replay_kwargs(self):
        return {"root": "/x", "max_samples": 0}


def test_emits_recipe_iter_consume_sequence(monkeypatch):
    import chakra.src.capture.storage.dataloader_tracker as dt

    calls = []
    monkeypatch.setattr(dt, "emit_batch", lambda **fields: calls.append(fields))

    install_dataloader_tracker()
    try:
        dataset = _RecipeDataset()
        # num_replicas/rank explicit -> no process group needed. drop_last over
        # 16 samples / 2 replicas = 8 per rank; batch_size 4 -> 2 batches/epoch.
        sampler = DistributedSampler(dataset, num_replicas=2, rank=0, shuffle=False, drop_last=True, seed=0)
        loader = DataLoader(dataset, batch_size=4, sampler=sampler, num_workers=0)
        for epoch in (0, 1):
            sampler.set_epoch(epoch)
            for _ in loader:
                pass
    finally:
        uninstall_dataloader_tracker()

    # Project each emit to (dl_kind, epoch-or-seq). consume seq is the GLOBAL batch
    # index -- cumulative across epochs on the loader -- so epoch 1's consumes
    # continue 2,3 rather than resetting to 0,1 (matches batch_produce +
    # chakra_from_trace, and lets the merge pair consume[K] with produce[K]).
    sequence = [(c.get("dl_kind"), c.get("epoch", c.get("seq"))) for c in calls]
    assert sequence == [
        ("recipe", None),
        ("iter", 0),
        ("consume", 0),
        ("consume", 1),
        ("iter", 1),
        ("consume", 2),
        ("consume", 3),
    ]

    # Recipe emitted exactly once, carrying a full 11-key JSON (base64-encoded).
    recipes = [c for c in calls if c["dl_kind"] == "recipe"]
    assert len(recipes) == 1
    recipe = json.loads(base64.b64decode(recipes[0]["recipe_b64"]).decode())
    assert recipe["dataset_type"] == "_RecipeDataset"
    assert recipe["world_size"] == 2
    assert set(recipe) == {
        "batch_size",
        "num_workers",
        "prefetch_factor",
        "dataset_type",
        "pin_memory",
        "world_size",
        "sampler_type",
        "sampler_shuffle",
        "sampler_seed",
        "sampler_drop_last",
        "dataset_kwargs",
    }


def test_install_swaps_worker_loop():
    """install_dataloader_tracker must replace torch.utils.data._utils.worker
    ._worker_loop with the patched wrapper. Workers exit via os._exit()
    which skips Python atexit, so this monkey-patch is the only reliable
    finalization hook."""
    import torch.utils.data._utils.worker as _w
    from chakra.src.capture.storage import dataloader_tracker

    orig = _w._worker_loop
    install_dataloader_tracker()
    try:
        assert _w._worker_loop is dataloader_tracker._patched_worker_loop, "install did not swap _worker_loop"
    finally:
        uninstall_dataloader_tracker()
    assert _w._worker_loop is orig, "uninstall did not restore _worker_loop"


def test_patched_worker_loop_calls_finalizers_in_order(monkeypatch):
    """The patched worker_loop's finally block runs:
      1. prof.stop_trace() (kineto finalize)
      2. prof.export_chrome_trace(device_path)
      3. _disable_execution_trace_observer
      4. _remove_execution_trace_observer
    even if the inner _worker_loop raises.
    """
    from unittest.mock import MagicMock

    from chakra.src.capture.storage import dataloader_tracker

    fake_prof = MagicMock()
    fake_orig_loop = MagicMock()

    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._WORKER_PROFILE", fake_prof, raising=False)
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._WORKER_DEVICE_PATH", "/tmp/dev_w0.json", raising=False
    )
    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._ORIG_WORKER_LOOP", fake_orig_loop)

    disable_calls: list = []
    remove_calls: list = []
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._disable_execution_trace_observer",
        lambda: disable_calls.append(True),
    )
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._remove_execution_trace_observer",
        lambda: remove_calls.append(True),
    )

    dataloader_tracker._patched_worker_loop("arg1", kw="kw1")

    fake_orig_loop.assert_called_once_with("arg1", kw="kw1")
    fake_prof.stop_trace.assert_called_once()
    fake_prof.export_chrome_trace.assert_called_once_with("/tmp/dev_w0.json")
    assert len(disable_calls) == 1
    assert len(remove_calls) == 1


def test_patched_worker_loop_finalizers_run_even_on_exception(monkeypatch):
    """If the original _worker_loop raises, finalizers must still run."""
    from unittest.mock import MagicMock

    from chakra.src.capture.storage import dataloader_tracker

    fake_prof = MagicMock()

    def _raising_loop(*a, **_kw):
        raise RuntimeError("simulated")

    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._WORKER_PROFILE", fake_prof, raising=False)
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._WORKER_DEVICE_PATH", "/tmp/dev_w0.json", raising=False
    )
    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._ORIG_WORKER_LOOP", _raising_loop)

    disable_calls: list = []
    remove_calls: list = []
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._disable_execution_trace_observer",
        lambda: disable_calls.append(True),
    )
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._remove_execution_trace_observer",
        lambda: remove_calls.append(True),
    )

    with contextlib.suppress(RuntimeError):
        dataloader_tracker._patched_worker_loop()

    fake_prof.stop_trace.assert_called_once()
    assert len(disable_calls) == 1
    assert len(remove_calls) == 1


def test_patched_worker_loop_no_op_when_no_profile(monkeypatch):
    """If _WORKER_PROFILE is None (no worker_init_fn fired), the whole
    finalize path — stop_trace, chrome-trace export, and disable — is
    skipped: this worker armed no observer, so there is nothing to clear."""
    from chakra.src.capture.storage import dataloader_tracker

    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._WORKER_PROFILE", None, raising=False)
    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._WORKER_DEVICE_PATH", None, raising=False)
    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._ORIG_WORKER_LOOP", lambda *a, **_kw: None)

    disable_calls: list = []
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._disable_execution_trace_observer",
        lambda: disable_calls.append(True),
    )
    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._remove_execution_trace_observer", lambda: None)

    dataloader_tracker._patched_worker_loop()
    assert len(disable_calls) == 0  # nothing armed -> nothing disabled


def test_the_wrapped_iterator_is_its_own_iterator():
    install_dataloader_tracker()
    try:
        iterator = iter(DataLoader(_Toy(), batch_size=4, num_workers=0))
        assert iter(iterator) is iterator
        assert [batch.flatten().tolist() for batch in iterator] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    finally:
        uninstall_dataloader_tracker()


def test_the_worker_loop_finishes_the_other_steps_when_stop_trace_and_export_fail(monkeypatch):
    from unittest.mock import MagicMock

    from chakra.src.capture.storage import dataloader_tracker

    fake_prof = MagicMock()
    fake_prof.stop_trace.side_effect = RuntimeError("stop failed")
    fake_prof.export_chrome_trace.side_effect = RuntimeError("export failed")
    calls: list[str] = []
    monkeypatch.setattr(dataloader_tracker, "_WORKER_PROFILE", fake_prof)
    monkeypatch.setattr(dataloader_tracker, "_WORKER_DEVICE_PATH", "device.json")
    monkeypatch.setattr(dataloader_tracker, "_ORIG_WORKER_LOOP", lambda *a, **_kw: "ret")
    monkeypatch.setattr(dataloader_tracker, "_disable_execution_trace_observer", lambda: calls.append("disable"))
    monkeypatch.setattr(dataloader_tracker, "_remove_execution_trace_observer", lambda: calls.append("remove"))

    assert dataloader_tracker._patched_worker_loop() == "ret"

    fake_prof.stop_trace.assert_called_once_with()
    fake_prof.export_chrome_trace.assert_called_once_with("device.json")
    assert calls == ["disable", "remove"]


def test_the_worker_loop_removes_the_observer_when_disable_fails(monkeypatch):
    from unittest.mock import MagicMock

    from chakra.src.capture.storage import dataloader_tracker

    calls: list[str] = []

    def _fail():
        raise RuntimeError("disable failed")

    monkeypatch.setattr(dataloader_tracker, "_WORKER_PROFILE", MagicMock())
    monkeypatch.setattr(dataloader_tracker, "_WORKER_DEVICE_PATH", None)
    monkeypatch.setattr(dataloader_tracker, "_ORIG_WORKER_LOOP", lambda *a, **_kw: "ret")
    monkeypatch.setattr(dataloader_tracker, "_disable_execution_trace_observer", _fail)
    monkeypatch.setattr(dataloader_tracker, "_remove_execution_trace_observer", lambda: calls.append("remove"))

    assert dataloader_tracker._patched_worker_loop() == "ret"
    assert calls == ["remove"]
