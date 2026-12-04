# Copyright (c) 2026 Keysight Technologies, Inc.

"""_patched_worker_loop must only finalize a worker's OWN ETObserver.

When a framework builds its own DataLoader with num_workers>0 and does NOT
install our worker_init_fn (e.g. NeMo/Megatron), the forked workers inherit
the main process's ETObserver. If the worker-loop wrapper then calls the
ET-observer C primitives, it dumps that inherited observer into the main
process's host JSON — appending a second partial trace after the main
process's own dump, which fails to parse with "Extra data". So the
finalize is gated on the worker having registered its own profile.
"""

import chakra.src.capture.storage.dataloader_tracker as dlt


def _wire(monkeypatch):
    calls = []
    monkeypatch.setattr(dlt, "_disable_execution_trace_observer", lambda: calls.append("disable"))
    monkeypatch.setattr(dlt, "_remove_execution_trace_observer", lambda: calls.append("remove"))
    monkeypatch.setattr(dlt, "_ORIG_WORKER_LOOP", lambda *a, **k: "ret")
    return calls


def test_inherited_observer_not_finalized(monkeypatch):
    calls = _wire(monkeypatch)
    monkeypatch.setattr(dlt, "_WORKER_PROFILE", None)
    ret = dlt._patched_worker_loop()
    assert ret == "ret"
    assert calls == []  # must NOT touch the inherited main-process observer


def test_own_observer_is_finalized(monkeypatch):
    calls = _wire(monkeypatch)

    class _FakeProf:
        def stop_trace(self):
            pass

        def export_chrome_trace(self, path):
            pass

    monkeypatch.setattr(dlt, "_WORKER_PROFILE", _FakeProf())
    monkeypatch.setattr(dlt, "_WORKER_DEVICE_PATH", None)
    dlt._patched_worker_loop()
    assert calls == ["disable", "remove"]
