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

import multiprocessing
import signal

import chakra.src.capture.storage.dataloader_tracker as dlt
import pytest
from chakra.src.capture.storage import _state


def _wire(monkeypatch):
    calls = []
    monkeypatch.setattr(dlt, "_disable_execution_trace_observer", lambda: calls.append("disable"))
    monkeypatch.setattr(dlt, "_remove_execution_trace_observer", lambda: calls.append("remove"))
    monkeypatch.setattr(dlt, "_ORIG_WORKER_LOOP", lambda *a, **k: "ret")
    monkeypatch.setattr(dlt, "_INSTALLED", True)  # the loop of a worker that forked while the tracker was installed
    monkeypatch.setattr(dlt._emit, "_profiler_active", lambda: False)  # a test of an active profiler patches it again
    return calls


def test_a_worker_that_forked_after_the_disable_runs_the_original_loop_and_records_nothing(monkeypatch):
    """A later wrapper kept the hook in place after the disable: the hook only passes the call through."""
    _wire(monkeypatch)
    monkeypatch.setattr(dlt, "_INSTALLED", False)
    seen = []
    monkeypatch.setattr(dlt, "_ORIG_WORKER_LOOP", lambda *a, **k: seen.append((a, _state.worker_capture_on())) or "ret")
    assert dlt._patched_worker_loop("dataset", "index_queue") == "ret"
    assert seen == [(("dataset", "index_queue"), False)]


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


def test_worker_ignores_sigterm_only_while_it_writes_its_files(monkeypatch):
    """DataLoader shutdown sends SIGTERM after 5 s. A worker that still writes a large trace must not stop."""
    calls = _wire(monkeypatch)
    handlers = []

    class _FakeProf:
        def stop_trace(self):
            handlers.append(signal.getsignal(signal.SIGTERM))

        def export_chrome_trace(self, path):
            handlers.append(signal.getsignal(signal.SIGTERM))

    monkeypatch.setattr(dlt, "_ORIG_WORKER_LOOP", lambda *a, **k: handlers.append(signal.getsignal(signal.SIGTERM)))
    monkeypatch.setattr(dlt, "_WORKER_PROFILE", _FakeProf())
    monkeypatch.setattr(dlt, "_WORKER_DEVICE_PATH", "device.json")
    before = signal.getsignal(signal.SIGTERM)

    dlt._patched_worker_loop()

    assert handlers == [before, signal.SIG_IGN, signal.SIG_IGN]  # the loop, stop_trace, export_chrome_trace
    assert calls == ["disable", "remove"]
    assert signal.getsignal(signal.SIGTERM) == before


def test_worker_without_its_own_profile_never_ignores_sigterm(monkeypatch):
    _wire(monkeypatch)
    monkeypatch.setattr(dlt, "_WORKER_PROFILE", None)
    set_handlers = []
    monkeypatch.setattr(dlt.signal, "signal", lambda *a: set_handlers.append(a))

    dlt._patched_worker_loop()

    assert set_handlers == []


def test_worker_that_inherits_an_active_profiler_leaves_its_capture_off(monkeypatch):
    calls = _wire(monkeypatch)
    monkeypatch.setattr(dlt, "_WORKER_PROFILE", None)
    monkeypatch.setattr(dlt._emit, "_profiler_active", lambda: True)
    loop_args = []
    monkeypatch.setattr(
        dlt, "_ORIG_WORKER_LOOP", lambda *a, **k: loop_args.append((a, k, _state.worker_capture_on())) or "ret"
    )
    with pytest.warns(RuntimeWarning, match="forked while the profiler was active") as caught:
        ret = dlt._patched_worker_loop("dataset", "index_queue")
    assert ret == "ret"
    assert len(caught) == 1
    assert "persistent_workers=True" in str(caught[0].message)
    # It disables the inherited observer so that it stops writing into the main trace. It never removes it.
    assert calls == ["disable"]
    # The loop still runs, with the capture off and the index queue as it came.
    assert loop_args == [(("dataset", "index_queue"), {}, False)]


def test_worker_without_an_active_profiler_turns_its_capture_on(monkeypatch, recwarn):
    calls = _wire(monkeypatch)
    monkeypatch.setattr(dlt, "_WORKER_PROFILE", None)
    monkeypatch.setattr(dlt._emit, "_profiler_active", lambda: False)
    capture_on_in_loop = []
    monkeypatch.setattr(dlt, "_ORIG_WORKER_LOOP", lambda *a, **k: capture_on_in_loop.append(_state.worker_capture_on()))
    dlt._patched_worker_loop()
    assert calls == []
    assert capture_on_in_loop == [True]
    assert not recwarn.list


def test_spawned_worker_runs_the_torch_loop_and_leaves_its_capture_off(monkeypatch):
    """In a spawned child the module is new: it has no original loop. The torch loop is the original there."""
    calls = _wire(monkeypatch)
    monkeypatch.setattr(dlt, "_ORIG_WORKER_LOOP", None)
    monkeypatch.setattr(dlt, "_WORKER_PROFILE", None)
    seen = []
    monkeypatch.setattr(
        dlt._torch_worker_mod,
        "_worker_loop",
        lambda *a, **k: seen.append((a, k, _state.worker_capture_on())) or "torch loop",
    )
    with pytest.warns(RuntimeWarning, match="only the fork start method") as caught:
        ret = dlt._patched_worker_loop("dataset", "index_queue", key=1)
    assert ret == "torch loop"
    assert len(caught) == 1
    assert seen == [(("dataset", "index_queue"), {"key": 1}, False)]  # the arguments are as they came
    assert calls == []


@pytest.mark.parametrize(
    ("process_context", "global_method"),
    [("spawn", "fork"), ("forkserver", "fork"), (None, "spawn"), (None, "forkserver")],
    ids=["spawn context", "forkserver context", "spawn default", "forkserver default"],
)
def test_a_spawned_worker_whose_main_module_enabled_the_capture_records_nothing(
    monkeypatch, process_context, global_method
):
    """A spawned child that imports an enable at module level has an original loop. It must still record nothing."""
    calls = _wire(monkeypatch)
    monkeypatch.setattr(dlt, "_WORKER_PROFILE", None)
    seen = []
    monkeypatch.setattr(dlt, "_ORIG_WORKER_LOOP", lambda *a, **k: seen.append((a, k, _state.worker_capture_on())))
    # In that child the torch module holds the patched loop: a call of it would not end.
    monkeypatch.setattr(dlt._torch_worker_mod, "_worker_loop", dlt._patched_worker_loop)
    process = (multiprocessing if process_context is None else multiprocessing.get_context(process_context)).Process()
    monkeypatch.setattr(multiprocessing, "current_process", lambda: process)
    monkeypatch.setattr(multiprocessing, "get_start_method", lambda **_: global_method)
    with pytest.warns(RuntimeWarning, match="only the fork start method") as caught:
        dlt._patched_worker_loop("dataset", "index_queue")
    assert len(caught) == 1
    assert seen == [(("dataset", "index_queue"), {}, False)]  # the queue is as it came: no spy
    assert calls == []


def test_a_fork_worker_records_also_when_the_default_start_method_is_spawn(monkeypatch, recwarn):
    """macOS: a spawn loader fixes the default start method of main, and a fork loader inherits it."""
    _wire(monkeypatch)
    monkeypatch.setattr(dlt, "_WORKER_PROFILE", None)
    capture_on_in_loop = []
    monkeypatch.setattr(dlt, "_ORIG_WORKER_LOOP", lambda *a, **k: capture_on_in_loop.append(_state.worker_capture_on()))
    process = multiprocessing.get_context("fork").Process()
    monkeypatch.setattr(multiprocessing, "current_process", lambda: process)
    monkeypatch.setattr(multiprocessing, "get_start_method", lambda **_: "spawn")
    dlt._patched_worker_loop()
    assert capture_on_in_loop == [True]
    assert not recwarn.list
