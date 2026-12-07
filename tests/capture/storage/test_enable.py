# Copyright (c) 2026 Keysight Technologies, Inc.

import subprocess
import sys

import pytest
from chakra.src.capture.storage import marks
from chakra.src.capture.storage.enable import disable_storage_capture, enable_storage_capture


def test_enable_then_disable_is_idempotent():
    enable_storage_capture(backend_hint="local_nvme")
    enable_storage_capture(backend_hint="local_nvme")
    disable_storage_capture()
    disable_storage_capture()


def test_enable_records_hint_for_emitters(monkeypatch):
    # The overlay holds the backend hint as a module-level const consumed by emitters.
    enable_storage_capture(backend_hint="nvmeof_tcp", target="192.0.2.10:4420")
    try:
        from chakra.src.capture.storage.enable import current_backend_hint, current_target

        assert current_backend_hint() == "nvmeof_tcp"
        assert current_target() == "192.0.2.10:4420"
    finally:
        disable_storage_capture()


def test_backend_hint_emits_one_global_metadata_region(monkeypatch, tmp_path):
    """backend_type/target should land in a single chakra_global_metadata region,
    not on every storage_op/checkpoint emitted by the overlay."""
    import torch

    captured: list[str] = []

    class _RFCtx:
        def __init__(self, name):
            captured.append(name)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("chakra.src.capture.storage._emit.record_function", lambda n: _RFCtx(n))
    enable_storage_capture(backend_hint="nvmeof_tcp", target="192.0.2.10:4420")
    try:
        target = tmp_path / "ckpt.pt"
        # Two saves — should still emit only ONE global metadata region.
        torch.save({"x": torch.zeros(2)}, target.as_posix())
        torch.save({"x": torch.zeros(2)}, target.as_posix())
    finally:
        disable_storage_capture()

    metadata_regions = [n for n in captured if n.startswith("chakra_global_metadata|")]
    storage_regions = [n for n in captured if n.startswith("storage_op|") or n.startswith("checkpoint|")]

    # Exactly one global metadata region, even across multiple saves.
    assert len(metadata_regions) == 1, f"expected 1 metadata region, got {metadata_regions}"
    assert "backend_type=nvmeof_tcp" in metadata_regions[0]
    assert "target=192.0.2.10:4420" in metadata_regions[0]

    # Per-region names must NOT carry backend_type/target — that's the whole point.
    for n in storage_regions:
        assert "backend_type=" not in n, f"per-region backend_type leaked: {n}"
        assert "target=" not in n, f"per-region target leaked: {n}"


def test_rank_and_world_size_emitted_into_global_metadata(monkeypatch, tmp_path):
    """rank/world_size are per-trace identity; they should land in the
    chakra_global_metadata region exactly once, NOT be stamped on every
    storage_op event."""
    import torch
    from chakra.src.capture.storage._state import set_rank, set_world_size

    captured: list[str] = []

    class _RFCtx:
        def __init__(self, name):
            captured.append(name)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("chakra.src.capture.storage._emit.record_function", lambda n: _RFCtx(n))

    set_rank(2)
    set_world_size(4)
    enable_storage_capture(backend_hint="local")
    try:
        target = tmp_path / "ckpt.pt"
        torch.save({"x": torch.zeros(2)}, target.as_posix())
        torch.save({"x": torch.zeros(2)}, target.as_posix())
    finally:
        disable_storage_capture()
        set_rank(None)
        set_world_size(None)

    metadata_regions = [n for n in captured if n.startswith("chakra_global_metadata|")]
    storage_regions = [n for n in captured if n.startswith("storage_op|") or n.startswith("checkpoint|")]

    # rank + world_size present in the single metadata region.
    assert len(metadata_regions) == 1, metadata_regions
    assert "rank=2" in metadata_regions[0]
    assert "world_size=4" in metadata_regions[0]

    # Per-region names must NOT carry rank/world_size — same reason as
    # backend_type / target: per-trace identity, not per-event attrs.
    for n in storage_regions:
        assert "rank=" not in n, f"per-region rank leaked: {n}"
        assert "world_size=" not in n, f"per-region world_size leaked: {n}"


def test_global_metadata_omits_rank_when_unset(monkeypatch, tmp_path):
    """Single-process runs (no rank set) get a metadata region with just
    backend_type/target, no rank/world_size."""
    import torch

    captured: list[str] = []

    class _RFCtx:
        def __init__(self, name):
            captured.append(name)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("chakra.src.capture.storage._emit.record_function", lambda n: _RFCtx(n))
    enable_storage_capture(backend_hint="local")
    try:
        target = tmp_path / "ckpt.pt"
        torch.save({"x": torch.zeros(2)}, target.as_posix())
    finally:
        disable_storage_capture()

    metadata_regions = [n for n in captured if n.startswith("chakra_global_metadata|")]
    assert len(metadata_regions) == 1
    assert "rank=" not in metadata_regions[0]
    assert "world_size=" not in metadata_regions[0]


def test_no_global_metadata_region_when_no_hint(monkeypatch, tmp_path):
    """If neither backend_hint nor target is set, no metadata region is emitted."""
    import torch

    captured: list[str] = []

    class _RFCtx:
        def __init__(self, name):
            captured.append(name)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("chakra.src.capture.storage._emit.record_function", lambda n: _RFCtx(n))
    enable_storage_capture()  # no backend_hint, no target
    try:
        target = tmp_path / "ckpt.pt"
        torch.save({"x": torch.zeros(2)}, target.as_posix())
    finally:
        disable_storage_capture()

    metadata_regions = [n for n in captured if n.startswith("chakra_global_metadata|")]
    assert metadata_regions == [], f"unexpected metadata: {metadata_regions}"
    # Per-region names should still fire.
    storage_regions = [n for n in captured if n.startswith("storage_op|") or n.startswith("checkpoint|")]
    assert len(storage_regions) >= 1


@pytest.mark.parametrize("failing_step", ["makedirs", "install_batch_sync"])
def test_enable_that_fails_leaves_nothing_patched(monkeypatch, tmp_path, failing_step):
    import builtins
    import io
    import os

    import chakra.src.capture.storage.enable as e
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.utils.data import DataLoader
    from torch.utils.data._utils import fetch, worker

    def patched():
        return (
            builtins.open,
            io.open,
            os.open,
            os.fsync,
            os.pread,
            os.pwrite,
            torch.save,
            torch.load,
            dcp.save,
            DataLoader.__iter__,
            worker._worker_loop,
            fetch._MapDatasetFetcher.fetch,
            fetch._IterableDatasetFetcher.fetch,
        )

    before = patched()

    def _fail(*args, **kwargs):
        raise OSError("no such device")

    # makedirs is a middle step. install_batch_sync is the last step.
    monkeypatch.setattr(
        *{"makedirs": (os, "makedirs"), "install_batch_sync": (e, "install_batch_sync")}[failing_step], _fail
    )
    try:
        with pytest.raises(OSError, match="no such device"):
            e.enable_storage_capture(checkpoint_root=str(tmp_path / "ckpt"))
        assert patched() == before
        assert e._ENABLED is False
    finally:
        # Keep a failure here from leaving patches for the tests that follow.
        e._uninstall_all()
        monkeypatch.setattr(e, "_ENABLED", False)


def test_enable_then_disable_idempotent(monkeypatch):
    """Calling enable twice or disable twice must not double-install."""
    install_called = []
    uninstall_called = []
    monkeypatch.setattr(
        "chakra.src.capture.storage.enable.install_torch_save_patch",
        lambda: install_called.append(True) or True,  # the install returns True: this call installed the hook
    )
    monkeypatch.setattr(
        "chakra.src.capture.storage.enable.uninstall_torch_save_patch",
        lambda: uninstall_called.append(True),
    )
    import chakra.src.capture.storage.enable as e

    e._ENABLED = False
    e.enable_storage_capture()
    e.enable_storage_capture()  # second enable: must not re-install
    e.disable_storage_capture()
    e.disable_storage_capture()  # second disable: must not re-uninstall
    assert install_called == [True]
    assert uninstall_called == [True]


@pytest.mark.integration
def test_import_alone_subscribes_no_listener():
    code = (
        "import chakra.src.capture.storage.enable\n"
        "from chakra.src.capture.storage import marks\n"
        "assert marks._listeners == ()\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def _fail(*args, **kwargs):
    raise OSError("no such device")


def test_rollback_keeps_a_hook_that_the_workload_installed_before(monkeypatch):
    import builtins

    import chakra.src.capture.storage.enable as e
    import torch
    from chakra.src.capture.storage.posix_fallback import install_posix_fallback, uninstall_posix_fallback

    orig_save = torch.save
    install_posix_fallback()
    patched_open = builtins.open
    monkeypatch.setattr(e, "install_batch_sync", _fail)
    try:
        with pytest.raises(OSError, match="no such device"):
            e.enable_storage_capture()
        assert builtins.open is patched_open
        assert torch.save is orig_save
    finally:
        e._uninstall_all()
        uninstall_posix_fallback()
        monkeypatch.setattr(e, "_ENABLED", False)


def test_disable_keeps_a_hook_that_the_workload_installed_before():
    import builtins
    import os

    import torch
    from chakra.src.capture.storage.posix_fallback import install_posix_fallback, uninstall_posix_fallback

    orig_os_open, orig_save = os.open, torch.save
    install_posix_fallback()
    patched_open = builtins.open
    try:
        enable_storage_capture()
        disable_storage_capture()
        assert builtins.open is patched_open
        assert os.open is not orig_os_open
        assert torch.save is orig_save
    finally:
        uninstall_posix_fallback()
        disable_storage_capture()


class _ScopeRecorder(marks.Listener):
    def __init__(self):
        self.scopes: list[tuple[str, dict]] = []

    def on_scope(self, kind, fields):
        self.scopes.append((kind, fields))


def test_a_failed_enable_sends_no_scope_mark(monkeypatch, tmp_path):
    import chakra.src.capture.storage.enable as e

    recorder = _ScopeRecorder()
    monkeypatch.setattr(e, "install_batch_sync", _fail)
    marks.subscribe(recorder)
    try:
        with pytest.raises(OSError, match="no such device"):
            e.enable_storage_capture(dataset_root=str(tmp_path))
    finally:
        marks.unsubscribe(recorder)
        e._uninstall_all()
        monkeypatch.setattr(e, "_ENABLED", False)
    assert recorder.scopes == []


def test_enable_sends_the_rank_scope_mark_first(tmp_path):
    recorder = _ScopeRecorder()
    marks.subscribe(recorder)
    try:
        enable_storage_capture(dataset_root=str(tmp_path))
    finally:
        marks.unsubscribe(recorder)
        disable_storage_capture()
    assert recorder.scopes[0][0] == "rank"
    assert all(kind == "dev" for kind, _ in recorder.scopes[1:])


def test_a_failed_enable_keeps_the_backend_hint_and_target_of_before(monkeypatch):
    import chakra.src.capture.storage.enable as e

    enable_storage_capture(backend_hint="local", target="a")
    disable_storage_capture()
    monkeypatch.setattr(e, "install_batch_sync", _fail)
    try:
        with pytest.raises(OSError, match="no such device"):
            e.enable_storage_capture(backend_hint="other", target="b")
        assert (e.current_backend_hint(), e.current_target()) == ("local", "a")
    finally:
        e._uninstall_all()
        monkeypatch.setattr(e, "_ENABLED", False)


@pytest.mark.parametrize("enable_fails", [False, True])
def test_enable_gives_back_the_config_of_a_posix_hook_installed_before(monkeypatch, tmp_path, enable_fails):
    import chakra.src.capture.storage.enable as e
    import chakra.src.capture.storage.posix_fallback as posix

    posix.install_posix_fallback(unconditional=True, dataset_root=str(tmp_path))
    config = (posix._UNCONDITIONAL, posix._DATASET_ROOT, posix._CHECKPOINT_ROOT)
    if enable_fails:
        monkeypatch.setattr(e, "install_batch_sync", _fail)
    try:
        if enable_fails:
            with pytest.raises(OSError, match="no such device"):
                e.enable_storage_capture()
        else:
            e.enable_storage_capture()
            assert posix._UNCONDITIONAL is False
            e.disable_storage_capture()
        assert config == (posix._UNCONDITIONAL, posix._DATASET_ROOT, posix._CHECKPOINT_ROOT)
    finally:
        e._uninstall_all()
        posix.uninstall_posix_fallback()
        monkeypatch.setattr(e, "_ENABLED", False)
