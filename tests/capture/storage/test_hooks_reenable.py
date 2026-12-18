# Copyright (c) 2026 Keysight Technologies, Inc.

"""Re-enable must re-hook when a left-in-place wrapper was replaced or removed."""

from __future__ import annotations

import builtins
import io
import threading
from unittest import mock

import torch
from chakra.src.capture.storage import torch_save_patch
from chakra.src.capture.storage.enable import disable_storage_capture, enable_storage_capture
from chakra.src.capture.storage.posix_fallback import (
    _patched_builtins_open,
    install_posix_fallback,
    uninstall_posix_fallback,
)


def test_reenable_after_mock_patch_ends_rehooks_open_and_torch_save(tmp_path):
    real_open = builtins.open
    real_save = torch.save
    with mock.patch("builtins.open", wraps=real_open), mock.patch.object(torch, "save", wraps=real_save):
        enable_storage_capture(checkpoint_root=str(tmp_path))
    # mock exits: real functions are back; hook was removed with them.
    disable_storage_capture()
    enable_storage_capture(checkpoint_root=str(tmp_path))
    try:
        assert builtins.open is _patched_builtins_open
        assert torch.save is torch_save_patch._patched_save
        with open(tmp_path / "a.bin", "wb") as fh:
            fh.write(b"x")
        torch.save({"a": 1}, tmp_path / "a.pt")
    finally:
        disable_storage_capture()
        builtins.open = real_open
        torch.save = real_save


def test_reenable_after_user_replaces_left_in_place_wrapper_rehooks_torch_save():
    real = torch.save
    enable_storage_capture()
    hook = torch.save

    def wrapper_a(*a, **k):
        return hook(*a, **k)

    torch.save = wrapper_a
    disable_storage_capture()

    def custom_save(*a, **k):
        return real(*a, **k)

    torch.save = custom_save
    enable_storage_capture()
    try:
        assert torch.save is torch_save_patch._patched_save
        with torch.profiler.profile() as prof:
            torch.save({"a": 1}, io.BytesIO())
        names = [e.name for e in prof.events() if "checkpoint|" in e.name or "storage_op|" in e.name]
        assert names, "expected torch.save capture events after re-enable"
    finally:
        disable_storage_capture()
        torch.save = real


def test_reenable_after_user_replaces_left_in_place_open_wrapper_rehooks():
    real = builtins.open
    enable_storage_capture()
    hook = builtins.open

    def W(*a, **k):
        return hook(*a, **k)

    builtins.open = W
    disable_storage_capture()

    def X(*a, **k):
        return real(*a, **k)

    builtins.open = X
    enable_storage_capture()
    try:
        assert builtins.open is _patched_builtins_open
    finally:
        disable_storage_capture()
        builtins.open = real


def test_os_fsync_user_wrapper_survives_disable_enable_without_recursion():
    import os
    import tempfile

    enable_storage_capture(unconditional=True)
    inner = os.fsync

    def user_fsync(fd):
        return inner(fd)

    os.fsync = user_fsync
    disable_storage_capture()
    enable_storage_capture(unconditional=True)
    try:
        assert os.fsync is user_fsync
        fd, _path = tempfile.mkstemp()
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        disable_storage_capture()
        os.fsync = inner


def test_second_disable_after_wrap_does_not_recurse_on_open_or_torch_save():
    real_open = builtins.open
    real_save = torch.save
    enable_storage_capture()
    open_hook = builtins.open
    save_hook = torch.save

    def wrap_open(*a, **k):
        return open_hook(*a, **k)

    def wrap_save(*a, **k):
        return save_hook(*a, **k)

    builtins.open = wrap_open
    torch.save = wrap_save
    disable_storage_capture()
    enable_storage_capture()
    disable_storage_capture()
    try:
        with open(__file__, "rb") as fh:
            fh.read(1)
        torch.save({"a": 1}, io.BytesIO())
    finally:
        builtins.open = real_open
        torch.save = real_save


def test_stacked_wrappers_across_disable_do_not_recurse_on_reenable():
    """A second wrapper stacked while disabled must not become _ORIG_* on re-enable."""
    import os

    real = os.open
    enable_storage_capture(unconditional=True)
    prev1 = os.open

    def w1(*a, **k):
        return prev1(*a, **k)

    os.open = w1
    disable_storage_capture()
    prev2 = os.open

    def w2(*a, **k):
        return prev2(*a, **k)

    os.open = w2
    enable_storage_capture(unconditional=True)
    try:
        assert os.open is w2
        fd = os.open(__file__, os.O_RDONLY)
        os.close(fd)
        disable_storage_capture()
        fd = os.open(__file__, os.O_RDONLY)
        os.close(fd)
    finally:
        disable_storage_capture()
        os.open = real


def test_callable_object_and_partial_wrappers_leave_in_place_without_recursion():
    import functools

    real = torch.save
    enable_storage_capture()

    class Wrap:
        def __init__(self, fn):
            self.fn = fn

        def __call__(self, *a, **k):
            return self.fn(*a, **k)

    torch.save = Wrap(torch.save)
    disable_storage_capture()
    enable_storage_capture()
    try:
        torch.save({"a": 1}, io.BytesIO())
    finally:
        disable_storage_capture()
        torch.save = real

    enable_storage_capture()
    torch.save = functools.partial(torch.save)
    disable_storage_capture()
    enable_storage_capture()
    try:
        torch.save({"a": 1}, io.BytesIO())
    finally:
        disable_storage_capture()
        torch.save = real

    class Bound:
        def __init__(self, fn):
            self.fn = fn

        def invoke(self, *a, **k):
            return self.fn(*a, **k)

    enable_storage_capture()
    torch.save = Bound(torch.save).invoke
    disable_storage_capture()
    enable_storage_capture()
    try:
        torch.save({"a": 1}, io.BytesIO())
    finally:
        disable_storage_capture()
        torch.save = real


def test_retargeted_left_wrapper_is_rehooked_on_reenable():
    """If a left wrapper stops calling the hook, re-enable must put the hook back."""
    real = torch.save
    enable_storage_capture()
    hook = torch.save
    state = {"delegate": hook}

    def wrapper(*a, **k):
        return state["delegate"](*a, **k)

    torch.save = wrapper
    disable_storage_capture()
    state["delegate"] = real
    enable_storage_capture()
    try:
        assert torch.save is torch_save_patch._patched_save
        with torch.profiler.profile() as prof:
            torch.save({"a": 1}, io.BytesIO())
        names = [e.name for e in prof.events() if "checkpoint|" in e.name or "storage_op|" in e.name]
        assert names, "expected capture events after re-hook"
    finally:
        disable_storage_capture()
        torch.save = real


def test_dict_and_list_wrappers_leave_in_place_without_recursion():
    real = torch.save
    enable_storage_capture()
    box = [torch.save]

    def wrapper(*a, **k):
        return box[0](*a, **k)

    torch.save = wrapper
    disable_storage_capture()
    enable_storage_capture()
    try:
        torch.save({"a": 1}, io.BytesIO())
    finally:
        disable_storage_capture()
        torch.save = real


def test_stale_base_is_refreshed_when_patch_reinstalls():
    real = torch.save
    w1_calls = 0

    def w1(*a, **k):
        nonlocal w1_calls
        w1_calls += 1
        return real(*a, **k)

    torch.save = w1
    enable_storage_capture()
    hook1 = torch.save

    def w2(*a, **k):
        return hook1(*a, **k)

    torch.save = w2
    disable_storage_capture()
    torch.save = real
    w1_calls = 0
    enable_storage_capture()
    hook2 = torch.save

    def w3(*a, **k):
        return hook2(*a, **k)

    torch.save = w3
    disable_storage_capture()
    try:
        torch.save({"a": 1}, io.BytesIO())
        assert w1_calls == 0
    finally:
        disable_storage_capture()
        torch.save = real


def test_mock_side_effect_retarget_rehooks_and_captures():
    real = torch.save
    enable_storage_capture()
    hook = torch.save
    m = mock.MagicMock(wraps=hook)
    torch.save = m
    disable_storage_capture()
    m.side_effect = real
    enable_storage_capture()
    try:
        assert torch.save is torch_save_patch._patched_save
        with torch.profiler.profile() as prof:
            torch.save({"a": 1}, io.BytesIO())
        names = [e.name for e in prof.events() if "checkpoint|" in e.name or "storage_op|" in e.name]
        assert names
    finally:
        disable_storage_capture()
        torch.save = real


def test_enable_survives_wrapper_globals_that_fabricate_attributes():
    import unittest.mock
    import xmlrpc.client

    real = torch.save
    notify = xmlrpc.client.ServerProxy("http://127.0.0.1:1").notify
    expected = unittest.mock.call

    def rpc_logged_save(obj, f, *a, **k):
        _ = notify  # keep the name in co_names for the _calls_hook globals walk
        return real(obj, f, *a, **k)

    def mock_call_save(obj, f, *a, **k):
        _ = expected  # keep the name in co_names for the _calls_hook globals walk
        return real(obj, f, *a, **k)

    for wrapper in (rpc_logged_save, mock_call_save):
        torch.save = wrapper
        try:
            enable_storage_capture()
            torch.save({"a": 1}, io.BytesIO())
        finally:
            disable_storage_capture()
            torch.save = real


def test_fsync_of_file_object_uses_fd_path_after_chdir(monkeypatch, tmp_path, capture_record_function):
    import os

    from chakra.src.capture.storage.posix_fallback import install_posix_fallback, uninstall_posix_fallback

    root = tmp_path / "root"
    other = tmp_path / "other"
    root.mkdir()
    other.mkdir()
    (root / "a.bin").write_bytes(b"")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(dataset_root=str(root))
    cwd = os.getcwd()
    try:
        os.chdir(root)
        with open("a.bin", "r+b") as fh:
            os.chdir(other)
            fh.write(b"x")
            fh.flush()
            os.fsync(fh)
    finally:
        os.chdir(cwd)
        uninstall_posix_fallback()
    root_uri = root.resolve().as_uri()
    assert any("fs_op=fsync" in n and root_uri in n for n in captured), list(captured)


def test_open_reentrancy_depth_is_per_thread(monkeypatch, tmp_path, capture_record_function):
    """A traced open blocked on thread A must still capture an open on thread B."""
    real = builtins.open
    gate = threading.Event()
    release = threading.Event()
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))

    def slow_open(*args, **kwargs):
        if threading.current_thread().name == "blocker":
            gate.set()
            assert release.wait(timeout=5)
        return real(*args, **kwargs)

    # Replace the hook, then reinstall so the hook sits on top of slow_open.
    builtins.open = slow_open
    uninstall_posix_fallback()
    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        p_a = tmp_path / "a.bin"
        p_b = tmp_path / "b.bin"
        p_a.write_bytes(b"a")
        p_b.write_bytes(b"b")
        err: list[BaseException] = []

        def blocker():
            try:
                with open(p_a, "rb") as fh:
                    fh.read()
            except BaseException as e:  # noqa: BLE001
                err.append(e)

        t = threading.Thread(target=blocker, name="blocker")
        t.start()
        assert gate.wait(timeout=5)
        with open(p_b, "rb") as fh:
            assert fh.read() == b"b"
        release.set()
        t.join(timeout=5)
        assert not err and not t.is_alive()
    finally:
        release.set()
        uninstall_posix_fallback()
        builtins.open = real
    open_names = [n for n in captured if "fs_op=open" in n]
    assert any("b.bin" in n for n in open_names), open_names
