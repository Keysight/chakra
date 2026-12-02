# Copyright (c) 2026 Keysight Technologies, Inc.

import torch
from chakra.src.capture.storage.torch_save_patch import (
    install_torch_save_patch,
    uninstall_torch_save_patch,
)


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


def test_save_emits_checkpoint_and_storage_write(monkeypatch, tmp_path):
    captured = _captured_record_function_names(monkeypatch)
    install_torch_save_patch()
    try:
        target = tmp_path / "ckpt.pt"
        torch.save({"x": torch.zeros(4)}, target.as_posix())
    finally:
        uninstall_torch_save_patch()
    assert any(n.startswith("checkpoint|") for n in captured), captured
    assert any(n.startswith("storage_op|storage_level=fs|fs_op=write|") for n in captured), captured
    # func attr identifies the high-level call.
    assert any("func=torch.save" in n for n in captured if n.startswith("checkpoint|")), captured
    assert any("func=torch.save" in n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=write|")), (
        captured
    )


def test_load_emits_storage_read(monkeypatch, tmp_path):
    target = tmp_path / "ckpt.pt"
    torch.save({"x": torch.zeros(4)}, target.as_posix())  # unpatched first
    captured = _captured_record_function_names(monkeypatch)
    install_torch_save_patch()
    try:
        torch.load(target.as_posix(), weights_only=False)
    finally:
        uninstall_torch_save_patch()
    assert any(n.startswith("storage_op|storage_level=fs|fs_op=read|") for n in captured), captured
    assert any("func=torch.load" in n for n in captured), captured


def test_install_then_uninstall_is_idempotent():
    install_torch_save_patch()
    install_torch_save_patch()
    uninstall_torch_save_patch()
    uninstall_torch_save_patch()
    # No exception raised.
