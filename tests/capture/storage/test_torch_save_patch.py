# Copyright (c) 2026 Keysight Technologies, Inc.

import io

import pytest
import torch
from chakra.src.capture.storage import marks, torch_save_patch
from chakra.src.capture.storage._patterns import parse
from chakra.src.capture.storage._state import set_dataset_idx, suppress_capture
from chakra.src.capture.storage.checkpoint_total import fold_checkpoint_totals
from chakra.src.capture.storage.fs_op_result import fold_fs_op_results
from chakra.src.capture.storage.posix_fallback import install_posix_fallback, uninstall_posix_fallback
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


@pytest.fixture
def patched():
    install_torch_save_patch()
    try:
        yield
    finally:
        uninstall_torch_save_patch()


@pytest.mark.usefixtures("patched")
def test_a_suppressed_save_and_load_send_nothing_and_return_the_result(monkeypatch, tmp_path):
    captured = _captured_record_function_names(monkeypatch)
    target = tmp_path / "ckpt.pt"
    with suppress_capture():
        torch.save({"x": torch.arange(3)}, target.as_posix())
        loaded = torch.load(target.as_posix(), weights_only=False)
    assert loaded["x"].tolist() == [0, 1, 2]
    assert captured == []


def _folded(captured):
    """The parsed fields of the checkpoint and fs storage_op nodes, after the checkpoint and fs result folds."""
    nodes = [dict(node) for node in captured._nodes]
    fold_checkpoint_totals(nodes)
    fold_fs_op_results(nodes)
    return [parse(n["name"]) for n in nodes if n["name"].startswith(("checkpoint|", "storage_op|"))]


@pytest.mark.usefixtures("patched")
def test_a_save_to_a_buffer_names_the_buffer_type_and_sends_the_bytes_it_wrote(monkeypatch, capture_record_function):
    # A buffer has no path: the uri names its type, and the size is what the save wrote into it.
    captured = capture_record_function(monkeypatch)
    buffer = io.BytesIO(b"prefix")
    buffer.seek(0, io.SEEK_END)
    torch.save({"x": torch.arange(3)}, buffer)
    written = buffer.tell() - len(b"prefix")
    buffer.seek(len(b"prefix"))
    assert torch.load(buffer, weights_only=False)["x"].tolist() == [0, 1, 2]
    folded = _folded(captured)
    (checkpoint,) = [f for kind, f in folded if kind == "checkpoint"]
    (save_write,) = [f for kind, f in folded if kind == "storage_op" and f.get("func") == "torch.save"]
    (load_read,) = [f for kind, f in folded if f.get("func") == "torch.load"]
    assert (checkpoint["uri"], checkpoint["total_bytes"]) == ("<BytesIO>", str(written))
    assert (save_write["pathname"], save_write["size_bytes"]) == ("<BytesIO>", str(written))
    assert (load_read["pathname"], load_read["size_bytes"]) == ("<BytesIO>", str(written))


@pytest.fixture
def patched_with_posix_hook(tmp_path):
    """Install the save hook and the posix hook, with tmp_path as the checkpoint root."""
    install_torch_save_patch()
    install_posix_fallback(checkpoint_root=str(tmp_path))
    try:
        yield
    finally:
        uninstall_posix_fallback()
        uninstall_torch_save_patch()


@pytest.mark.parametrize(
    "save",
    [
        lambda obj, path: _save_to_open_file(obj, path),
        lambda obj, path: torch.save(obj, path.as_posix(), _use_new_zipfile_serialization=False),
    ],
    ids=["open file", "legacy format"],
)
@pytest.mark.usefixtures("patched_with_posix_hook")
def test_the_writes_of_a_save_add_up_to_the_bytes_on_disk(monkeypatch, capture_record_function, tmp_path, save):
    captured = capture_record_function(monkeypatch)
    target = tmp_path / "ckpt.pt"
    save({"x": torch.zeros(100)}, target)
    writes = [f for kind, f in _folded(captured) if kind == "storage_op" and f["fs_op"] == "write"]
    assert sum(int(f["size_bytes"]) for f in writes) == target.stat().st_size


@pytest.mark.usefixtures("patched_with_posix_hook")
def test_a_save_under_the_checkpoint_root_sends_the_inode_of_its_file_before_it_writes(monkeypatch, tmp_path):
    events = []

    class _Recorder(marks.Listener):
        def on_scope(self, kind, fields):
            if kind == "inode":
                events.append(("inode", fields["dev"], fields["ino"]))

    real_save = torch_save_patch._ORIG_SAVE

    def _spy_save(*args, **kwargs):
        events.append(("save",))
        return real_save(*args, **kwargs)

    monkeypatch.setattr(marks, "_listeners", (_Recorder(),))
    monkeypatch.setattr(torch_save_patch, "_ORIG_SAVE", _spy_save)
    target = tmp_path / "ckpt.pt"
    torch.save({"x": torch.zeros(4)}, target.as_posix())
    st = target.stat()
    assert events == [("inode", st.st_dev, st.st_ino), ("save",)]


def _save_to_open_file(obj, path):
    with open(path, "wb") as handle:
        torch.save(obj, handle)


@pytest.mark.usefixtures("patched")
def test_a_load_in_a_dataset_sample_carries_the_index_of_the_sample(monkeypatch, capture_record_function, tmp_path):
    target = tmp_path / "ckpt.pt"
    torch.save({"x": torch.arange(2)}, target.as_posix())
    captured = capture_record_function(monkeypatch)
    set_dataset_idx(7)
    try:
        torch.load(target.as_posix(), weights_only=True)
    finally:
        set_dataset_idx(None)
    (load_read,) = [f for _, f in _folded(captured) if f.get("func") == "torch.load"]
    assert load_read["idx"] == "7"


@pytest.mark.usefixtures("patched")
def test_a_save_to_an_open_file_sends_the_bytes_it_wrote_before_the_file_is_flushed(
    monkeypatch, capture_record_function, tmp_path
):
    captured = capture_record_function(monkeypatch)
    target = tmp_path / "ckpt.pt"
    with open(target, "wb", buffering=1 << 20) as handle:
        torch.save({"x": torch.arange(3)}, handle)
    (checkpoint,) = [f for kind, f in _folded(captured) if kind == "checkpoint"]
    assert (checkpoint["uri"], checkpoint["total_bytes"]) == (f"file://{target}", str(target.stat().st_size))


@pytest.mark.usefixtures("patched")
def test_the_write_node_of_a_save_carries_the_bytes_on_disk(monkeypatch, capture_record_function, tmp_path):
    captured = capture_record_function(monkeypatch)
    target = tmp_path / "ckpt.pt"
    torch.save({"x": torch.zeros(64)}, target.as_posix())
    (save_write,) = [f for kind, f in _folded(captured) if kind == "storage_op" and f.get("func") == "torch.save"]
    assert save_write["size_bytes"] == str(target.stat().st_size)


@pytest.mark.usefixtures("patched")
def test_the_checkpoint_id_of_a_save_names_the_process(monkeypatch, capture_record_function, tmp_path):
    import os

    captured = capture_record_function(monkeypatch)
    torch.save({"x": torch.zeros(2)}, (tmp_path / "ckpt.pt").as_posix())
    (checkpoint,) = [f for kind, f in _folded(captured) if kind == "checkpoint"]
    assert checkpoint["checkpoint_id"].startswith(f"torch_save:{os.getpid()}:")


def test_the_path_of_an_open_file_is_its_name(tmp_path):
    with open(tmp_path / "ckpt.pt", "wb") as handle:
        assert torch_save_patch._path_of(handle) == str(tmp_path / "ckpt.pt")


def test_a_buffer_has_no_path():
    assert torch_save_patch._path_of(io.BytesIO()) is None


def test_the_path_of_a_bytes_path_is_text(tmp_path):
    assert torch_save_patch._path_of(bytes(tmp_path / "ckpt.pt")) == str(tmp_path / "ckpt.pt")


@pytest.mark.usefixtures("patched")
def test_a_save_that_is_called_inside_a_checkpoint_passes_through(monkeypatch, tmp_path):
    from chakra.src.capture.storage._state import checkpoint_scope

    captured = _captured_record_function_names(monkeypatch)
    target = tmp_path / "ckpt.pt"
    with checkpoint_scope():
        torch.save({"x": torch.arange(2)}, target.as_posix())
    assert captured == []
    assert torch.load(target.as_posix(), weights_only=False)["x"].tolist() == [0, 1]


@pytest.mark.usefixtures("patched")
def test_a_hooked_save_and_load_work_with_no_profiler_active(tmp_path):
    target = tmp_path / "ckpt.pt"
    torch.save({"x": torch.arange(5)}, target.as_posix())
    assert torch.load(target.as_posix(), weights_only=False)["x"].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.usefixtures("patched")
def test_a_failed_save_raises_its_error_and_still_sends_the_total_bytes_marker(
    monkeypatch, capture_record_function, tmp_path
):
    captured = capture_record_function(monkeypatch)
    target = tmp_path / "missing_dir" / "ckpt.pt"
    with pytest.raises((OSError, RuntimeError)) as failure:
        torch.save({"x": torch.arange(3)}, target.as_posix())
    assert "missing_dir" in str(failure.value)
    checkpoints = [parse(n)[1] for n in captured.names() if n.startswith("checkpoint|")]
    (region,) = [f for f in checkpoints if "op_id" in f]
    (marker,) = [f for f in checkpoints if "total_bytes" in f]
    assert marker["checkpoint_id"] == region["checkpoint_id"]
    assert marker["total_bytes"] == "-1"


def test_a_failed_save_raises_the_error_of_the_original_save(monkeypatch, tmp_path):
    error = RuntimeError("the save failed")

    def _failing_save(*args, **kwargs):
        raise error

    # Patch torch.save before the install: the uninstall puts back the save it found.
    monkeypatch.setattr(torch, "save", _failing_save)
    install_torch_save_patch()
    try:
        with pytest.raises(RuntimeError) as failure:
            torch.save({"x": torch.arange(3)}, (tmp_path / "ckpt.pt").as_posix())
    finally:
        uninstall_torch_save_patch()
    assert failure.value is error


@pytest.mark.usefixtures("patched")
def test_the_region_and_marker_of_a_failed_save_fold_in_the_merge(monkeypatch, capture_record_function, tmp_path):
    captured = capture_record_function(monkeypatch)
    with pytest.raises((OSError, RuntimeError)):
        torch.save({"x": torch.arange(3)}, (tmp_path / "missing_dir" / "ckpt.pt").as_posix())
    nodes = [dict(node) for node in captured._nodes]
    assert fold_checkpoint_totals(nodes) == 1
    (region,) = [n for n in nodes if n["name"].startswith("checkpoint|")]
    assert parse(region["name"])[1]["total_bytes"] == "-1"


def test_a_save_under_the_checkpoint_root_gives_a_new_file_the_mode_of_a_save_without_capture(tmp_path):
    import os
    import stat

    from chakra.src.capture.storage.enable import disable_storage_capture, enable_storage_capture

    kept = tmp_path / "kept.pt"
    kept.write_bytes(b"")
    kept.chmod(0o640)
    old_umask = os.umask(0o022)
    try:
        torch.save(1, tmp_path / "plain.pt")
        enable_storage_capture(checkpoint_root=str(tmp_path))
        try:
            torch.save(1, tmp_path / "captured.pt")
            torch.save(1, kept)
        finally:
            disable_storage_capture()
    finally:
        os.umask(old_umask)
    modes = {p.name: stat.S_IMODE(p.stat().st_mode) for p in tmp_path.iterdir()}
    assert modes == {"plain.pt": 0o644, "captured.pt": 0o644, "kept.pt": 0o640}
