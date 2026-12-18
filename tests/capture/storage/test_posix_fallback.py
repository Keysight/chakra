# Copyright (c) 2026 Keysight Technologies, Inc.

import builtins
import io
import json
import os as _os
import subprocess
import sys
import urllib.parse
import urllib.request
import weakref
from typing import Any

import pytest
import torch
from chakra.src.capture.storage import marks, posix_fallback
from chakra.src.capture.storage._patterns import parse
from chakra.src.capture.storage._state import checkpoint_scope, set_dataset_idx, suppress_capture
from chakra.src.capture.storage.enable import disable_storage_capture, enable_storage_capture
from chakra.src.capture.storage.posix_fallback import (
    _mode_flags,
    install_posix_fallback,
    uninstall_posix_fallback,
)


def test_open_outside_dataset_emits_nothing(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "f.txt"
    p.write_text("x")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    try:
        with open(p, "rb") as fh:
            fh.read()
    finally:
        uninstall_posix_fallback()
    assert captured == []


def test_a_file_opened_outside_a_region_and_the_roots_is_the_plain_file(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "packed.bin"
    p.write_bytes(b"0123456789abcdef")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    try:
        with open(p, "rb") as fh, open(tmp_path / "log.txt", "w") as log:
            assert isinstance(fh, io.BufferedReader)
            assert isinstance(log, io.TextIOWrapper)
            assert not log.write_through
            # Without a dataset_root, a file opened before the region sends nothing in it.
            set_dataset_idx(3)
            try:
                assert fh.read(4) == b"0123"
            finally:
                set_dataset_idx(None)
    finally:
        uninstall_posix_fallback()
    assert captured == []


def test_a_file_under_the_dataset_root_opened_outside_a_region_sends_its_reads_in_the_region_with_its_index(
    monkeypatch, tmp_path, capture_record_function
):
    # A packed dataset opens its file once in __init__ and reads each sample in __getitem__.
    p = tmp_path / "packed.bin"
    p.write_bytes(b"0123456789abcdef")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        with open(p, "rb") as fh:
            set_dataset_idx(3)
            try:
                assert fh.read(4) == b"0123"
            finally:
                set_dataset_idx(None)
    finally:
        uninstall_posix_fallback()
    reads = [(f.get("idx"), f["offset"], f["size_bytes"]) for f in _op_fields(captured, "read")]
    assert reads == [("3", "0", "4")]


def test_open_inside_dataset_emits_storage_op(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "f.txt"
    p.write_text("hello")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(2)
    try:
        with open(p, "rb") as fh:
            fh.read()
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    assert any(n.startswith("storage_op|storage_level=fs|fs_op=open|") for n in captured), captured
    # PathLike resolves to a real file:// URI, never the <fd> placeholder.
    assert any(f"pathname=file://{p}" in n for n in captured), captured
    assert not any("pathname=file:///<fd>" in n for n in captured), captured
    # The current sample index rides the marker as `idx` (canonical), not dataset_idx.
    assert any("|idx=2" in n for n in captured), captured
    assert not any("dataset_idx=" in n for n in captured), captured


def test_open_of_a_path_with_a_pipe_does_not_raise(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "a|b.txt"
    p.write_text("hello")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(0)
    try:
        with open(p, "rb") as fh:
            assert fh.read() == b"hello"
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    assert [parse(n)[1]["pathname"] for n in captured if "fs_op=open" in n] == [p.as_uri()]


def test_open_with_string_path_resolves_uri(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "g.txt"
    p.write_text("y")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(3)
    try:
        with open(str(p), "rb") as fh:
            fh.read()
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    assert any(f"pathname=file://{p}" in n for n in captured), captured


def test_read_emits_storage_op_with_byte_count(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "h.bin"
    payload = b"abcd" * 16  # 64 bytes
    p.write_bytes(payload)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(4)
    try:
        with open(p, "rb") as fh:
            data = fh.read()
            assert data == payload
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=read|") and "size_bytes=" in n]
    assert any(f"size_bytes={len(payload)}" in n for n in reads), reads
    assert any(f"pathname=file://{p}" in n for n in reads), reads
    # func attr distinguishes which Python file method produced the event.
    assert any("func=read" in n for n in reads), reads


def test_func_attr_distinguishes_read_read1_readinto(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "rmix.bin"
    p.write_bytes(b"x" * 32)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(20)
    try:
        with open(p, "rb") as fh:
            fh.read1(8)
            fh.readinto(bytearray(8))
            fh.read(8)
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    funcs = []
    for n in captured:
        if n.startswith("storage_op|storage_level=fs|fs_op=read|"):
            for part in n.split("|")[1:]:
                if part.startswith("func="):
                    funcs.append(part[len("func=") :])
                    break
    assert "read" in funcs, funcs
    assert "read1" in funcs, funcs
    assert "readinto" in funcs, funcs


def test_open_emits_func_builtins_open(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "o.bin"
    p.write_bytes(b"x")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(21)
    try:
        with open(p, "rb"):
            pass
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    opens = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=open|")]
    assert any("func=builtins.open" in n for n in opens), opens


@pytest.mark.parametrize(
    "mode, flags",
    [
        ("r", _os.O_RDONLY),
        ("rb", _os.O_RDONLY),
        ("rt", _os.O_RDONLY),
        ("r+b", _os.O_RDWR),
        ("wb", _os.O_WRONLY | _os.O_CREAT | _os.O_TRUNC),
        ("w+", _os.O_RDWR | _os.O_CREAT | _os.O_TRUNC),
        ("ab", _os.O_WRONLY | _os.O_CREAT | _os.O_APPEND),
        ("a+b", _os.O_RDWR | _os.O_CREAT | _os.O_APPEND),
        ("xb", _os.O_WRONLY | _os.O_CREAT | _os.O_EXCL),
        ("x+", _os.O_RDWR | _os.O_CREAT | _os.O_EXCL),
    ],
)
def test_mode_flags_match_the_open_2_flags_fileio_builds(mode, flags):
    assert _mode_flags(mode) == flags


@pytest.mark.parametrize("mode", ["", "b", "rw", "wa", 3])
def test_mode_flags_is_none_for_a_mode_open_rejects(mode):
    assert _mode_flags(mode) is None


def test_open_emits_flags_from_the_mode(monkeypatch, tmp_path, capture_record_function):
    written = tmp_path / "w.bin"
    read = tmp_path / "r.bin"
    read.write_bytes(b"x")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(22)
    try:
        # pathlib.Path.open reaches the patch through io.open, with the mode positional.
        with written.open("wb"):
            pass
        with open(read, mode="rb"):
            pass
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    opens = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=open|")]
    assert len(opens) == 2, opens
    assert f"|flags={_os.O_WRONLY | _os.O_CREAT | _os.O_TRUNC}|" in opens[0] + "|", opens
    assert "|flags=0|" in opens[1] + "|", opens


def test_partial_read_emits_actual_byte_count(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "i.bin"
    p.write_bytes(b"x" * 100)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(5)
    try:
        with open(p, "rb") as fh:
            chunk = fh.read(40)
            assert len(chunk) == 40
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=read|") and "size_bytes=" in n]
    assert any("size_bytes=40" in n for n in reads), reads


def _op_fields(captured, fs_op):
    """The parsed field dicts of every captured marker with this fs_op."""
    out = []
    for name in captured:
        parts = name.split("|")
        if parts[0] != "storage_op":
            continue
        fields = dict(part.split("=", 1) for part in parts[1:] if "=" in part)
        if fields.get("fs_op") == fs_op:
            out.append(fields)
    return out


def test_sequential_reads_emit_advancing_offsets(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "seq.bin"
    p.write_bytes(b"x" * 100)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(30)
    try:
        with open(p, "rb") as fh:
            fh.read(40)
            fh.read(30)
            fh.read()
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = _op_fields(captured, "read")
    assert [(f.get("offset"), f.get("size_bytes")) for f in reads] == [
        ("0", "40"),
        ("40", "30"),
        ("70", "30"),
    ], reads


def test_read_after_seek_emits_the_seek_target(monkeypatch, tmp_path, capture_record_function):
    """The parquet access shape: seek to a byte range, then read it."""
    p = tmp_path / "seek.bin"
    p.write_bytes(b"y" * 100)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(31)
    try:
        with open(p, "rb") as fh:
            fh.seek(64)
            fh.read(16)
            fh.seek(-8, _os.SEEK_END)
            fh.read(8)
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = _op_fields(captured, "read")
    assert [(f.get("offset"), f.get("size_bytes")) for f in reads] == [
        ("64", "16"),
        ("92", "8"),
    ], reads


def test_read1_and_readinto_emit_offsets(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "mixoff.bin"
    p.write_bytes(b"z" * 32)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(32)
    try:
        with open(p, "rb") as fh:
            fh.read1(8)
            fh.readinto(bytearray(8))
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = _op_fields(captured, "read")
    assert [(f["func"], f.get("offset")) for f in reads] == [
        ("read1", "0"),
        ("readinto", "8"),
    ], reads


def test_writes_emit_advancing_offsets(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "woff.bin"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(33)
    try:
        with open(p, "wb") as fh:
            fh.write(b"abcde")
            fh.write(b"fgh")
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    writes = _op_fields(captured, "write")
    assert [(f.get("offset"), f.get("size_bytes")) for f in writes] == [
        ("0", "5"),
        ("5", "3"),
    ], writes


def test_text_mode_read_omits_offset(monkeypatch, tmp_path, capture_record_function):
    """A text handle's tell() is an opaque decoder cookie, not a byte offset,
    so no offset is reported rather than a misleading one."""
    p = tmp_path / "t.txt"
    p.write_text("hello")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(34)
    try:
        with open(p, "r") as fh:
            fh.read()
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = _op_fields(captured, "read")
    assert reads, captured
    assert all("offset" not in f for f in reads), reads


def test_unseekable_read_omits_offset(monkeypatch, tmp_path, capture_record_function):
    """A pipe has no position; tell() raises ESPIPE and no offset is reported."""
    read_fd, write_fd = _os.pipe()
    _os.write(write_fd, b"abc")
    _os.close(write_fd)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(35)
    try:
        with open(read_fd, "rb") as fh:
            assert fh.read() == b"abc"
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = _op_fields(captured, "read")
    assert reads, captured
    assert all("offset" not in f for f in reads), reads


def test_with_block_emits_close(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "wb.bin"
    p.write_bytes(b"abc")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(99)
    try:
        with open(p, "rb") as fh:
            fh.read()
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    closes = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=close|")]
    assert len(closes) == 1, captured


def test_close_emits_storage_op(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "j.bin"
    p.write_bytes(b"k")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(6)
    try:
        fh = open(p, "rb")  # noqa: SIM115 (the test calls close() itself)
        fh.read()
        fh.close()
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    closes = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=close|")]
    assert len(closes) >= 1, captured


def test_write_emits_storage_op_with_byte_count(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "k.bin"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(7)
    payload = b"hello world"
    try:
        with open(p, "wb") as fh:
            fh.write(payload)
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    writes = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=write|") and "size_bytes=" in n]
    assert any(f"size_bytes={len(payload)}" in n for n in writes), writes


def test_traced_file_falls_back_to_inner_attr(monkeypatch, tmp_path, capture_record_function):
    """Methods not on the proxy (e.g. seek, tell) pass through to the inner file."""
    p = tmp_path / "m.bin"
    p.write_bytes(b"0123456789")
    capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(8)
    try:
        with open(p, "rb") as fh:
            fh.seek(5)
            assert fh.tell() == 5
            assert fh.read() == b"56789"
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()


def test_install_uninstall_idempotent():
    install_posix_fallback()
    install_posix_fallback()
    uninstall_posix_fallback()
    uninstall_posix_fallback()
    # builtins.open must be the original after uninstall
    assert builtins.open.__module__ == "io" or builtins.open.__name__ == "open"


def test_os_fsync_emits_typed_marker(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "s.bin"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(11)
    try:
        fd = _os.open(str(p), _os.O_WRONLY | _os.O_CREAT)
        _os.write(fd, b"x" * 8)
        _os.fsync(fd)
        _os.close(fd)
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    syncs = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=fsync|")]
    assert len(syncs) == 1, captured
    assert any("func=os.fsync" in n for n in syncs)
    assert any("fd=" in n for n in syncs)


def test_os_pread_pwrite_emit_offset_and_size(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "pp.bin"
    p.write_bytes(b"0123456789abcdef")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(12)
    try:
        fd = _os.open(str(p), _os.O_RDWR)
        data = _os.pread(fd, 4, 8)
        assert data == b"89ab"
        n = _os.pwrite(fd, b"ZZ", 2)
        assert n == 2
        _os.close(fd)
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    preads = [n for n in captured if "fs_op=pread|" in n]
    pwrites = [n for n in captured if "fs_op=pwrite|" in n]
    assert any("size_bytes=4" in n and "offset=8" in n for n in preads), preads
    assert any("size_bytes=2" in n and "offset=2" in n for n in pwrites), pwrites


def test_each_fs_call_runs_inside_its_own_span(monkeypatch, tmp_path, capture_record_function):
    """A node's start and duration are the call's own only if the call runs while its
    span is open."""
    p = tmp_path / "s.bin"
    p.write_bytes(b"0123456789")
    captured = capture_record_function(monkeypatch)
    fs_ops_open_during = {}

    def _fs_ops_open():
        return [parse(name)[1]["fs_op"] for name in captured.open_names()]

    class _RecordingFile(io.BytesIO):
        def read(self, size=-1):
            fs_ops_open_during["read"] = _fs_ops_open()
            return super().read(size)

        def close(self):
            fs_ops_open_during["close"] = _fs_ops_open()
            super().close()

    def _open(file, *args, **kwargs):
        fs_ops_open_during["open"] = _fs_ops_open()
        return _RecordingFile(b"0123456789")

    real_pread = _os.pread

    def _pread(fd, n, offset):
        fs_ops_open_during["pread"] = _fs_ops_open()
        return real_pread(fd, n, offset)

    monkeypatch.setattr(builtins, "open", _open)
    monkeypatch.setattr(_os, "pread", _pread)
    install_posix_fallback()
    set_dataset_idx(1)
    try:
        fh = open(p, "rb")  # noqa: SIM115 (the test calls close() itself)
        fh.read(4)
        fh.close()
        fd = _os.open(str(p), _os.O_RDONLY)
        _os.pread(fd, 2, 0)
        _os.close(fd)
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    assert fs_ops_open_during == {"open": ["open"], "read": ["read"], "close": ["close"], "pread": ["pread"]}


def test_os_fd_ops_outside_dataset_emit_nothing(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "q.bin"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    try:
        fd = _os.open(str(p), _os.O_WRONLY | _os.O_CREAT)
        _os.write(fd, b"x")
        _os.fsync(fd)
        _os.close(fd)
    finally:
        uninstall_posix_fallback()
    assert captured == []


def _record_scope_inode_calls(monkeypatch):
    calls = []

    class _Recorder(marks.Listener):
        def on_scope(self, kind, fields):
            if kind == "inode":
                calls.append((fields["dev"], fields["ino"]))

    monkeypatch.setattr(marks, "_listeners", (_Recorder(),))
    return calls


def test_open_under_dataset_root_seeds_inode(monkeypatch, tmp_path):
    p = tmp_path / "under.bin"
    p.write_bytes(b"x" * 16)
    calls = _record_scope_inode_calls(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        with open(p, "rb") as fh:
            fh.read()
    finally:
        uninstall_posix_fallback()
    st = _os.stat(p)
    assert calls == [(st.st_dev, st.st_ino)], calls


def test_open_outside_dataset_root_seeds_nothing(monkeypatch, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"y" * 8)
    calls = _record_scope_inode_calls(monkeypatch)
    install_posix_fallback(dataset_root=str(root))
    try:
        with open(outside, "rb") as fh:
            fh.read()
    finally:
        uninstall_posix_fallback()
    assert calls == [], calls


def test_os_open_under_dataset_root_seeds_inode(monkeypatch, tmp_path):
    p = tmp_path / "fd_under.bin"
    p.write_bytes(b"z" * 4)
    calls = _record_scope_inode_calls(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        fd = _os.open(str(p), _os.O_RDONLY)
        _os.close(fd)
    finally:
        uninstall_posix_fallback()
    st = _os.stat(p)
    assert calls == [(st.st_dev, st.st_ino)], calls


def test_torch_save_under_the_checkpoint_root_and_torch_load_under_the_dataset_root_seed_their_inodes(
    monkeypatch, tmp_path
):
    data, ckpt = tmp_path / "data", tmp_path / "ckpt"
    data.mkdir()
    ckpt.mkdir()
    torch.save({"a": 1}, data / "in.pt")
    calls = _record_scope_inode_calls(monkeypatch)
    enable_storage_capture(dataset_root=str(data), checkpoint_root=str(ckpt))
    try:
        torch.save({"a": 1}, ckpt / "out.pt")
        torch.save({"a": 1}, ckpt / "out_file.pt", _use_new_zipfile_serialization=False)
        assert torch.load(data / "in.pt") == {"a": 1}
        with open(data / "in.pt", "rb") as fh:
            fh.read()
    finally:
        disable_storage_capture()
    inodes = [(st.st_dev, st.st_ino) for st in map(_os.stat, (ckpt / "out.pt", ckpt / "out_file.pt", data / "in.pt"))]
    assert set(calls) == set(inodes)
    assert calls[-1] == inodes[-1]  # the plain open still seeds its file


def test_scope_inode_seeded_even_outside_dataset_region(monkeypatch, tmp_path):
    """An mmap-style dataset opens its file once outside any per-sample
    region; the inode must still be seeded into the scope."""
    p = tmp_path / "mmap.bin"
    p.write_bytes(b"m" * 32)
    calls = _record_scope_inode_calls(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    # No set_dataset_idx — emit early-returns, but scoping must still fire.
    try:
        with open(p, "rb") as fh:
            fh.read()
    finally:
        uninstall_posix_fallback()
    st = _os.stat(p)
    assert calls == [(st.st_dev, st.st_ino)], calls


def test_install_that_fails_half_way_patches_nothing(monkeypatch):
    # os.pread is read last. A missing one must not leave the earlier symbols patched.
    originals = (builtins.open, io.open, _os.open, _os.fsync)
    monkeypatch.delattr(_os, "pread")
    with pytest.raises(AttributeError):
        install_posix_fallback()
    assert (builtins.open, io.open, _os.open, _os.fsync) == originals


@pytest.fixture
def installed_in_dataset():
    """Install the hook and set a dataset index, so that every open returns a traced file."""
    install_posix_fallback()
    set_dataset_idx(1)
    try:
        yield
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_traced_file_that_is_used_while_capture_is_suppressed_sends_nothing(
    monkeypatch, tmp_path, capture_record_function
):
    p = tmp_path / "s.bin"
    p.write_bytes(b"0123456789abcdef")
    captured = capture_record_function(monkeypatch)
    with open(p, "r+b") as fh:
        before = len(captured)
        with suppress_capture():
            assert fh.read(2) == b"01"
            assert fh.read1(2) == b"23"
            buf = bytearray(2)
            assert fh.readinto(buf) == 2
            assert bytes(buf) == b"45"
            assert fh.write(b"ZZ") == 2
            fh.close()
        assert len(captured) == before
    assert fh.closed
    assert p.read_bytes() == b"012345ZZ89abcdef"


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_text_traced_file_iterates_over_its_lines(tmp_path):
    p = tmp_path / "lines.txt"
    p.write_text("a\nb\nc\n")
    with open(p) as fh:
        assert list(fh) == ["a\n", "b\n", "c\n"]


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_suppressed_open_returns_the_plain_file_and_sends_nothing(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "s.txt"
    p.write_text("hello")
    captured = capture_record_function(monkeypatch)
    with suppress_capture(), open(p) as fh:
        assert not isinstance(fh, posix_fallback._TracedFile)
        assert fh.read() == "hello"
    assert captured == []


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_suppressed_os_open_and_fd_calls_send_nothing(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "fd.bin"
    p.write_bytes(b"0123456789")
    captured = capture_record_function(monkeypatch)
    with suppress_capture():
        fd = _os.open(str(p), _os.O_RDWR)
        try:
            assert _os.pread(fd, 3, 2) == b"234"
            assert _os.pwrite(fd, b"ZZ", 0) == 2
            _os.fsync(fd)
        finally:
            _os.close(fd)
    assert captured == []
    assert p.read_bytes() == b"ZZ23456789"


@pytest.mark.usefixtures("installed_in_dataset")
def test_an_open_with_a_bad_mode_raises_and_sends_the_open_without_flags(
    monkeypatch, tmp_path, capture_record_function
):
    # This records the current behaviour: a span is sent for an open that fails in mode parsing. Not a requirement.
    p = tmp_path / "m.txt"
    p.write_text("x")
    captured = capture_record_function(monkeypatch)
    with pytest.raises(ValueError), open(p, "rw"):
        pass
    opens = _op_fields(captured, "open")
    assert len(opens) == 1
    assert "flags" not in opens[0]
    assert opens[0]["idx"] == "1"


def test_the_path_of_a_closed_fd_is_none(tmp_path):
    # macOS has no /proc, and Linux has no link for a closed fd. Both raise OSError.
    fd = _os.open(str(tmp_path / "c.txt"), _os.O_WRONLY | _os.O_CREAT)
    _os.close(fd)
    assert posix_fallback._fd_path(fd) is None


def test_an_fd_call_without_a_dataset_index_sends_no_idx_in_unconditional_mode(
    monkeypatch, tmp_path, capture_record_function
):
    p = tmp_path / "u.bin"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(unconditional=True)
    try:
        fd = _os.open(str(p), _os.O_WRONLY | _os.O_CREAT)
        _os.write(fd, b"x")
        _os.fsync(fd)
        _os.close(fd)
    finally:
        uninstall_posix_fallback()
    syncs = _op_fields(captured, "fsync")
    assert len(syncs) == 1
    assert "idx" not in syncs[0]


def test_os_fdatasync_is_patched_and_given_back_where_it_exists(monkeypatch, tmp_path, capture_record_function):
    # macOS has no os.fdatasync. A fake that is set before the install stands in for it.
    synced: list[int] = []
    os_module: Any = _os  # os has no fdatasync attribute on macOS, so the type checker must not see one
    monkeypatch.setattr(os_module, "fdatasync", synced.append, raising=False)
    monkeypatch.setattr(posix_fallback, "_ORIG_OS_FDATASYNC", None)
    captured = capture_record_function(monkeypatch)
    fake = os_module.fdatasync
    install_posix_fallback(unconditional=True)
    try:
        assert os_module.fdatasync is not fake
        fd = _os.open(str(tmp_path / "d.bin"), _os.O_WRONLY | _os.O_CREAT)
        try:
            os_module.fdatasync(fd)
            with suppress_capture():
                os_module.fdatasync(fd)
        finally:
            _os.close(fd)
    finally:
        uninstall_posix_fallback()
    assert synced == [fd, fd]
    assert os_module.fdatasync is fake
    syncs = _op_fields(captured, "fdatasync")
    assert len(syncs) == 1
    assert syncs[0]["func"] == "os.fdatasync"
    assert syncs[0]["fd"] == str(fd)


def test_install_and_uninstall_work_on_a_platform_without_fdatasync(monkeypatch):
    monkeypatch.delattr(_os, "fdatasync", raising=False)
    monkeypatch.setattr(posix_fallback, "_ORIG_OS_FDATASYNC", None)
    install_posix_fallback()
    try:
        assert not hasattr(_os, "fdatasync")
    finally:
        uninstall_posix_fallback()
    assert not hasattr(_os, "fdatasync")


def test_uninstall_does_not_put_back_an_fdatasync_that_an_earlier_install_saved(monkeypatch):
    os_module: Any = _os
    monkeypatch.setattr(posix_fallback, "_ORIG_OS_FDATASYNC", None)  # the test gives back the real value
    monkeypatch.setattr(os_module, "fdatasync", lambda fd: None, raising=False)
    install_posix_fallback()
    uninstall_posix_fallback()
    monkeypatch.delattr(os_module, "fdatasync", raising=False)
    install_posix_fallback()
    uninstall_posix_fallback()
    assert not hasattr(os_module, "fdatasync")


def test_the_inode_scope_skips_a_file_that_is_not_a_path(monkeypatch, tmp_path):
    fd = _os.open(str(tmp_path / "n.bin"), _os.O_WRONLY | _os.O_CREAT)  # opened before the install: not seeded
    calls = _record_scope_inode_calls(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        posix_fallback._maybe_scope_inode(fd, fd)
    finally:
        uninstall_posix_fallback()
        _os.close(fd)
    assert calls == []


@pytest.mark.parametrize("fd_obj", [object(), -1], ids=["no fileno", "bad fd"])
def test_the_inode_scope_ignores_a_failure_to_read_the_inode(monkeypatch, tmp_path, fd_obj):
    calls = _record_scope_inode_calls(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        posix_fallback._maybe_scope_inode(str(tmp_path / "x.bin"), fd_obj)
    finally:
        uninstall_posix_fallback()
    assert calls == []


def test_a_path_is_in_no_root_when_no_root_is_set(tmp_path):
    assert posix_fallback._in_scoped_root(str(tmp_path)) is False


def test_a_path_is_in_no_root_when_it_cannot_be_read_as_a_path(tmp_path):
    class _BadPath:
        def __fspath__(self):
            raise RuntimeError("no path")

    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        assert posix_fallback._in_scoped_root(_BadPath()) is False
        assert posix_fallback._in_scoped_root(3) is False
        assert posix_fallback._in_scoped_root(str(tmp_path / "in.bin")) is True
        assert posix_fallback._in_scoped_root(str(tmp_path) + "-other/in.bin") is False
    finally:
        uninstall_posix_fallback()


@pytest.mark.usefixtures("installed_in_dataset")
def test_an_attribute_that_is_set_on_a_traced_file_is_set_on_the_inner_file(tmp_path):
    p = tmp_path / "attr.bin"
    p.write_bytes(b"x")
    with open(p, "rb") as handle:
        fh: Any = handle  # the proxy has attributes that the type of open() does not know
        fh.custom = 5
        assert fh._inner.custom == 5
        assert fh.custom == 5


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_hooked_open_works_with_no_profiler_active(tmp_path):
    p = tmp_path / "plain.bin"
    with open(p, "wb") as fh:
        assert fh.write(b"abc") == 3
    with open(p, "rb") as fh:
        assert fh.read() == b"abc"


@pytest.mark.integration
def test_first_emit_with_only_the_posix_hook_imported_does_not_import_enable(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    code = (
        "import sys\n"
        "import torch\n"
        "from chakra.src.capture.storage.posix_fallback import install_posix_fallback, uninstall_posix_fallback\n"
        "install_posix_fallback(unconditional=True)\n"
        "assert 'chakra.src.capture.storage.enable' not in sys.modules\n"
        "with torch.profiler.profile():\n"
        f"    with open({str(p)!r}, 'rb') as fh:\n"
        "        assert fh.read() == b'abc'\n"
        "assert 'chakra.src.capture.storage.enable' not in sys.modules\n"
        "uninstall_posix_fallback()\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


def _write_file(path) -> None:
    with open(path, "wb") as handle:
        handle.write(b"ckpt")


def test_a_file_written_in_a_checkpoint_is_captured_when_no_root_is_set(monkeypatch, tmp_path, capture_record_function):
    tmp_path = tmp_path.resolve()  # the capture names the real path
    captured = capture_record_function(monkeypatch)
    enable_storage_capture()
    try:
        with checkpoint_scope():
            _write_file(tmp_path / "in.bin")
        _write_file(tmp_path / "out.bin")
    finally:
        disable_storage_capture()
    pathnames = [parse(n)[1]["pathname"] for n in captured.names() if n.startswith("storage_op|")]
    assert pathnames, captured
    assert all(p == f"file://{tmp_path}/in.bin" for p in pathnames), pathnames
    assert {parse(n)[1]["fs_op"] for n in captured.names() if n.startswith("storage_op|")} >= {"open", "write"}


def test_a_file_outside_the_dataset_root_is_captured_in_a_checkpoint_and_not_outside_it(
    monkeypatch, tmp_path, capture_record_function
):
    tmp_path = tmp_path.resolve()  # the capture names the real path
    root = tmp_path / "dataset"
    root.mkdir()
    captured = capture_record_function(monkeypatch)
    enable_storage_capture(dataset_root=str(root))
    try:
        with checkpoint_scope():
            _write_file(tmp_path / "in.bin")
        _write_file(tmp_path / "out.bin")
    finally:
        disable_storage_capture()
    pathnames = {parse(n)[1]["pathname"] for n in captured.names() if n.startswith("storage_op|")}
    assert pathnames == {f"file://{tmp_path}/in.bin"}


def _storage_fields(captured):
    return [parse(n)[1] for n in captured.names() if n.startswith("storage_op|")]


def test_os_fsync_of_a_file_object_syncs_it_and_names_its_fd(monkeypatch, tmp_path, capture_record_function):
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(unconditional=True)
    try:
        with open(tmp_path / "fo.bin", "wb") as fh:
            fd = fh.fileno()
            fh.write(b"x")
            fh.flush()
            _os.fsync(fh)
    finally:
        uninstall_posix_fallback()
    assert [f["fd"] for f in _op_fields(captured, "fsync")] == [str(fd)]


@pytest.mark.usefixtures("installed_in_dataset")
def test_os_pread_of_a_file_object_raises_the_error_of_the_os_call(tmp_path):
    # os.pread takes only an int fd, unlike os.fsync.
    p = tmp_path / "po.bin"
    p.write_bytes(b"0123")
    with open(p, "rb") as fh, pytest.raises(TypeError, match="cannot be interpreted as an integer"):
        _os.pread(fh, 2, 1)  # type: ignore[arg-type]


def test_an_fd_call_on_an_object_that_is_not_an_fd_raises_the_error_of_the_os_call():
    install_posix_fallback(unconditional=True)
    try:
        with pytest.raises(TypeError, match="fileno"):
            _os.fsync("not an fd")  # type: ignore[arg-type]
    finally:
        uninstall_posix_fallback()


def test_a_dataset_read_is_captured_when_only_a_checkpoint_root_is_set(monkeypatch, tmp_path, capture_record_function):
    data = tmp_path / "data.bin"
    data.write_bytes(b"abc")
    checkpoints = tmp_path / "ckpt"
    checkpoints.mkdir()
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(checkpoint_root=str(checkpoints))
    set_dataset_idx(3)
    try:
        with open(data, "rb") as fh:
            assert fh.read() == b"abc"
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    assert [(f["fs_op"], f["idx"]) for f in _storage_fields(captured)] == [("open", "3"), ("read", "3"), ("close", "3")]


def test_unconditional_mode_captures_a_file_outside_the_dataset_root(monkeypatch, tmp_path, capture_record_function):
    root = tmp_path / "dataset"
    root.mkdir()
    outside = tmp_path / "setup.cfg"
    outside.write_bytes(b"x")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(unconditional=True, dataset_root=str(root))
    try:
        with open(outside, "rb") as fh:
            fh.read()
    finally:
        uninstall_posix_fallback()
    assert [f["fs_op"] for f in _storage_fields(captured)] == ["open", "read", "close"]


@pytest.mark.usefixtures("installed_in_dataset")
def test_next_on_a_text_traced_file_reads_the_next_line(tmp_path):
    p = tmp_path / "data.csv"
    p.write_text("header\nrow1\n")
    with open(p) as fh:
        assert next(fh) == "header\n"
        assert fh.readline() == "row1\n"


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_traced_file_is_an_instance_of_the_io_class_of_the_file_it_wraps(tmp_path):
    p = tmp_path / "kinds.bin"
    p.write_bytes(b"x")
    with open(p) as text, open(p, "rb") as buffered, open(p, "rb", buffering=0) as raw:
        assert isinstance(text, posix_fallback._TracedFile)
        assert isinstance(text, io.TextIOBase)
        assert isinstance(buffered, io.BufferedIOBase)
        assert isinstance(raw, io.RawIOBase)
        assert all(isinstance(fh, io.IOBase) for fh in (text, buffered, raw))


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_traced_file_has_only_the_read_methods_of_the_file_it_wraps(tmp_path):
    p = tmp_path / "m.txt"
    p.write_text("x")
    with open(p) as text, open(p, "rb", buffering=0) as raw:
        assert [hasattr(text, name) for name in ("read1", "readinto", "readall")] == [False, False, False]
        assert [hasattr(raw, name) for name in ("read1", "readinto", "readall")] == [False, True, True]


def test_line_reads_and_writes_are_captured_with_their_utf8_byte_counts(monkeypatch, tmp_path, capture_record_function):
    lines = tmp_path / "lines.txt"
    lines.write_text("é1\né2\né3\né4\n", encoding="utf-8")  # 4 bytes in each line
    out = tmp_path / "out.txt"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(9)
    try:
        with open(lines, encoding="utf-8") as fh:
            assert next(fh) == "é1\n"
            assert fh.readline() == "é2\n"
            assert fh.readlines() == ["é3\n", "é4\n"]
        with open(lines, encoding="utf-8") as fh:
            assert len(list(fh)) == 4
        with open(lines, "rb", buffering=0) as fh:
            assert len(fh.readall()) == 16
        with open(lines, encoding="utf-8") as fh:
            assert fh.read(2) == "é1"
        with open(out, "w", encoding="utf-8") as fh:
            assert fh.write("éé") == 2
            fh.writelines(iter(["é\n", "ab\n"]))
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    assert out.read_text(encoding="utf-8") == "ééé\nab\n"
    reads = [(f["func"], f["size_bytes"]) for f in _op_fields(captured, "read")]
    assert reads == [
        ("__next__", "4"),
        ("readline", "4"),
        ("readlines", "8"),
        *[("__next__", "4")] * 4,
        ("__next__", "0"),
        ("readall", "16"),
        ("read", "3"),
    ]
    writes = [(f["func"], f["size_bytes"]) for f in _op_fields(captured, "write")]
    assert writes == [("write", "4"), ("writelines", "6")]


@pytest.mark.usefixtures("installed_in_dataset")
def test_writelines_writes_the_lines_before_the_error_of_its_iterable(tmp_path):
    p = tmp_path / "partial.txt"

    def _lines():
        yield "a\n"
        raise RuntimeError("no more lines")

    with open(p, "w") as fh, pytest.raises(RuntimeError, match="no more lines"):
        fh.writelines(_lines())
    assert p.read_text() == "a\n"


def test_a_bytes_path_gives_a_text_uri(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "b.bin"
    p.write_bytes(b"x")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(1)
    try:
        with open(_os.fsencode(p), "rb") as fh:
            fh.read()
        _os.close(_os.open(_os.fsencode(p), _os.O_RDONLY))
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    assert [f["pathname"] for f in _op_fields(captured, "open")] == [f"file://{p}"] * 2


def test_a_path_under_a_symlinked_root_is_in_the_root_by_either_name(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    install_posix_fallback(dataset_root=str(link))
    try:
        assert posix_fallback._in_scoped_root(str(real / "a.bin")) is True
        assert posix_fallback._in_scoped_root(str(link / "a.bin")) is True
        assert posix_fallback._in_scoped_root(str(tmp_path / "other" / "a.bin")) is False
    finally:
        uninstall_posix_fallback()


def test_every_absolute_path_is_in_the_root_slash(tmp_path):
    install_posix_fallback(dataset_root="/")
    try:
        assert posix_fallback._in_scoped_root(str(tmp_path / "a.bin")) is True
        assert posix_fallback._in_scoped_root("/") is True
    finally:
        uninstall_posix_fallback()


def test_a_file_opened_while_capture_is_on_sends_nothing_after_the_disable(
    monkeypatch, tmp_path, capture_record_function
):
    p = tmp_path / "late.bin"
    p.write_bytes(b"hello")
    captured = capture_record_function(monkeypatch)
    enable_storage_capture(unconditional=True)
    try:
        fh = open(p, "rb")  # noqa: SIM115 (the file stays open after the disable)
    finally:
        disable_storage_capture()
    before = captured.names()
    assert fh.read() == b"hello"
    fh.close()
    assert captured.names() == before


def test_a_file_kept_open_over_two_capture_cycles_is_captured_only_while_capture_is_on(
    monkeypatch, tmp_path, capture_record_function
):
    p = tmp_path / "long.bin"
    p.write_bytes(b"0123")
    captured = capture_record_function(monkeypatch)
    enable_storage_capture(unconditional=True)
    try:
        fh = open(p, "rb")  # noqa: SIM115 (the file stays open over both cycles)
        assert fh.read(2) == b"01"
    finally:
        disable_storage_capture()
    assert fh.read(1) == b"2"
    enable_storage_capture(unconditional=True)
    try:
        assert fh.read(1) == b"3"
        fh.close()
    finally:
        disable_storage_capture()
    assert [(f["offset"], f["size_bytes"]) for f in _op_fields(captured, "read")] == [("0", "2"), ("3", "1")]


def test_a_file_name_with_a_quote_a_backslash_and_a_newline_leaves_the_host_trace_valid(tmp_path):
    data = tmp_path / 'the "best"\\ sample\n.bin'
    data.write_bytes(b"abc")
    host = tmp_path / "host_rank0.json"
    install_posix_fallback()
    try:
        et = torch.profiler.ExecutionTraceObserver().register_callback(str(host))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], execution_trace_observer=et):
            set_dataset_idx(0)
            try:
                with open(data, "rb") as fh:
                    assert fh.read() == b"abc"
            finally:
                set_dataset_idx(None)
    finally:
        uninstall_posix_fallback()
    nodes = json.loads(host.read_text())["nodes"]
    pathnames = {
        parse(n["name"])[1]["pathname"]
        for n in nodes
        if n["name"].startswith("storage_op|") and "pathname=" in n["name"]
    }
    assert pathnames == {data.as_uri()}


def _pathnames(captured, fs_op):
    return [
        parse(n)[1]["pathname"] for n in captured.names() if n.startswith(f"storage_op|storage_level=fs|fs_op={fs_op}|")
    ]


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_relative_path_gives_the_absolute_uri_of_the_file(monkeypatch, tmp_path, capture_record_function):
    (tmp_path / "rel.bin").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    captured = capture_record_function(monkeypatch)
    with open("rel.bin", "rb") as fh:
        fh.read()
    assert _pathnames(captured, "open") == [(tmp_path / "rel.bin").as_uri()]


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_percent_sign_in_a_file_name_stays_a_literal_in_the_uri(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "a%41b.bin"
    p.write_bytes(b"x")
    captured = capture_record_function(monkeypatch)
    with open(p, "rb") as fh:
        fh.read()
    (uri,) = _pathnames(captured, "open")
    assert uri == p.as_uri()
    assert urllib.request.url2pathname(urllib.parse.urlparse(uri).path) == str(p)


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_file_name_that_is_not_utf8_gives_a_utf8_uri_of_its_bytes(monkeypatch, tmp_path, capture_record_function):
    bad = _os.path.join(_os.fsencode(tmp_path), b"bad\xff.bin")
    captured = capture_record_function(monkeypatch)
    with pytest.raises(OSError):
        open(bad, "rb")  # noqa: SIM115 (the open fails: no file to close)
    (uri,) = _pathnames(captured, "open")
    uri.encode("utf-8")
    assert urllib.parse.unquote_to_bytes(urllib.parse.urlparse(uri).path) == bad


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_traced_file_can_be_weakly_referenced(tmp_path):
    p = tmp_path / "w.bin"
    p.write_bytes(b"x")
    with open(p, "rb") as fh:
        assert weakref.ref(fh)() is fh
        weakref.finalize(fh, lambda: None)


@pytest.mark.usefixtures("installed_in_dataset")
def test_readinto1_is_captured_with_its_byte_count(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "r1.bin"
    p.write_bytes(b"0123456789abcdef")
    captured = capture_record_function(monkeypatch)
    buf = bytearray(10)
    with open(p, "rb") as fh:
        assert fh.readinto1(buf) == 10
    assert [(f["func"], f["size_bytes"]) for f in _op_fields(captured, "read")] == [("readinto1", "10")]


@pytest.mark.usefixtures("installed_in_dataset")
def test_writelines_captures_the_reads_of_its_iterable(monkeypatch, tmp_path, capture_record_function):
    src = tmp_path / "src.bin"
    src.write_bytes(b"line1\nline2\n")
    dst = tmp_path / "dst.bin"
    captured = capture_record_function(monkeypatch)
    with open(src, "rb") as rf, open(dst, "wb") as wf:
        wf.writelines(line for line in rf)
    assert dst.read_bytes() == b"line1\nline2\n"
    src_reads = [f for f in _storage_fields(captured) if f["fs_op"] == "read" and f["pathname"] == src.as_uri()]
    assert sum(int(f["size_bytes"]) for f in src_reads) == 12
    assert [(f["func"], f["size_bytes"]) for f in _op_fields(captured, "write")] == [("writelines", "12")]


def test_a_non_blocking_write_that_writes_nothing_has_size_0(monkeypatch, capture_record_function):
    r_fd, w_fd = _os.pipe()
    _os.set_blocking(w_fd, False)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(unconditional=True)
    try:
        with open(w_fd, "wb", buffering=0) as wf:
            while wf.write(b"a" * 65536) is not None:
                pass
    finally:
        uninstall_posix_fallback()
        _os.close(r_fd)
    assert _op_fields(captured, "write")[-1]["size_bytes"] == "0"


def test_os_fsync_of_a_file_under_the_checkpoint_root_names_the_file(monkeypatch, tmp_path, capture_record_function):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    p = ckpt / "state.bin"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(checkpoint_root=str(ckpt))
    try:
        with open(p, "wb") as fh:
            fh.write(b"abc")
            fh.flush()
            _os.fsync(fh)
            _os.fsync(fh.fileno())
    finally:
        uninstall_posix_fallback()
    assert _pathnames(captured, "fsync") == [p.as_uri()] * 2


def test_an_fd_and_a_dir_fd_under_the_dataset_root_are_captured(monkeypatch, tmp_path, capture_record_function):
    data = tmp_path / "data"
    data.mkdir()
    p = data / "a.bin"
    p.write_bytes(b"01234567")
    dfd = _os.open(str(data), _os.O_RDONLY)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(dataset_root=str(data))
    try:
        with open(_os.open(str(p), _os.O_RDONLY), "rb") as fh:
            assert fh.read() == b"01234567"
        _os.close(_os.open("a.bin", _os.O_RDONLY, dir_fd=dfd))
    finally:
        uninstall_posix_fallback()
        _os.close(dfd)
    fields = [(f["fs_op"], f["func"], f["pathname"], f.get("size_bytes")) for f in _storage_fields(captured)]
    assert fields == [
        ("open", "os.open", p.as_uri(), None),
        ("read", "read", p.as_uri(), "8"),
        ("close", "close", p.as_uri(), None),
        ("open", "os.open", p.as_uri(), None),
        ("close", "os.close", p.as_uri(), None),
    ]


def test_os_read_write_and_close_of_an_fd_under_the_dataset_root_are_captured(
    monkeypatch, tmp_path, capture_record_function
):
    data = tmp_path / "data"
    data.mkdir()
    p = data / "a.bin"
    p.write_bytes(b"01234567")
    outside = tmp_path / "outside.bin"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(dataset_root=str(data))
    try:
        fd = _os.open(str(p), _os.O_RDWR)
        assert _os.read(fd, 3) == b"012"
        assert _os.write(fd, b"xy") == 2
        _os.close(fd)
        other = _os.open(str(outside), _os.O_WRONLY | _os.O_CREAT)
        _os.write(other, b"z")
        _os.close(other)
    finally:
        uninstall_posix_fallback()
    fields = [
        (f["fs_op"], f["func"], f.get("offset"), f.get("size_bytes"), f["pathname"]) for f in _storage_fields(captured)
    ]
    assert fields == [
        ("open", "os.open", None, None, p.as_uri()),
        ("read", "os.read", "0", "3", p.as_uri()),
        ("write", "os.write", "3", "2", p.as_uri()),
        ("close", "os.close", None, None, p.as_uri()),
    ]


def test_an_fd_number_that_a_file_outside_the_root_reuses_is_not_captured(
    monkeypatch, tmp_path, capture_record_function
):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.bin").write_bytes(b"0123")
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"4567")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(dataset_root=str(data))
    try:
        fd = _os.open(str(data / "a.bin"), _os.O_RDONLY)
        with _os.fdopen(fd, "rb"):  # closes the fd without os.close
            pass
        reused = _os.open(str(outside), _os.O_RDONLY)
        assert _os.read(reused, 4) == b"4567"
        _os.close(reused)
    finally:
        uninstall_posix_fallback()
    os_calls = [(f["fs_op"], f["func"]) for f in _storage_fields(captured) if f["func"].startswith("os.")]
    assert os_calls == [("open", "os.open")]


def test_a_file_under_a_symlinked_dataset_root_has_one_pathname_for_each_call(
    monkeypatch, tmp_path, capture_record_function
):
    real = tmp_path / "real"
    real.mkdir()
    (real / "a.bin").write_bytes(b"0123")
    link = tmp_path / "link"
    link.symlink_to(real)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(dataset_root=str(link))
    try:
        with open(link / "a.bin", "rb") as fh:
            fh.read()
            _os.fsync(fh.fileno())
        fd = _os.open(str(link / "a.bin"), _os.O_RDONLY)
        _os.read(fd, 4)
        _os.fsync(fd)
        _os.close(fd)
    finally:
        uninstall_posix_fallback()
    pathnames = {f["pathname"] for f in _storage_fields(captured)}
    assert pathnames == {(real / "a.bin").resolve().as_uri()}


@pytest.mark.parametrize(
    ("open_kwargs", "write"),
    [
        ({"encoding": "utf-16"}, lambda fh: [fh.write(c) for c in "abc"]),
        ({"encoding": "utf-16"}, lambda fh: fh.writelines(["a", "b", "c"])),
        ({"encoding": "utf-8", "newline": "\r\n"}, lambda fh: fh.write("a\nb\nc\n")),
        ({"encoding": "utf-8"}, lambda fh: (fh.reconfigure(encoding="utf-32-le"), fh.write("abcd"))),
    ],
    ids=["utf-16 BOM", "utf-16 writelines", "CRLF", "reconfigure"],
)
@pytest.mark.usefixtures("installed_in_dataset")
def test_text_writes_send_the_bytes_that_reach_the_file(
    monkeypatch, tmp_path, capture_record_function, open_kwargs, write
):
    p = tmp_path / "t.txt"
    captured = capture_record_function(monkeypatch)
    with open(p, "w", **open_kwargs) as fh:
        write(fh)
    sizes = [int(f["size_bytes"]) for f in _op_fields(captured, "write")]
    assert sum(sizes) == p.stat().st_size


@pytest.mark.parametrize(
    ("before", "open_kwargs", "text"),
    [
        (b"x", {"encoding": "utf-8", "newline": "\r\n"}, "a\nb\nc\n"),
        (b"", {"encoding": "utf-16"}, "abc"),
        (b"", {"encoding": "utf-8-sig"}, "abc"),
        (b"x", {"encoding": "ascii", "errors": "xmlcharrefreplace"}, "caf\u00e9"),
    ],
    ids=["CRLF", "utf-16 BOM", "utf-8-sig BOM", "xmlcharrefreplace"],
)
@pytest.mark.usefixtures("installed_in_dataset")
def test_text_appends_send_the_bytes_that_reach_the_file(
    monkeypatch, tmp_path, capture_record_function, before, open_kwargs, text
):
    p = tmp_path / "log.txt"
    p.write_bytes(before)
    captured = capture_record_function(monkeypatch)
    with open(p, "a", **open_kwargs) as fh:
        fh.write(text)
    sizes = [int(f["size_bytes"]) for f in _op_fields(captured, "write")]
    assert sum(sizes) == p.stat().st_size - len(before)


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_text_append_after_a_seek_sends_the_bytes_it_appended(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "log.txt"
    p.write_text("A" * 1000)
    captured = capture_record_function(monkeypatch)
    with open(p, "a+", buffering=1) as fh:
        fh.seek(0)
        assert fh.read(10) == "A" * 10
        fh.seek(0)
        fh.write("hello\n")
    assert p.stat().st_size == 1006
    assert [f["size_bytes"] for f in _op_fields(captured, "write")] == ["6"]


@pytest.mark.usefixtures("installed_in_dataset")
def test_text_writes_on_an_append_fd_opened_with_mode_w_send_the_bytes_they_wrote(
    monkeypatch, tmp_path, capture_record_function
):
    p = tmp_path / "log.txt"
    p.write_bytes(b"x" * 5000)
    captured = capture_record_function(monkeypatch)
    with _os.fdopen(_os.open(p, _os.O_WRONLY | _os.O_APPEND | _os.O_CREAT), "w") as fh:
        fh.write("a" * 10000)
        fh.write("b" * 10000)
    assert p.stat().st_size == 25000
    assert [f["size_bytes"] for f in _op_fields(captured, "write")] == ["10000", "10000"]


def _append_after_a_read(path, buffering):
    fh = open(path, "a+b", buffering=buffering)  # noqa: SIM115 (the test closes it in a with block)
    fh.seek(0)
    assert fh.read(2) == b"01"
    return fh


@pytest.mark.parametrize(
    "open_append",
    [
        lambda p: _append_after_a_read(p, -1),
        lambda p: _append_after_a_read(p, 0),
        lambda p: _os.fdopen(_os.open(p, _os.O_WRONLY | _os.O_APPEND), "wb"),
    ],
    ids=["a+b after a read", "unbuffered a+b after a read", "fdopen of an append fd"],
)
@pytest.mark.usefixtures("installed_in_dataset")
def test_a_binary_append_sends_the_end_of_the_file_as_its_offset(
    monkeypatch, tmp_path, capture_record_function, open_append
):
    p = tmp_path / "f.bin"
    p.write_bytes(b"0123456789")
    captured = capture_record_function(monkeypatch)
    with open_append(p) as fh:
        fh.write(b"XY")
        fh.write(b"Z")
    assert p.read_bytes() == b"0123456789XYZ"
    assert [(f["offset"], f["size_bytes"]) for f in _op_fields(captured, "write")] == [("10", "2"), ("12", "1")]


@pytest.mark.parametrize(
    ("owner", "name"),
    [(builtins, "open"), (io, "open"), (_os, "open"), (_os, "fsync"), (_os, "pread"), (_os, "pwrite")],
)
def test_uninstall_keeps_a_hook_that_was_installed_over_its_own(owner, name, patched_symbols):
    before = patched_symbols()
    install_posix_fallback()
    ours = getattr(owner, name)

    def other(*args, **kwargs):
        return ours(*args, **kwargs)

    setattr(owner, name, other)
    try:
        uninstall_posix_fallback()
        assert getattr(owner, name) is other
        setattr(owner, name, before[f"{owner.__name__}.{name}"])
        assert patched_symbols() == before
    finally:
        setattr(owner, name, before[f"{owner.__name__}.{name}"])
        uninstall_posix_fallback()


def test_reenable_keeps_a_later_open_hook_without_recursion(tmp_path):
    """Enable, wrap open, disable, enable again: open must not recurse through the wrapper."""
    before = builtins.open
    install_posix_fallback(unconditional=True)
    ours = builtins.open

    def other(*args, **kwargs):
        return ours(*args, **kwargs)

    builtins.open = other
    try:
        uninstall_posix_fallback()
        assert builtins.open is other
        install_posix_fallback(unconditional=True)
        # Leave-in-place: the same wrapper stays on top; the hook under it must not recurse.
        assert builtins.open is other
        p = tmp_path / "x.bin"
        with open(p, "wb") as fh:
            fh.write(b"ok")
        assert p.read_bytes() == b"ok"
    finally:
        builtins.open = before
        uninstall_posix_fallback()


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_close_of_a_closed_file_sends_nothing(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "c.bin"
    p.write_bytes(b"abc")
    captured = capture_record_function(monkeypatch)
    with open(p, "rb") as fh:
        fh.read()
        fh.close()
    fh.close()
    assert fh.closed
    assert len(_op_fields(captured, "close")) == 1


def test_os_read_and_close_of_an_fd_opened_in_a_region_are_captured_in_the_region(
    monkeypatch, tmp_path, capture_record_function
):
    p = tmp_path / "a.bin"
    p.write_bytes(b"01234567")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    try:
        set_dataset_idx(3)
        try:
            fd = _os.open(str(p), _os.O_RDONLY)
            assert _os.read(fd, 4) == b"0123"
        finally:
            set_dataset_idx(None)
        # Like a file that open() returned outside the roots: out of the region, the fd sends nothing.
        assert _os.read(fd, 4) == b"4567"
        set_dataset_idx(4)
        try:
            _os.close(fd)
        finally:
            set_dataset_idx(None)
    finally:
        uninstall_posix_fallback()
    fields = [(f["fs_op"], f["func"], f.get("idx"), f.get("size_bytes")) for f in _storage_fields(captured)]
    assert fields == [
        ("open", "os.open", "3", None),
        ("read", "os.read", "3", "4"),
        ("close", "os.close", "4", None),
    ]


def test_os_read_write_and_close_are_captured_in_unconditional_mode(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "a.bin"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(unconditional=True)
    try:
        fd = _os.open(str(p), _os.O_RDWR | _os.O_CREAT)
        assert _os.write(fd, b"abc") == 3
        _os.lseek(fd, 0, _os.SEEK_SET)
        assert _os.read(fd, 3) == b"abc"
        _os.close(fd)
    finally:
        uninstall_posix_fallback()
    fields = [(f["fs_op"], f["func"], f.get("size_bytes")) for f in _storage_fields(captured)]
    assert fields == [
        ("open", "os.open", None),
        ("write", "os.write", "3"),
        ("read", "os.read", "3"),
        ("close", "os.close", None),
    ]


def test_a_named_temporary_file_under_the_checkpoint_root_names_the_temporary_file(
    monkeypatch, tmp_path, capture_record_function
):
    import tempfile

    captured = capture_record_function(monkeypatch)
    install_posix_fallback(checkpoint_root=str(tmp_path))
    try:
        with tempfile.NamedTemporaryFile(dir=tmp_path, suffix=".tmp", delete=False) as fh:
            fh.write(b"x" * 1000)
            fh.flush()
            _os.fsync(fh.fileno())
    finally:
        uninstall_posix_fallback()
    uri = _os.path.realpath(fh.name)
    fields = [(f["fs_op"], f["pathname"]) for f in _storage_fields(captured)]
    assert fields == [(op, f"file://{uri}") for op in ("open", "write", "fsync", "close")]


def test_an_fdopen_of_an_fd_that_os_open_opened_sends_one_open(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "s0.bin"
    p.write_bytes(b"x" * 100)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        with _os.fdopen(_os.open(p, _os.O_RDONLY), "rb") as fh:
            assert fh.read() == b"x" * 100
    finally:
        uninstall_posix_fallback()
    fields = [(f["fs_op"], f["func"], f["pathname"]) for f in _storage_fields(captured)]
    assert fields == [
        ("open", "os.open", p.as_uri()),
        ("read", "read", p.as_uri()),
        ("close", "close", p.as_uri()),
    ]



def test_os_read_on_fileno_of_open_under_root_is_captured(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "a.bin"
    p.write_bytes(b"01234567")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        with open(p, "rb") as fh:
            assert _os.read(fh.fileno(), 4) == b"0123"
            assert _os.pread(fh.fileno(), 4, 0) == b"0123"
    finally:
        uninstall_posix_fallback()
    ops = [f["fs_op"] for f in _storage_fields(captured)]
    assert "read" in ops
    assert "pread" in ops
    assert ops.count("read") >= 1


def test_os_dup_of_a_traced_fd_keeps_read_write_close(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "a.bin"
    p.write_bytes(b"01234567")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        fd = _os.open(p, _os.O_RDWR)
        dup = _os.dup(fd)
        _os.close(fd)
        assert _os.read(dup, 4) == b"0123"
        assert _os.write(dup, b"zz") == 2
        _os.close(dup)
    finally:
        uninstall_posix_fallback()
    fields = [(f["fs_op"], f["func"], f.get("size_bytes")) for f in _storage_fields(captured)]
    assert ("open", "os.open", None) in fields
    assert ("read", "os.read", "4") in fields
    assert ("write", "os.write", "2") in fields
    assert fields.count(("close", "os.close", None)) == 2


def test_io_open_user_wrapper_runs_while_capture_is_on(monkeypatch, tmp_path):
    calls = []
    real_io_open = io.open

    def user_io_open(*args, **kwargs):
        calls.append(str(args[0]))
        return real_io_open(*args, **kwargs)

    p = tmp_path / "t.txt"
    p.write_text("hello")
    io.open = user_io_open
    try:
        enable_storage_capture(dataset_root=str(tmp_path))
        try:
            with io.open(p, "r") as f:
                assert f.read() == "hello"
            from pathlib import Path

            with Path(p).open("r") as f:
                assert f.read() == "hello"
        finally:
            disable_storage_capture()
    finally:
        io.open = real_io_open
    # Before enable Path.write_text may not go through io.open the same way; during enable both must hit user_io_open.
    assert str(p) in calls or str(p.resolve()) in calls
    assert sum(1 for c in calls if c.endswith("t.txt") or c.endswith(str(p))) >= 2


def test_failed_install_does_not_leak_posix_config(monkeypatch, tmp_path):
    real_pread = _os.pread
    try:
        delattr(_os, "pread")
        with pytest.raises(AttributeError):
            enable_storage_capture(unconditional=True, dataset_root=str(tmp_path))
        assert posix_fallback._INSTALLED is False
        assert posix_fallback._UNCONDITIONAL is False
        assert posix_fallback._DATASET_ROOT is None
    finally:
        _os.pread = real_pread
        posix_fallback._UNCONDITIONAL = False
        posix_fallback._DATASET_ROOT = None
