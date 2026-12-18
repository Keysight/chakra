# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Patch builtins.open and os fd calls to emit typed storage_op markers.

builtins.open emits storage_op|storage_level=fs|fs_op=open inside dataset
regions. The returned file handle is wrapped, so later read()/write()/close()
calls also surface as storage_op events (with actual byte counts in size_bytes).

read()/write() take no offset argument -- the position is held in the fd -- so
the proxy reads it off the handle before the call and emits it as `offset`,
alongside the size. Without it a consumer cannot tell where in the file the
access landed, and a replayer reissuing the event as a pread has nothing but 0
to aim at.

``builtins.open`` and ``io.open`` are separate module bindings to the same
function object, so patching only the first misses every caller that reaches the
other -- notably ``pathlib.Path.open``, which calls ``io.open`` directly and is
how torch.distributed.checkpoint opens its shard files. Both are patched.

Also patches os.open (the lower-level fd-returning syscall wrapper) for
workloads that bypass builtins.open — notably any O_DIRECT path, since
builtins.open doesn't expose O_DIRECT and code that needs cache bypass
goes straight to os.open. The os.open hook emits an fs_op=open
marker with the resolved path so the chakra graph still records the
syscall; the resulting integer fd isn't proxied (no _TracedFile wrap
possible since fds aren't objects we can intercept method calls on).
An fd whose open was traced (``os.open`` or a proxied ``open`` under a root)
is kept in a table instead: its os.read / os.write / os.close also emit
storage_op markers, under the rule of a file proxy, and an os.fdopen of it
sends no second open. ``os.dup`` copies the table entry to the new fd.
``io.open`` is patched with its own wrapper so a user wrapper on ``io.open``
stays in the call chain (``pathlib.Path.open`` calls ``io.open``).
"""

from __future__ import annotations

import builtins
import contextlib
import fcntl
import io
import os
import stat
import threading
from typing import Any

from . import _hooks, marks
from ._emit import emit_fs_op_result, storage_op_call
from ._patterns import file_uri
from ._state import (
    capture_suppressed,
    get_dataset_idx,
    in_checkpoint,
    suppress_capture,
)


def _traced_call(fields, call, size_of=None, *, suppress=True):
    """
    Run ``call()`` inside a span of ``fields``, with capture suppressed unless ``suppress`` is False.

    The node times the call itself. ``size_of(result)`` gives the byte count for a call that
    learns it only on return; it becomes the span's ``size_bytes`` at merge. ``fields``
    None runs the call untraced.
    """
    if fields is None:
        with suppress_capture():
            return call()
    with storage_op_call(**fields):
        with suppress_capture() if suppress else contextlib.nullcontext():
            result = call()
        if size_of is not None:
            emit_fs_op_result(size_of(result))
    return result


def _tell(f) -> int | None:
    """Return the position of a file, or None when it cannot tell (unseekable, closed)."""
    try:
        return int(f.tell())
    except (OSError, ValueError, AttributeError):
        return None


def _fd_append(f) -> bool:
    """Return True when the fd of a file has O_APPEND, also when its mode has no "a" (``os.fdopen``)."""
    try:
        return bool(fcntl.fcntl(f.fileno(), fcntl.F_GETFL) & os.O_APPEND)
    except (OSError, ValueError, AttributeError):
        return False


def _data_len(data) -> int:
    """Byte count of a read()'s return value (None from a non-blocking read)."""
    return len(data) if data is not None else 0


_ORIG_OPEN: Any = None
_ORIG_IO_OPEN: Any = None
_ORIG_OS_OPEN: Any = None
_ORIG_OS_FSYNC: Any = None
_ORIG_OS_FDATASYNC: Any = None
_ORIG_OS_PREAD: Any = None
_ORIG_OS_PWRITE: Any = None
_ORIG_OS_READ: Any = None
_ORIG_OS_WRITE: Any = None
_ORIG_OS_CLOSE: Any = None
_ORIG_OS_DUP: Any = None
# Bottom-most open callables from the first install. Re-entered opens call these so a
# user wrapper that still calls the hook cannot recurse when the hook sits above it.
_BASE_OPEN: Any = None
_BASE_IO_OPEN: Any = None
_open_depth = threading.local()
_INSTALLED = False


def _open_depth_value() -> int:
    return getattr(_open_depth, "n", 0)


def _open_depth_add(delta: int) -> None:
    _open_depth.n = _open_depth_value() + delta


# (pathname, st_dev, st_ino, in_root) of each fd whose os.open was traced, by fd number. As for a file
# proxy, the calls on an fd under a root are captured, and on any other fd only in a region.
# The inode tells a reused fd number apart: an fd closed without os.close (os.fdopen) stays in the table.
_TRACED_FDS: dict[int, tuple[str, int, int, bool]] = {}
# When True, the posix hook emits on every open()/read()/write()/close(),
# not just inside a dataset_idx region. Required for non-dataset-wrapped
# workloads (e.g. NeMo-driven mlperf) where the interesting I/O happens
# during framework setup, outside any per-sample region.
_UNCONDITIONAL = False

# Absolute path prefix of the dataset; when set, every file opened under it
# has its inode sent to the mark listeners (an "inode" scope mark)
# so that a tracer that listens to marks keeps that file's page-cache I/O. Independent of
# dataset_idx / _UNCONDITIONAL: an mmap-backed dataset opens its file once
# (outside any per-sample region) and the scope must still cover it.
_DATASET_ROOT: str | None = None

# Absolute path prefix of the checkpoint directory. Used for attribution.
_CHECKPOINT_ROOT: str | None = None


def _scoped_roots() -> tuple[str, ...]:
    """Return the configured path prefixes that capture is restricted to, if any."""
    return tuple(root for root in (_DATASET_ROOT, _CHECKPOINT_ROOT) if root is not None)


# OS open flags per builtins.open() mode character, as constructed by io.FileIO
_MODE_CHAR_FLAGS = {
    "r": os.O_RDONLY,
    "w": os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
    "a": os.O_WRONLY | os.O_CREAT | os.O_APPEND,
    "x": os.O_WRONLY | os.O_CREAT | os.O_EXCL,
}


def _mode_flags(mode) -> int | None:
    """
    Return the OS open flags io.FileIO uses for a builtins.open() `mode`.

    '+' changes the access mode to O_RDWR. Derive the flags from the mode string
    rather than fcntl(F_GETFL) on the opened fd, which omits
    O_CREAT/O_TRUNC/O_EXCL. Return None for a mode the real open rejects.
    """
    if not isinstance(mode, str):
        return None
    kinds = [c for c in mode if c in _MODE_CHAR_FLAGS]
    if len(kinds) != 1:
        return None
    flags = _MODE_CHAR_FLAGS[kinds[0]]
    if "+" in mode:
        flags = (flags & ~os.O_ACCMODE) | os.O_RDWR
    return flags


def _uri_for(file) -> str:
    """
    Resolve a path into the file:// URI of its real path.

    Accepts str, bytes, and os.PathLike (which covers pathlib.Path). Falls
    back to a synthetic placeholder for anything else, such as None for an
    fd whose path is unknown. A file named through a symlink gets the URI of
    its real path, as the path of its fd does.
    """
    if isinstance(file, (str, bytes, os.PathLike)):
        return file_uri(os.path.realpath(file))
    return "file:///<fd>"


def _open_path(file, dir_fd=None):
    """
    Return the path that an open of `file` names.

    An fd gives its own path, or None when that is unknown. A relative path with a `dir_fd`
    is joined to the path of `dir_fd`. Any other `file` is returned as it is.
    """
    if isinstance(file, int):
        return _fd_path(file)
    if dir_fd is not None and not os.path.isabs(file):
        base = _fd_path(dir_fd)
        if base is not None:
            return os.path.join(base, os.fsdecode(file))
    return file


class _TracedFile:
    """
    Transparent proxy around a file object.

    Intercepts the read/write surface to emit ``storage_op`` regions with actual
    byte counts; passes every other attribute through to the wrapped file via
    ``__getattr__``. A text read counts the bytes of its text in the encoding of the file.

    The subclass for each io kind defines only the read methods of that kind, and is
    registered with its io class: ``hasattr`` and ``isinstance`` give the answers of the
    wrapped file. A file can stay open after ``disable_storage_capture()``: it then sends nothing.

    open() returns the plain file when ``_should_emit`` is false: the proxy breaks ``isinstance`` with a
    concrete io class. A file under a root sends each call. Any other proxy sends the calls made in a region.
    A dataset that opens its file in ``__init__`` sends the reads of each ``__getitem__`` only under a root.
    """

    __slots__ = ("_inner", "_uri", "_in_root", "__weakref__")

    def __init__(self, inner, uri: str, in_root: bool):
        # Use object.__setattr__ to bypass our own __setattr__ proxy.
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_uri", uri)
        object.__setattr__(self, "_in_root", in_root)

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, _exc_type, exc, _tb):
        # Route through self.close() so the close emit fires for `with` users
        # too (not just for code that explicitly calls fh.close()).
        self.close()
        return False

    def __iter__(self):
        return self

    def _tracing(self) -> bool:
        return _INSTALLED and not capture_suppressed() and (self._in_root or _in_region())

    def _byte_len(self, data) -> int:
        """
        Return the byte count of the data of one call. None (a non-blocking read) is 0.

        A text counts in the encoding that the file has now, without the BOM that the encoding puts first.
        """
        if data is None:
            return 0
        if isinstance(data, str):
            encoding = getattr(self._inner, "encoding", None) or "utf-8"
            return len(data.encode(encoding, "replace")) - len("".encode(encoding))
        return memoryview(data).nbytes

    def _position(self) -> int | None:
        """
        Byte offset the next read/write will start at, or None when the handle has no byte offset to report.

        None covers three cases, all of which must stay unreported rather than
        default to 0: an unseekable stream (pipe, socket, some FUSE mounts)
        raises OSError; a closed handle raises ValueError; and a text-mode
        handle's tell() returns an opaque decoder cookie, not a position.
        """
        if isinstance(self._inner, io.TextIOBase):
            return None
        return _tell(self._inner)

    def _fields(self, *, op: str, func: str, offset: int | None = None) -> dict[str, object]:
        """Return the span fields of one proxy call."""
        fields: dict[str, object] = {
            "storage_level": "fs",
            "fs_op": op,
            "func": func,
            "pathname": self._uri,
        }
        if offset is not None:
            fields["offset"] = int(offset)
        didx = get_dataset_idx()
        if didx is not None:
            fields["idx"] = didx
        return fields

    def _read(self, func: str, call, size_of):
        """Run one read call of the wrapped file, traced while the capture is on."""
        if not self._tracing():
            return call()
        return _traced_call(self._fields(op="read", func=func, offset=self._position()), call, size_of)

    def read(self, size=-1):
        return self._read("read", lambda: self._inner.read(size), self._byte_len)

    def readline(self, size=-1):
        return self._read("readline", lambda: self._inner.readline(size), self._byte_len)

    def readlines(self, hint=-1):
        return self._read(
            "readlines", lambda: self._inner.readlines(hint), lambda lines: sum(map(self._byte_len, lines))
        )

    def __next__(self):
        # next(inner, None): a StopIteration must not pass through the span.
        line = self._read("__next__", lambda: next(self._inner, None), self._byte_len)
        if line is None:
            raise StopIteration
        return line

    def _file_size(self) -> int | None:
        """Return the size of the file after a flush, or None when it is not a regular file."""
        try:
            self._inner.flush()
            st = os.fstat(self._inner.fileno())
            return st.st_size if stat.S_ISREG(st.st_mode) else None
        except (OSError, ValueError, AttributeError):
            return None

    def _write(self, func: str, call, size_of, *, suppress: bool = True):
        """Run one write call of the wrapped file, traced while the capture is on."""
        if not self._tracing():
            return call()
        offset = self._position()
        if offset is not None and _fd_append(self._inner):
            # The write goes to the end of the file, not to the position.
            offset = self._file_size()
        fields = self._fields(op="write", func=func, offset=offset)
        return _traced_call(fields, call, size_of, suppress=suppress)

    def write(self, b):
        # A text write returns its count of characters, and a raw write that would block returns None.
        return self._write(
            "write", lambda: self._inner.write(b), lambda n: self._byte_len(b) if isinstance(b, str) else int(n or 0)
        )

    def writelines(self, lines):
        written = [0]

        def _counted():
            for line in lines:
                yield line
                # Count a line only after the wrapped file took it.
                written[0] += self._byte_len(line)

        # The iterable runs inside the call: a file that it reads is captured.
        return self._write(
            "writelines", lambda: self._inner.writelines(_counted()), lambda _: written[0], suppress=False
        )

    def close(self):
        # A close of a closed file does nothing, so it sends nothing.
        if not self._tracing() or self._inner.closed:
            return self._inner.close()
        return _traced_call(self._fields(op="close", func="close"), self._inner.close)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)


class _TracedTextFile(_TracedFile):
    """
    The proxy of a text file. A write sends how far it moved the byte buffer of the file.

    The encoding, the newline translation and a first BOM decide the bytes of a text. A text
    file keeps small writes back from its byte buffer, so a writable one is set to ``write_through``:
    each write then passes its bytes to the buffer, and no more often to the disk. A file whose fd
    has O_APPEND sends how much the file grew, and so each write flushes it: its write first jumps to the end
    of the file, and the buffer moves by that jump too. Another process that appends to the same file
    in that time adds its bytes. A file that cannot tell (a pipe) gives the bytes of the text in the
    encoding of the file.
    """

    __slots__ = ()

    def __init__(self, inner, uri: str, in_root: bool):
        super().__init__(inner, uri, in_root)
        if inner.writable():
            inner.reconfigure(write_through=True)

    def _buffer_position(self) -> int | None:
        try:
            return int(self._inner.buffer.tell()) if self._inner.write_through else None
        except (OSError, ValueError, AttributeError):
            return None

    def _write(self, func: str, call, size_of, *, suppress: bool = True):
        position = self._file_size if _fd_append(self._inner) else self._buffer_position
        start = position() if self._tracing() else None
        if start is None:
            return super()._write(func, call, size_of, suppress=suppress)

        def _moved(_):
            end = position()
            return end - start if end is not None else -1

        return super()._write(func, call, _moved, suppress=suppress)


class _TracedBufferedFile(_TracedFile):
    __slots__ = ()

    def read1(self, size=-1):
        return self._read("read1", lambda: self._inner.read1(size), _data_len)

    def readinto(self, buf):
        return self._read("readinto", lambda: self._inner.readinto(buf), lambda n: int(n or 0))

    def readinto1(self, buf):
        return self._read("readinto1", lambda: self._inner.readinto1(buf), lambda n: int(n or 0))


class _TracedRawFile(_TracedFile):
    __slots__ = ()

    def readinto(self, buf):
        return self._read("readinto", lambda: self._inner.readinto(buf), lambda n: int(n or 0))

    def readall(self):
        return self._read("readall", self._inner.readall, _data_len)


io.TextIOBase.register(_TracedTextFile)
io.BufferedIOBase.register(_TracedBufferedFile)
io.RawIOBase.register(_TracedRawFile)


def _traced_file(inner, uri: str, in_root: bool) -> _TracedFile:
    """Wrap a file that open() returned in the proxy of its io kind."""
    if isinstance(inner, io.TextIOBase):
        return _TracedTextFile(inner, uri, in_root)
    if isinstance(inner, io.BufferedIOBase):
        return _TracedBufferedFile(inner, uri, in_root)
    if isinstance(inner, io.RawIOBase):
        return _TracedRawFile(inner, uri, in_root)
    return _TracedFile(inner, uri, in_root)


def _maybe_scope_inode(file, fd_obj) -> None:
    """
    Send the inode of an opened file to the mark listeners, if it is under a scoped root.

    If `file` resolves to a path under a scoped root, send the opened file's
    (st_dev, st_ino) to the mark listeners as an "inode" scope mark.
    fd_obj is the just-opened object: a file object (has .fileno()), an int
    fd, or a path. Best-effort and silent on any failure — scoping is an optimization,
    never a correctness dependency.

    A checkpoint file must be seeded on the open that CREATES it: the page
    events it drives (writeback_dirty) are gated on the inode scope, and unlike
    a dataset file it does not exist to be seeded ahead of time.
    """
    try:
        if not _in_scoped_root(file):
            return
        st = os.stat(fd_obj if isinstance(fd_obj, (int, str, bytes, os.PathLike)) else fd_obj.fileno())
        with suppress_capture():
            marks.scope("inode", dev=st.st_dev, ino=st.st_ino)
    except Exception:
        # Runs after the open already succeeded: nothing here may break the open.
        pass


def scope_inode(path) -> None:
    """
    Send the inode of the file at `path` to the mark listeners, if it is under a scoped root.

    For a hook that opens the file with capture suppressed, or in C (torch.save to a path): the open hooks
    do not see that open.
    """
    _maybe_scope_inode(path, path)


def _under(path: str, roots: tuple[str, ...]) -> bool:
    # os.path.join(root, "") ends the root with one separator, also for the root "/".
    return any(path == root or path.startswith(os.path.join(root, "")) for root in roots)


def _in_scoped_root(file) -> bool:
    """
    Return True when `file` is under one of the configured roots, by its own name or by its real path.

    The roots are real paths. A file named through a symlink matches by its real path.
    """
    roots = _scoped_roots()
    if not roots:
        return False
    if not isinstance(file, (str, bytes, os.PathLike)):
        return False
    try:
        # os.fsdecode normalizes bytes paths to str so the prefix compare
        # against the (str) roots never hits a str/bytes type mismatch.
        path = os.path.abspath(os.fsdecode(file))
        return _under(path, roots) or _under(os.path.realpath(path), roots)
    except Exception:
        return False


def _should_emit(file) -> bool:
    """
    Decide whether to emit a storage_op for `file`.

    Emit when one of these is true: a checkpoint save is open (its shard writes land under its
    region), a dataset region is open (``wrap_dataset``), ``unconditional`` is set, or the file
    is under the dataset_root or the checkpoint_root. A root adds its files: it does not remove
    the others. Outside a region and outside the roots, framework noise (.py imports, shared
    libs, site-packages) is skipped.
    """
    return _in_region() or _in_scoped_root(file)


def _in_region() -> bool:
    """Return True when ``_should_emit`` holds for any file: in a checkpoint, in a dataset region, or unconditional."""
    return in_checkpoint() or _UNCONDITIONAL or get_dataset_idx() is not None


def _remember_fd(fd_or_file, uri: str, in_root: bool) -> None:
    """Record an fd so later os.read / os.write / os.close / os.dup see it as traced."""
    try:
        fd = fd_or_file if isinstance(fd_or_file, int) else int(fd_or_file.fileno())
        st = os.fstat(fd)
        _TRACED_FDS[fd] = (uri, st.st_dev, st.st_ino, in_root)
    except (OSError, ValueError, AttributeError, TypeError):
        pass


def _open_impl(orig_open, base_open, file, *args, **kwargs):
    """Shared open body; ``orig_open`` is the builtins or io original so user wrappers stay in the chain."""
    # Re-entered or disabled: use the stable base so a wrapper that calls the hook cannot recurse.
    if not _INSTALLED or _open_depth_value():
        return (base_open or orig_open)(file, *args, **kwargs)
    if capture_suppressed():
        # Plain open, but still through orig_open so a user wrapper on top of the hook runs.
        _open_depth_add(1)
        try:
            return orig_open(file, *args, **kwargs)
        finally:
            _open_depth_add(-1)
    _open_depth_add(1)
    try:
        return _open_impl_body(orig_open, file, *args, **kwargs)
    finally:
        _open_depth_add(-1)


def _open_impl_body(orig_open, file, *args, **kwargs):
    if kwargs.get("opener", args[6] if len(args) > 6 else None) is not None:
        # The opener opens the file, maybe by another name: NamedTemporaryFile gives the directory as `file`.
        # Its os.open sends the open, and the fd names the file.
        inner = orig_open(file, *args, **kwargs)
        path = _fd_path(inner.fileno()) or _open_path(file)
        in_root = _in_scoped_root(path)
        _maybe_scope_inode(path, inner)
        if in_root or _in_region():
            uri = _uri_for(path)
            _remember_fd(inner, uri, in_root)
            return _traced_file(inner, uri, in_root)
        return inner
    traced = _traced_fd(file)
    if traced is not None:
        # os.fdopen of an fd that os.open opened: that os.open sent the open.
        (uri, _dev, _ino, in_root), _st = traced
        with suppress_capture():
            inner = orig_open(file, *args, **kwargs)
        if in_root or _in_region():
            _remember_fd(inner, uri, in_root)
            return _traced_file(inner, uri, in_root)
        return inner
    didx = get_dataset_idx()
    path = _open_path(file)
    # The path of an open file does not change: its proxy keeps this result for each later call.
    in_root = _in_scoped_root(path)
    if not (in_root or _in_region()):
        with suppress_capture():
            inner = orig_open(file, *args, **kwargs)
        _maybe_scope_inode(path, inner)
        return inner
    uri = _uri_for(path)
    fields: dict[str, object] = {
        "storage_level": "fs",
        "fs_op": "open",
        "func": "builtins.open",
        "pathname": uri,
    }
    flags = _mode_flags(args[0] if args else kwargs.get("mode", "r"))
    if flags is not None:
        fields["flags"] = flags
    if didx is not None:
        fields["idx"] = didx
    inner = _traced_call(fields, lambda: orig_open(file, *args, **kwargs))
    _maybe_scope_inode(path, inner)
    _remember_fd(inner, uri, in_root)
    return _traced_file(inner, uri, in_root)


def _patched_builtins_open(file, *args, **kwargs):
    return _open_impl(_ORIG_OPEN, _BASE_OPEN, file, *args, **kwargs)


def _patched_io_open(file, *args, **kwargs):
    return _open_impl(_ORIG_IO_OPEN, _BASE_IO_OPEN, file, *args, **kwargs)


def _patched_os_open(path, flags, *args, **kwargs):
    """Emit a typed fs_op=open event for low-level os.open() calls."""
    if not _INSTALLED or capture_suppressed():
        return _ORIG_OS_OPEN(path, flags, *args, **kwargs)
    didx = get_dataset_idx()
    target = _open_path(path, kwargs.get("dir_fd"))
    in_root = _in_scoped_root(target)
    if not (in_root or _in_region()):
        with suppress_capture():
            fd = _ORIG_OS_OPEN(path, flags, *args, **kwargs)
        _maybe_scope_inode(target, fd)
        return fd
    uri = _uri_for(target)
    fields: dict[str, object] = {
        "storage_level": "fs",
        "fs_op": "open",
        "func": "os.open",
        "pathname": uri,
        "flags": flags,
    }
    if didx is not None:
        fields["idx"] = didx
    fd = _traced_call(fields, lambda: _ORIG_OS_OPEN(path, flags, *args, **kwargs))
    _maybe_scope_inode(target, fd)
    _remember_fd(fd, uri, in_root)
    return fd


# macOS names the path of an fd through fcntl, into a buffer of MAXPATHLEN bytes.
_F_GETPATH = getattr(fcntl, "F_GETPATH", None)
_MAXPATHLEN = 1024


def _fd_path(fd: int) -> str | None:
    """
    Return the local path of an fd, or None.

    Best-effort fd → local path via /proc (Linux) or fcntl F_GETPATH (macOS).
    None on other platforms / closed fds / non-file fds. Costs a syscall or two
    per marker emission — fine at fsync frequency; if pread-heavy paths
    (dcp.load) ever dominate, resolve at open instead.
    """
    try:
        return os.readlink(f"/proc/self/fd/{int(fd)}")
    except OSError:
        pass
    if _F_GETPATH is None:
        return None
    try:
        path = fcntl.fcntl(int(fd), _F_GETPATH, bytes(_MAXPATHLEN))
    except OSError:
        return None
    return os.fsdecode(path.split(b"\0", 1)[0]) or None


def _fd_number(fd) -> int | None:
    """Return the fd number that an os call reads from `fd`: an int, or the fileno() of an object. Else None."""
    if isinstance(fd, int):
        return fd
    try:
        return int(fd.fileno())
    except Exception:
        return None


def _fd_op_fields(op: str, func: str, fd, **extra) -> dict[str, object] | None:
    """
    Return span fields for an fd-level syscall, or None when it is not captured.

    Same gating as the open hooks, applied to the path of the fd, or to the fd itself
    when the path cannot be resolved. A file object gives the path it was opened with,
    as its open and its writes do. The current dataset index is attached when present.
    An `fd` with no fd number is not captured: the os call raises its own error.
    """
    number = _fd_number(fd)
    if number is None:
        return None
    # Prefer the kernel path of the fd. A relative file.name is resolved against the cwd of
    # this call, which can disagree with the path used at open after os.chdir.
    path = _fd_path(number)
    if path is None:
        name = getattr(fd, "name", None)
        if isinstance(name, (str, bytes)):
            path = os.path.realpath(os.fsdecode(name))
    didx = get_dataset_idx()
    if not _should_emit(path if path is not None else number):
        return None
    fields: dict[str, object] = {
        "storage_level": "fs",
        "fs_op": op,
        "func": func,
        "pathname": _uri_for(path),
        "fd": number,
    }
    fields.update(extra)
    if didx is not None:
        fields["idx"] = didx
    return fields


def _patched_os_fsync(fd):
    if not _INSTALLED or capture_suppressed():
        return _ORIG_OS_FSYNC(fd)
    return _traced_call(_fd_op_fields("fsync", "os.fsync", fd), lambda: _ORIG_OS_FSYNC(fd))


def _patched_os_fdatasync(fd):
    if not _INSTALLED or capture_suppressed():
        return _ORIG_OS_FDATASYNC(fd)
    return _traced_call(_fd_op_fields("fdatasync", "os.fdatasync", fd), lambda: _ORIG_OS_FDATASYNC(fd))


def _patched_os_pread(fd, n, offset):
    if not _INSTALLED or capture_suppressed():
        return _ORIG_OS_PREAD(fd, n, offset)
    return _traced_call(
        _fd_op_fields("pread", "os.pread", fd, offset=offset), lambda: _ORIG_OS_PREAD(fd, n, offset), len
    )


def _patched_os_pwrite(fd, data, offset):
    if not _INSTALLED or capture_suppressed():
        return _ORIG_OS_PWRITE(fd, data, offset)
    return _traced_call(
        _fd_op_fields("pwrite", "os.pwrite", fd, offset=offset), lambda: _ORIG_OS_PWRITE(fd, data, offset), int
    )


def _traced_fd(fd) -> tuple[tuple[str, int, int, bool], os.stat_result] | None:
    """Return the table entry and the stat of an fd whose os.open was traced, or None. A stale entry is dropped."""
    entry = _TRACED_FDS.get(fd) if isinstance(fd, int) else None
    if entry is None:
        return None
    try:
        st = os.fstat(fd)
    except OSError:
        return None
    if (st.st_dev, st.st_ino) != entry[1:3]:
        _TRACED_FDS.pop(fd, None)
        return None
    return entry, st


def _traced_fd_fields(op: str, func: str, fd, *, append_offset: bool = False) -> dict[str, object] | None:
    """
    Return span fields for an os call on an fd whose os.open was traced, or None when it is not captured.

    The offset is the position of the fd, or the size of the file for a write to an fd with O_APPEND.
    """
    traced = _traced_fd(fd)
    if traced is None:
        return None
    (uri, _dev, _ino, in_root), st = traced
    if not (in_root or _in_region()):
        return None
    fields: dict[str, object] = {"storage_level": "fs", "fs_op": op, "func": func, "pathname": uri, "fd": fd}
    if op != "close":
        try:
            appends = append_offset and bool(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_APPEND)
            fields["offset"] = st.st_size if appends else os.lseek(fd, 0, os.SEEK_CUR)
        except OSError:
            pass
    didx = get_dataset_idx()
    if didx is not None:
        fields["idx"] = didx
    return fields


def _patched_os_read(fd, n):
    fields = _traced_fd_fields("read", "os.read", fd) if _INSTALLED and not capture_suppressed() else None
    if fields is None:
        return _ORIG_OS_READ(fd, n)
    return _traced_call(fields, lambda: _ORIG_OS_READ(fd, n), len)


def _patched_os_write(fd, data):
    fields = (
        _traced_fd_fields("write", "os.write", fd, append_offset=True)
        if _INSTALLED and not capture_suppressed()
        else None
    )
    if fields is None:
        return _ORIG_OS_WRITE(fd, data)
    return _traced_call(fields, lambda: _ORIG_OS_WRITE(fd, data), int)


def _patched_os_close(fd):
    fields = _traced_fd_fields("close", "os.close", fd) if _INSTALLED and not capture_suppressed() else None
    if isinstance(fd, int):
        _TRACED_FDS.pop(fd, None)
    if fields is None:
        return _ORIG_OS_CLOSE(fd)
    return _traced_call(fields, lambda: _ORIG_OS_CLOSE(fd))


def _patched_os_dup(fd):
    new_fd = _ORIG_OS_DUP(fd)
    entry = _TRACED_FDS.get(fd) if isinstance(fd, int) else None
    if entry is not None:
        _TRACED_FDS[new_fd] = entry
    return new_fd


def install_posix_fallback(
    *, unconditional: bool = False, dataset_root: str | None = None, checkpoint_root: str | None = None
) -> bool:
    """
    Patch the open and fd calls.

    Return True when this call installed the patch, False when it was installed before.
    A repeat call still updates `unconditional` and the roots.
    """
    global _ORIG_OPEN, _ORIG_IO_OPEN, _ORIG_OS_OPEN, _INSTALLED, _UNCONDITIONAL
    global _DATASET_ROOT, _CHECKPOINT_ROOT, _BASE_OPEN, _BASE_IO_OPEN
    global _ORIG_OS_FSYNC, _ORIG_OS_FDATASYNC, _ORIG_OS_PREAD, _ORIG_OS_PWRITE
    global _ORIG_OS_READ, _ORIG_OS_WRITE, _ORIG_OS_CLOSE, _ORIG_OS_DUP
    if not _INSTALLED:
        # Resolve every symbol before mutating config so a missing one leaves no leaked state.
        _ = (os.pread, os.pwrite, os.read, os.write, os.close, os.dup)
    _UNCONDITIONAL = unconditional
    _DATASET_ROOT = os.path.realpath(os.fsdecode(dataset_root)) if dataset_root else None
    _CHECKPOINT_ROOT = os.path.realpath(os.fsdecode(checkpoint_root)) if checkpoint_root else None
    if _INSTALLED:
        return False
    _ORIG_OPEN, open_fresh = _hooks.patch(builtins, "open", _patched_builtins_open, _ORIG_OPEN)
    if open_fresh or _BASE_OPEN is None:
        _BASE_OPEN = _ORIG_OPEN
    _ORIG_IO_OPEN, io_fresh = _hooks.patch(io, "open", _patched_io_open, _ORIG_IO_OPEN)
    if io_fresh or _BASE_IO_OPEN is None:
        _BASE_IO_OPEN = _ORIG_IO_OPEN
    _ORIG_OS_OPEN, _ = _hooks.patch(os, "open", _patched_os_open, _ORIG_OS_OPEN)
    _ORIG_OS_FSYNC, _ = _hooks.patch(os, "fsync", _patched_os_fsync, _ORIG_OS_FSYNC)
    if hasattr(os, "fdatasync"):
        _ORIG_OS_FDATASYNC, _ = _hooks.patch(os, "fdatasync", _patched_os_fdatasync, _ORIG_OS_FDATASYNC)
    _ORIG_OS_PREAD, _ = _hooks.patch(os, "pread", _patched_os_pread, _ORIG_OS_PREAD)
    _ORIG_OS_PWRITE, _ = _hooks.patch(os, "pwrite", _patched_os_pwrite, _ORIG_OS_PWRITE)
    _ORIG_OS_READ, _ = _hooks.patch(os, "read", _patched_os_read, _ORIG_OS_READ)
    _ORIG_OS_WRITE, _ = _hooks.patch(os, "write", _patched_os_write, _ORIG_OS_WRITE)
    _ORIG_OS_CLOSE, _ = _hooks.patch(os, "close", _patched_os_close, _ORIG_OS_CLOSE)
    _ORIG_OS_DUP, _ = _hooks.patch(os, "dup", _patched_os_dup, _ORIG_OS_DUP)
    _INSTALLED = True
    return True


def uninstall_posix_fallback() -> None:
    global _INSTALLED, _UNCONDITIONAL, _DATASET_ROOT, _CHECKPOINT_ROOT, _BASE_OPEN, _BASE_IO_OPEN
    if not _INSTALLED:
        return
    open_status = _hooks.restore(builtins, "open", _patched_builtins_open, _ORIG_OPEN)
    io_status = _hooks.restore(io, "open", _patched_io_open, _ORIG_IO_OPEN)
    _hooks.restore(os, "open", _patched_os_open, _ORIG_OS_OPEN)
    _hooks.restore(os, "fsync", _patched_os_fsync, _ORIG_OS_FSYNC)
    _hooks.restore(os, "fdatasync", _patched_os_fdatasync, _ORIG_OS_FDATASYNC)
    _hooks.restore(os, "pread", _patched_os_pread, _ORIG_OS_PREAD)
    _hooks.restore(os, "pwrite", _patched_os_pwrite, _ORIG_OS_PWRITE)
    _hooks.restore(os, "read", _patched_os_read, _ORIG_OS_READ)
    _hooks.restore(os, "write", _patched_os_write, _ORIG_OS_WRITE)
    _hooks.restore(os, "close", _patched_os_close, _ORIG_OS_CLOSE)
    _hooks.restore(os, "dup", _patched_os_dup, _ORIG_OS_DUP)
    _TRACED_FDS.clear()
    _INSTALLED = False
    _UNCONDITIONAL = False
    _DATASET_ROOT = None
    _CHECKPOINT_ROOT = None
    # Keep _BASE_* when the hook stays under a user wrapper. Clear when removed cleanly or orphaned.
    if open_status != "left":
        _BASE_OPEN = None
    if io_status != "left":
        _BASE_IO_OPEN = None
