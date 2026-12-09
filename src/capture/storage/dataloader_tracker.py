# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Track the current batch_id and the per-worker profile state of a DataLoader.

Tracks current batch_id by wrapping DataLoader.__iter__, and provides
the per-worker ``profile()`` init function used by the pre-spawn
architecture (each worker gets its own host trace + chrome trace).

Two coupled monkey-patches are installed by ``install_dataloader_tracker``:

1. ``DataLoader.__iter__`` — wraps the iterator so each ``__next__`` sets
   the thread-local ``batch_id``. It also numbers the batches for the
   ``iter`` and ``consume`` markers: the loader number is the order in which
   this process first called ``iter()`` on its loaders, the iterator number counts
   the ``iter()`` calls on the loader, and the seq is the task index that torch
   gave to the batch in that iterator. Every mark carries the loader number, so
   two loaders in one process do not share keys.
2. ``torch.utils.data._utils.worker._worker_loop`` — wraps the worker
   loop function. It replaces the index queue of the worker with a thin
   wrapper (``_IndexQueueSpy``) that records in ``_state`` the iterator number and
   the task index of each task, so that the ``produce`` marker carries the
   same numbers as the ``consume`` marker of main. The index queue wrapper only
   reports these numbers. The worker-loop wrapper flushes the worker's ETObserver
   via the C primitives ``_disable_..._observer`` + ``_remove_..._observer`` BEFORE
   the worker process exits. This is necessary because PyTorch's
   DataLoader worker harness calls ``os._exit()`` after ``_worker_loop``
   returns, which bypasses Python's ``atexit`` handlers — so we can't
   use ``atexit`` for finalization.

Limit: a worker that forks while the main profiler is active records no storage data, and warns.
Its host trace would write into the main trace file. The fix is to call ``iter(loader)`` before the
profiler starts and to use ``persistent_workers=True``. The workers must be created before the trace
observer is registered. A worker that forks after the observer is registered, but before the profiler
records (for example in the wait step of a profiler schedule), is not detected and can damage the main
trace file. A ``spawn`` or ``forkserver`` worker also
records no storage data, and warns: the worker-loop patch is not active in its process.

Limit: a multi-process loader with ``in_order=False`` returns batches in the order they arrive.
Its ``consume`` marker has no ``seq``, and the merge sets no data-return edge on it.

Limit: the capture can be disabled and enabled again while persistent workers of a loader
are alive. Main and the workers then no longer count the same iterators, so the batches
of that loader get no data-return edge.

The worker_loop monkey-patch must be installed in the parent process
BEFORE DataLoader spawns its Process objects, because the workers'
``target`` argument captures the function reference at Process setup
time (pre-fork).
"""

from __future__ import annotations

import os
import warnings
from contextlib import suppress
from pathlib import Path
from typing import Any

import torch.profiler
import torch.utils.data._utils.worker as _torch_worker_mod
from torch.profiler import ExecutionTraceObserver, ProfilerActivity
from torch.profiler.profiler import (
    _disable_execution_trace_observer,
    _remove_execution_trace_observer,
)
from torch.utils.data import DataLoader

from . import _emit, marks
from ._emit import emit_batch
from ._state import (
    batch_position,
    get_rank,
    set_batch_id,
    set_worker_capture_off,
    set_worker_id,
    worker_capture_off,
)
from .recipe import recipe_b64

_ORIG_ITER: Any = None
_ORIG_WORKER_LOOP: Any = None
_INSTALLED = False

# Per-worker-process state, set by _WorkerInitFn.__call__ at the start
# of each worker process. Read by _patched_worker_loop just before the
# worker exits so we can flush the ETObserver and export the kineto
# chrome trace.
_WORKER_PROFILE: object | None = None
_WORKER_DEVICE_PATH: str | None = None


def _current_epoch(loader: DataLoader) -> int:
    """
    Epoch for the iter marker.

    DistributedSampler tracks the epoch via set_epoch (the rebuildable case). For
    any other sampler fall back to a per-loader iter index so the marker
    still carries an int epoch.
    """
    epoch = getattr(loader.sampler, "epoch", None)
    if isinstance(epoch, int):
        return epoch
    idx = getattr(loader, "_chakra_capture_iter_index", -1) + 1
    loader._chakra_capture_iter_index = idx
    return idx


def _loader_number(loader: DataLoader) -> int:
    """Return the number of the loader in this process. The first call on a loader gives it the next number."""
    number = getattr(loader, "_chakra_capture_loader_number", None)
    if number is None:
        number = batch_position.loader_count
        batch_position.loader_count += 1
        loader._chakra_capture_loader_number = number
    return number


def _wrapped_iter(self: DataLoader):
    # Number the loader (0 for the first) and count the iter() calls of this loader (0 for
    # the first). Set both numbers BEFORE the original __iter__ runs. Torch forks the workers
    # inside it, and a forked worker inherits them. A persistent worker adds 1 to the iterator
    # number on each resume (see _IndexQueueSpy), which matches this count.
    loader_number = _loader_number(self)
    iterator_number = getattr(self, "_chakra_capture_iterator_count", -1) + 1
    self._chakra_capture_iterator_count = iterator_number
    batch_position.loader = loader_number
    batch_position.iterator = iterator_number
    base = _ORIG_ITER(self)

    class _BatchedIter:
        def __init__(self, inner, loader):
            self._inner = inner
            self._loader = loader
            self._loader_number = loader_number
            self._iterator_number = iterator_number
            self._epoch_seq = -1  # per-epoch batch counter; drives the iter trigger
            # A multi-process loader that is not in order can return any task: its consume mark has no seq.
            self._unordered = loader.num_workers > 0 and not getattr(loader, "in_order", True)

        def __iter__(self):
            return self

        def __next__(self):
            self._epoch_seq += 1
            set_batch_id(self._epoch_seq)
            # A loader without workers fetches inside next(): its produce marker reads
            # these numbers, so set them for this iterator each time (loaders can be used in turn).
            batch_position.loader = self._loader_number
            batch_position.iterator = self._iterator_number
            batch_position.task = self._epoch_seq
            if self._epoch_seq == 0:
                # Recipe + iter markers ride the first __next__ rather than loader
                # construction or iter(): the loader is typically built (and its
                # workers pre-spawned) before the main profiler/observer is active,
                # so a record_function emitted there would not be captured. The
                # first __next__ is the earliest point the loader runs under the
                # live observer. Recipe is one-shot per loader; iter is per epoch --
                # the per-epoch _epoch_seq==0 (a fresh iterator per epoch) is what
                # makes iter fire once each epoch.
                # A warm-up epoch before the profiler does not use up the recipe: it waits for a profiler.
                if not getattr(self._loader, "_chakra_capture_recipe_emitted", False) and _emit._profiler_active():
                    # recipe_b64 returns base64 (not raw JSON): the name is serialized
                    # unescaped into the host/chrome trace JSON, and JSON's '"' would
                    # corrupt them.
                    emit_batch(dl_kind="recipe", loader=self._loader_number, recipe_b64=recipe_b64(self._loader))
                    self._loader._chakra_capture_recipe_emitted = True
                emit_batch(
                    dl_kind="iter",
                    loader=self._loader_number,
                    epoch=_current_epoch(self._loader),
                    iterator=self._iterator_number,
                )
            try:
                item = next(self._inner)
            except StopIteration:
                set_batch_id(None)
                raise
            # The consume seq is the task index of the batch that next() returned, the
            # same index the worker read from its queue. A multi-process iterator
            # increases _rcvd_idx by 1 when it returns an in-order task, so the task
            # is _rcvd_idx - 1 (an iterable dataset that ended in a worker can skip
            # task indexes). Without an integer _rcvd_idx, the batch count is the task index.
            # A multi-process loader that is not in order can return any task, and
            # _rcvd_idx does not tell which one: the mark then has no seq.
            seq: dict[str, int] = {}
            if not self._unordered:
                rcvd_idx = getattr(self._inner, "_rcvd_idx", None)
                seq["seq"] = rcvd_idx - 1 if isinstance(rcvd_idx, int) else self._epoch_seq
            emit_batch(dl_kind="consume", loader=self._loader_number, iterator=self._iterator_number, **seq)
            return item

    return _BatchedIter(base, self)


class _IndexQueueSpy:
    """
    Wrap the index queue of a worker. Record in ``_state.batch_position`` the numbers of each task.

    The worker loop only calls ``index_queue.get(timeout=...)``. An item is ``None``
    (stop), a ``_ResumeIteration`` (a persistent worker starts a new iterator), or a
    tuple ``(task index, batch indexes)``. ``get`` returns the item as it is. Every
    other attribute goes to the real queue.
    """

    __slots__ = ("_queue",)

    def __init__(self, queue: Any) -> None:
        self._queue = queue

    def get(self, *args: Any, **kwargs: Any) -> Any:
        item = self._queue.get(*args, **kwargs)
        if isinstance(item, _torch_worker_mod._ResumeIteration):
            batch_position.iterator += 1
        elif isinstance(item, tuple):
            batch_position.task = item[0]
        return item

    def __getattr__(self, name: str) -> Any:
        return getattr(self._queue, name)


def _patched_worker_loop(*args, **kwargs):
    """
    Run the original worker loop, then finalize the worker's profile state.

    Invoke the original worker loop, then finalize the worker's
    profile state BEFORE returning. After the loop returns, PyTorch's
    DataLoader harness calls ``os._exit()`` which skips Python
    ``atexit``, so this wrapper is the last reliable moment we have to
    flush the host JSON and export the kineto chrome trace.

    Order:
      1. ``prof.stop_trace`` — finalizes kineto and disables the ET observer.
      2. ``prof.export_chrome_trace`` — kineto-side dump to
         ``device_rank<R>_l<L>_i<I>_w<W>.json``. C-level; doesn't import
         inductor.
      3. ``_disable_execution_trace_observer`` — flips C state.
      4. ``_remove_execution_trace_observer`` — closes the host JSON
         (writes process-root node + finish_ts + closing brackets).

    We deliberately DO NOT call ``prof.__exit__`` here because that
    invokes ``ExecutionTraceObserver.unregister_callback`` which
    imports ``torch._inductor.codecache`` (slow on first load,
    routinely > DataLoader's 5s join timeout → worker SIGTERM →
    truncated host JSON). Calling the C primitives directly is faster
    and matches what unregister_callback does after stripping the
    inductor side-effects we don't need.

    Each step is independently try/excepted so a failure in one
    doesn't stop the others. A failure in ``stop_trace`` or ``export_chrome_trace``
    (steps 1 and 2) is a warning that names the step, the device file and the error.
    A failure in the disable or remove step (3 and 4) stays silent.

    Before the loop runs, the index queue argument (the third positional argument
    ``index_queue``, or the keyword) is replaced by an ``_IndexQueueSpy``.

    Two workers record nothing. Both warn once and turn the worker capture off, so that
    ``_WorkerInitFn`` starts no profile:

    - A worker in a ``spawn`` or ``forkserver`` child. The module is new there and has no
      original loop. It runs the torch loop, which is the original in that child.
    - A worker that forked while the main profiler was active. It inherited the main trace
      observer. It disables that observer (never removes it), or it writes into the main host file.
    """
    if _ORIG_WORKER_LOOP is None:
        set_worker_capture_off(True)
        warnings.warn(
            "The storage capture supports only the fork start method: this worker records no storage data.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _torch_worker_mod._worker_loop(*args, **kwargs)
    if _emit._profiler_active():
        with suppress(Exception):
            _disable_execution_trace_observer()
        set_worker_capture_off(True)
        warnings.warn(
            "This DataLoader worker forked while the profiler was active: it records no storage data. "
            "Call iter(loader) before the profiler starts, and use persistent_workers=True.",
            RuntimeWarning,
            stacklevel=2,
        )
    elif len(args) > 2:
        args = (*args[:2], _IndexQueueSpy(args[2]), *args[3:])
    elif "index_queue" in kwargs:
        kwargs = {**kwargs, "index_queue": _IndexQueueSpy(kwargs["index_queue"])}
    try:
        return _ORIG_WORKER_LOOP(*args, **kwargs)
    finally:
        # 1) stop_trace finalizes kineto (sets prof.profiler.kineto_results
        #    via the autograd-profile's __exit__) AND disables the ET
        #    observer, but does NOT call unregister_callback (the slow
        #    inductor-importing path). That's the high-level stop()'s
        #    job, which we deliberately skip.
        try:
            if _WORKER_PROFILE is not None:
                _WORKER_PROFILE.stop_trace()  # type: ignore[attr-defined]
        except Exception as exc:
            warnings.warn(
                f"stop_trace of the worker profile failed for {_WORKER_DEVICE_PATH}: {exc!r}",
                RuntimeWarning,
                stacklevel=2,
            )
        # 2) Now kineto_results is set; export_chrome_trace can save it.
        try:
            if _WORKER_PROFILE is not None and _WORKER_DEVICE_PATH is not None:
                _WORKER_PROFILE.export_chrome_trace(_WORKER_DEVICE_PATH)  # type: ignore[attr-defined]
        except Exception as exc:
            warnings.warn(
                f"export_chrome_trace failed for {_WORKER_DEVICE_PATH}: {exc!r}",
                RuntimeWarning,
                stacklevel=2,
            )
        # 3) Finalize the host JSON via C primitives (writes closing
        #    brackets, releases ObserverManager singleton) — ONLY when this
        #    worker registered its OWN observer (make_worker_init_fn ran).
        #    A worker that merely INHERITED the main process's observer via
        #    fork — e.g. a framework that builds its own DataLoader without our
        #    worker_init_fn (NeMo/Megatron use num_workers>0) while the main
        #    process armed an ETObserver before the fork — must NOT call these:
        #    disabling/removing the inherited observer dumps it into the MAIN
        #    process's host JSON, appending a second partial trace after the
        #    main process's own dump, which fails to parse ("Extra data").
        #    The main process finalizes its observer itself.
        if _WORKER_PROFILE is not None:
            with suppress(Exception):
                _disable_execution_trace_observer()
            with suppress(Exception):
                _remove_execution_trace_observer()


def install_dataloader_tracker() -> bool:
    """
    Patch the DataLoader iterator and the worker loop.

    Return True when this call installed the patch, False when it was installed before.
    """
    global _ORIG_ITER, _ORIG_WORKER_LOOP, _INSTALLED
    if _INSTALLED:
        return False
    _ORIG_ITER = DataLoader.__iter__
    _ORIG_WORKER_LOOP = _torch_worker_mod._worker_loop
    DataLoader.__iter__ = _wrapped_iter  # type: ignore[assignment]
    _torch_worker_mod._worker_loop = _patched_worker_loop  # type: ignore[assignment]
    _INSTALLED = True
    return True


def uninstall_dataloader_tracker() -> None:
    global _INSTALLED
    if not _INSTALLED:
        return
    DataLoader.__iter__ = _ORIG_ITER  # type: ignore[assignment]
    _torch_worker_mod._worker_loop = _ORIG_WORKER_LOOP  # type: ignore[assignment]
    _INSTALLED = False


class _WorkerInitFn:
    """
    Picklable callable run once per DataLoader worker process.

    Each worker enters its own ``torch.profiler.profile()`` context with
    its own ``ExecutionTraceObserver`` writing to ``host_rank<R>_l<L>_i<I>_w<W>.json``.
    ``L`` is the loader number and ``I`` the iterator number of the ``iter()`` call that forked
    the worker (see ``_wrapped_iter``), so two loaders never share a file name.
    The profiler records CPU activity only; the wrapped ``_worker_loop``
    exports its kineto chrome trace to ``device_rank<R>_l<L>_i<I>_w<W>.json`` when
    the worker exits, and the merge takes the worker nodes' ``ts`` and
    duration from it.

    A worker that records no storage data (see ``_patched_worker_loop``) writes no file:
    ``__call__`` returns at once.

    For this to register cleanly, the workload must pre-spawn workers
    (call ``iter(loader)``) BEFORE registering main's ETObserver:
    workers fork with empty C state and each registers in its own
    process; main then registers its own observer and the C-state
    inheritance issue is sidestepped.

    Worker exit cleanup happens in the wrapped ``_worker_loop`` (set
    up by ``install_dataloader_tracker``); that wrapper flushes the
    ETObserver via C primitives before the worker process exits via
    ``os._exit()``. We do NOT use ``atexit`` because PyTorch's worker
    harness skips Python atexit handlers.

    Defined at module top level so it pickles (closures over locals do not).
    Workers still need the ``fork`` start method: with ``spawn`` or ``forkserver``
    the worker-loop patch is not active in the child, and the worker records no storage data.
    """

    __slots__ = ("_output_dir", "_rank")

    def __init__(self, output_dir: str, rank: int = 0) -> None:
        self._output_dir = output_dir
        # Rank captured in the MAIN process (see make_worker_init_fn). A forked
        # worker loses the rank_tracker thread-local, so get_rank() is None here
        # — using the captured value keeps the worker's host JSON labeled with
        # its true rank instead of defaulting to 0 on non-zero ranks.
        self._rank = rank

    def __call__(self, worker_id: int) -> None:
        global _WORKER_PROFILE, _WORKER_DEVICE_PATH
        if worker_capture_off():
            return
        out = Path(self._output_dir)
        out.mkdir(parents=True, exist_ok=True)
        rank = self._rank
        # The worker inherited the loader number and the iterator number from the iter() call that forked it.
        name = f"rank{rank}_l{batch_position.loader}_i{batch_position.iterator}_w{worker_id}.json"
        host_path = out / f"host_{name}"
        device_path = out / f"device_{name}"

        # Make worker_id available to _emit so the worker's
        # chakra_global_metadata region carries it.
        set_worker_id(worker_id)

        marks.scope("rank", rank=rank)  # Register this worker process's global rank with the mark listeners

        et = ExecutionTraceObserver()
        et.register_callback(str(host_path))

        prof = torch.profiler.profile(
            activities=[ProfilerActivity.CPU],
            execution_trace_observer=et,
        )
        prof.__enter__()

        # Held alive for the worker's lifetime; read by
        # _patched_worker_loop just before the worker process exits.
        _WORKER_PROFILE = prof
        _WORKER_DEVICE_PATH = str(device_path)


def make_worker_init_fn(output_dir: str | None):
    """
    Return a callable suitable for ``DataLoader(worker_init_fn=...)``.

    The returned callable, when invoked at worker start, enters a
    per-worker ``profile()`` context writing the host JSON to
    ``<output_dir>/host_rank<R>_l<L>_i<I>_w<W>.json`` and, at worker exit, the
    CPU-only kineto chrome trace to ``<output_dir>/device_rank<R>_l<L>_i<I>_w<W>.json``.

    REQUIREMENT: the workload MUST pre-spawn workers via
    ``iter(loader)`` BEFORE registering main's ETObserver, otherwise
    workers inherit main's C-level observer state and their own
    registration is silently rejected by PyTorch's
    ``_add_execution_trace_observer``.

    REQUIREMENT: ``install_dataloader_tracker()`` must be in effect
    (it is, when ``enable_storage_capture()`` is in scope) — the
    worker_loop wrapper installed there is what finalizes the worker's
    ETObserver before the worker exits.

    Pass ``output_dir=None`` to get back ``None`` (matches DataLoader's
    default — no init_fn).
    """
    if output_dir is None:
        return None
    # Capture the rank NOW, in the main process, where the rank_tracker
    # thread-local is valid. Fall back to torchrun's RANK env (inherited
    # across fork) and finally 0 for single-rank runs.
    rank = get_rank()
    if rank is None:
        rank = int(os.environ.get("RANK", "0"))
    return _WorkerInitFn(output_dir, rank)
