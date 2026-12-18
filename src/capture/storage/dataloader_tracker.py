# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Track the current batch_id and the per-worker profile state of a DataLoader.

The per-worker ``profile()`` init function belongs to the pre-spawn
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
records no storage data, and warns: it does not inherit the state of main, also when it enables the capture itself.

A multi-process loader with ``in_order=False`` returns batches in the order they arrive. Its
``consume`` marker takes the ``seq`` of the one task that ``next()`` removed from the task table of
torch, and ``order``, the place of the batch in the order main received them. When ``next()`` removed
no task or more than one (an ``IterableDataset`` that ended in a worker), the marker has neither field.

A worker records storage data only when the patched worker loop runs it, because only that loop ends
its trace files. A worker that forks after the capture is disabled runs the torch loop and writes no
file, so it cannot overwrite the files of the profiled workers.

Limit: the capture can be disabled and enabled again while persistent workers of a loader
are alive. Main and the workers then no longer count the same iterators. Main gives that
loader a new number, so the batches of that loader get no data-return or prefetch edge.

The worker_loop monkey-patch must be installed in the parent process
BEFORE DataLoader spawns its Process objects, because the workers'
``target`` argument captures the function reference at Process setup
time (pre-fork).
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import warnings
import weakref
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Iterator

import torch.profiler
import torch.utils.data._utils.worker as _torch_worker_mod
from torch.profiler import ExecutionTraceObserver, ProfilerActivity
from torch.profiler.profiler import (
    _disable_execution_trace_observer,
    _remove_execution_trace_observer,
)
from torch.utils.data import DataLoader, get_worker_info

from . import _emit, _hooks, marks
from ._emit import emit_batch
from ._state import (
    batch_position,
    process_rank,
    set_batch_id,
    set_worker_capture_on,
    set_worker_id,
    worker_capture_on,
)
from .recipe import recipe_b64

_ORIG_ITER: Any = None
_ORIG_WORKER_LOOP: Any = None
_INSTALLED = False
# Each uninstall adds 1. An iterator made before an uninstall sends nothing after it, also
# when the tracker is installed again: its loader and iterator numbers are of the old cycle.
_GENERATION = 0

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
    """
    Return the number of the loader in this process. The first call on a loader gives it the next number.

    A worker inherits the loaders of main with the numbers of main: it keeps its own numbers in another attribute.
    """
    attribute = "_chakra_capture_loader_number" if get_worker_info() is None else "_chakra_capture_worker_loader_number"
    number = getattr(loader, attribute, None)
    if number is None:
        number = batch_position.loader_count
        batch_position.loader_count += 1
        setattr(loader, attribute, number)
    return number


def _emit_recipe_once_per_window(loader: DataLoader, loader_number: int) -> None:
    """Send the recipe mark of `loader` if this window has none: each window writes its own trace."""
    window = _emit.current_window()
    if getattr(loader, "_chakra_capture_recipe_window", None) == window:
        return
    # recipe_b64: raw JSON quotes would corrupt the host/chrome name.
    emit_batch(dl_kind="recipe", loader=loader_number, recipe_b64=recipe_b64(loader))
    loader._chakra_capture_recipe_window = window


def _wrapped_iter(self: DataLoader):  # noqa: C901 (the methods of the nested iterator class count)
    # Number the loader (0 for the first) and count the iter() calls of this loader (0 for
    # the first). Set both numbers BEFORE the original __iter__ runs. Torch forks the workers
    # inside it, and a forked worker inherits them. A persistent worker adds 1 to the iterator
    # number on each resume (see _IndexQueueSpy), which matches this count.
    if not _INSTALLED:
        # A later wrapper kept the hook in place after the disable: the batches send nothing.
        return _ORIG_ITER(self)
    if self._iterator is None:
        # This iter() makes new workers (or none): they take the numbers below.
        self._chakra_capture_workers_generation = _GENERATION
    elif getattr(self, "_chakra_capture_workers_generation", None) != _GENERATION:
        # The persistent workers are from before a disable. They counted the iter() calls that main did not
        # see while disabled. The loader takes a new number, so its marks pair with no mark of those workers.
        self._chakra_capture_loader_number = None
        self._chakra_capture_workers_generation = _GENERATION
    loader_number = _loader_number(self)
    iterator_number = getattr(self, "_chakra_capture_iterator_count", -1) + 1
    self._chakra_capture_iterator_count = iterator_number
    batch_position.loader = loader_number
    batch_position.iterator = iterator_number
    generation = _GENERATION
    base = _ORIG_ITER(self)
    workers = getattr(base, "_workers", None)
    if workers is not None:
        # finalize_worker_traces waits for these workers: a loader without persistent workers keeps no iterator.
        self._chakra_capture_last_workers = (weakref.ref(base), list(workers))

    class _BatchedIter:
        def __init__(self, inner, loader):
            self._inner = inner
            self._loader = loader
            self._loader_number = loader_number
            self._iterator_number = iterator_number
            self._epoch_seq = -1  # per-epoch batch counter
            self._epoch: int | None = None  # read at the first __next__
            self._iter_window: int | None = None  # the profiler window of the last iter mark
            # A multi-process loader that is not in order can return any task: _rcvd_idx does not tell which.
            self._unordered = loader.num_workers > 0 and not getattr(loader, "in_order", True)

        def __iter__(self):
            return self

        def __len__(self):
            return len(self._inner)

        def __getattr__(self, name):
            # Every other attribute is the one of the torch iterator: _num_yielded, _dataset, _index_sampler.
            if name == "_inner":
                raise AttributeError(name)
            return getattr(self._inner, name)

        def __next__(self):
            if generation != _GENERATION:
                # The capture was disabled after iter(): the batches still come, and nothing is sent.
                return next(self._inner)
            self._epoch_seq += 1
            set_batch_id(self._epoch_seq)
            # A loader without workers fetches inside next(): its produce marker reads
            # these numbers, so set them for this iterator each time (loaders can be used in turn).
            batch_position.loader = self._loader_number
            batch_position.iterator = self._iterator_number
            batch_position.task = self._epoch_seq
            if self._epoch_seq == 0:
                self._epoch = _current_epoch(self._loader)
            if _emit._profiler_active() and self._iter_window != _emit.current_window():
                # Emit on the first __next__ that each profiler window records: construction and iter()
                # usually run before the profiler, a profiler schedule records only its active steps,
                # and each window writes its own trace.
                _emit_recipe_once_per_window(self._loader, self._loader_number)
                emit_batch(
                    dl_kind="iter",
                    loader=self._loader_number,
                    epoch=self._epoch,
                    iterator=self._iterator_number,
                )
                self._iter_window = _emit.current_window()
            pending = set(getattr(self._inner, "_task_info", ())) if self._unordered else set()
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
            # A multi-process loader that is not in order removes the task it returns from
            # _task_info. Its prefetch slot frees in receive order, so the mark also has that order.
            seq: dict[str, int] = {}
            if not self._unordered:
                rcvd_idx = getattr(self._inner, "_rcvd_idx", None)
                seq["seq"] = rcvd_idx - 1 if isinstance(rcvd_idx, int) else self._epoch_seq
            else:
                returned = pending - set(getattr(self._inner, "_task_info", ()))
                if len(returned) == 1:
                    seq = {"seq": returned.pop(), "order": self._epoch_seq}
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

    The wrapper keeps the loader and iterator numbers of its worker, and sets them again on each
    resume and task: a dataset that iterates a loader inside a fetch sets the numbers of that loader.
    """

    __slots__ = ("_queue", "_loader", "_iterator")

    def __init__(self, queue: Any) -> None:
        self._queue = queue
        self._loader = batch_position.loader
        self._iterator = batch_position.iterator

    def get(self, *args: Any, **kwargs: Any) -> Any:
        item = self._queue.get(*args, **kwargs)
        if isinstance(item, _torch_worker_mod._ResumeIteration):
            self._iterator += 1
        elif isinstance(item, tuple):
            batch_position.task = item[0]
        else:
            return item
        batch_position.loader = self._loader
        batch_position.iterator = self._iterator
        return item

    def __getattr__(self, name: str) -> Any:
        return getattr(self._queue, name)


def _patched_worker_loop(*args, **kwargs):  # noqa: C901 (one branch for each kind of worker)
    """
    Run the original worker loop, then finalize the worker's profile state.

    The profile state is finalized BEFORE returning. After the loop returns, PyTorch's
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

    The worker ignores SIGTERM during the four steps. A large trace can take longer than the
    5 s join of the DataLoader shutdown, which then sends SIGTERM, and the torch handler of a
    worker exits at once: the files would stay cut. ``finalize_worker_traces`` waits for the worker.

    Before the loop runs, the index queue argument (the third positional argument
    ``index_queue``, or the keyword) is replaced by an ``_IndexQueueSpy``, and the worker
    capture is turned on, so that ``_WorkerInitFn`` starts a profile. The loader count moves to
    the range of the worker (see ``BatchPosition``): a loader that the dataset iterates in the
    worker must not take the number of a loader that main numbers later.

    Two workers record nothing. Both warn once and leave the worker capture off:

    - A worker in a ``spawn`` or ``forkserver`` child. The module is new there. It runs the original loop,
      or the torch loop when the child did not enable the capture. A child enables it when it imports a main
      module that enables it at module level: the numbers of main did not come to that child.
    - A worker that forked while the main profiler was active. It inherited the main trace
      observer. It disables that observer (never removes it), or it writes into the main host file.
    """
    if _ORIG_WORKER_LOOP is None or _spawned():
        warnings.warn(
            "The storage capture supports only the fork start method: this worker records no storage data.",
            RuntimeWarning,
            stacklevel=2,
        )
        return (_ORIG_WORKER_LOOP or _torch_worker_mod._worker_loop)(*args, **kwargs)
    if not _INSTALLED:
        # A later wrapper kept the hook in place after the disable: the worker records nothing.
        return _ORIG_WORKER_LOOP(*args, **kwargs)
    if _emit._profiler_active():
        with suppress(Exception):
            _disable_execution_trace_observer()
        warnings.warn(
            "This DataLoader worker forked while the profiler was active: it records no storage data. "
            "Call iter(loader) before the profiler starts, and use persistent_workers=True.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        set_worker_capture_on(True)
        # The pids of the live workers differ: the numbers of the loaders of a worker are its own.
        batch_position.loader_count = os.getpid() << 32
        if len(args) > 2:
            args = (*args[:2], _IndexQueueSpy(args[2]), *args[3:])
        elif "index_queue" in kwargs:
            kwargs = {**kwargs, "index_queue": _IndexQueueSpy(kwargs["index_queue"])}
    try:
        return _ORIG_WORKER_LOOP(*args, **kwargs)
    finally:
        with _sigterm_ignored(_WORKER_PROFILE is not None):
            # 1) stop_trace: finalize kineto + disable ET observer; skip stop()
            #    (that path imports inductor).
            try:
                if _WORKER_PROFILE is not None:
                    _WORKER_PROFILE.stop_trace()  # type: ignore[attr-defined]
            except Exception as exc:
                warnings.warn(
                    f"stop_trace of the worker profile failed for {_WORKER_DEVICE_PATH}: {exc!r}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            # 2) export_chrome_trace needs the kineto results that stop_trace set.
            try:
                if _WORKER_PROFILE is not None and _WORKER_DEVICE_PATH is not None:
                    _WORKER_PROFILE.export_chrome_trace(_WORKER_DEVICE_PATH)  # type: ignore[attr-defined]
            except Exception as exc:
                warnings.warn(
                    f"export_chrome_trace failed for {_WORKER_DEVICE_PATH}: {exc!r}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            # 3) Close the host JSON only if this worker registered its own observer.
            #    Removing an inherited one corrupts main's host JSON ("Extra data").
            if _WORKER_PROFILE is not None:
                with suppress(Exception):
                    _disable_execution_trace_observer()
                with suppress(Exception):
                    _remove_execution_trace_observer()


def _spawned() -> bool:
    """
    Return True when the ``spawn`` or ``forkserver`` start method started this process.

    The Process of a context names its start method. The Process of the default context names none: the
    default start method of the parent started it, and the child has the same default. Do not read the
    default first: a ``fork`` worker inherits the default of main, which a ``spawn`` loader can have set.
    """
    process = multiprocessing.current_process()
    if not hasattr(process, "_start_method"):
        return False  # the main process
    method = process._start_method or multiprocessing.get_start_method(allow_none=True)  # type: ignore[attr-defined]
    return method in ("spawn", "forkserver")


@contextmanager
def _sigterm_ignored(active: bool) -> Iterator[None]:
    """Ignore SIGTERM in the block when ``active``. Outside the main thread, which alone sets handlers, do nothing."""
    previous: Any = None
    if active:
        try:
            previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        except ValueError:
            active = False
    try:
        yield
    finally:
        if active:
            # None is a handler that C code set: Python cannot put it back, and the default also ends the process.
            signal.signal(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)


def install_dataloader_tracker() -> bool:
    """
    Patch the DataLoader iterator and the worker loop.

    Return True when this call installed the patch, False when it was installed before.
    """
    global _ORIG_ITER, _ORIG_WORKER_LOOP, _INSTALLED
    if _INSTALLED:
        return False
    _ORIG_ITER, _ = _hooks.patch(DataLoader, "__iter__", _wrapped_iter, _ORIG_ITER)
    _ORIG_WORKER_LOOP, _ = _hooks.patch(_torch_worker_mod, "_worker_loop", _patched_worker_loop, _ORIG_WORKER_LOOP)
    _INSTALLED = True
    return True


def uninstall_dataloader_tracker() -> None:
    global _INSTALLED, _GENERATION
    if not _INSTALLED:
        return
    _hooks.restore(DataLoader, "__iter__", _wrapped_iter, _ORIG_ITER)
    _hooks.restore(_torch_worker_mod, "_worker_loop", _patched_worker_loop, _ORIG_WORKER_LOOP)
    _INSTALLED = False
    _GENERATION += 1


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

    Only a worker that the patched worker loop runs writes files (see ``_patched_worker_loop``).
    In any other worker ``__call__`` returns at once: a worker that forks after the capture is
    disabled would overwrite the files of a profiled worker, and no code would end them.

    The workload must pre-spawn workers (call ``iter(loader)``) BEFORE registering
    main's ETObserver (see the module docstring). Exit cleanup happens in the wrapped
    ``_worker_loop``.

    Defined at module top level so it pickles (closures over locals do not).
    Workers still need the ``fork`` start method: with ``spawn`` or ``forkserver``
    the worker-loop patch is not active in the child, and the worker records no storage data.
    """

    __slots__ = ("_output_dir", "_rank")

    def __init__(self, output_dir: str, rank: int = 0) -> None:
        self._output_dir = output_dir
        # Fallback when the worker cannot resolve a live process_rank (no group, no RANK).
        self._rank = rank

    def __call__(self, worker_id: int) -> None:
        global _WORKER_PROFILE, _WORKER_DEVICE_PATH
        if not worker_capture_on():
            return
        out = Path(self._output_dir)
        out.mkdir(parents=True, exist_ok=True)
        # Prefer a live process_rank so a DataLoader built before init_process_group
        # still names host_rank<R>_… after the group is up (fork inherits the group).
        rank = process_rank()
        if rank is None:
            rank = self._rank
        # Loader/iterator numbers come from the iter() that forked this worker.
        name = f"rank{rank}_l{batch_position.loader}_i{batch_position.iterator}_w{worker_id}.json"
        host_path = out / f"host_{name}"
        device_path = out / f"device_{name}"

        set_worker_id(worker_id)
        marks.scope("rank", rank=rank)

        et = ExecutionTraceObserver()
        et.register_callback(str(host_path))

        prof = torch.profiler.profile(
            activities=[ProfilerActivity.CPU],
            execution_trace_observer=et,
        )
        prof.__enter__()

        # Kept for _patched_worker_loop at worker exit.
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
    # Fallback rank for workers that cannot resolve process_rank at start
    # (no process group yet, no RANK). Prefer live process_rank() in __call__.
    rank = process_rank()
    if rank is None:
        rank = 0
    return _WorkerInitFn(output_dir, rank)


def finalize_worker_traces(loader: DataLoader) -> None:
    """
    Stop the workers of ``loader``, and wait until they finish their trace files.

    A worker writes the end of its host file, and its device file, only when it stops. A persistent
    worker stops only with its loader: call this after the profiler stops and before ``merge_all``.
    The wait has no time limit: the time to write the files grows with the records of the worker.
    The next ``iter(loader)`` starts new workers. A loader without persistent workers stops its
    workers at the end of each epoch, but a worker can still write its files after the epoch: call this
    for that loader too. It stops and waits for the workers of the last ``iter(loader)`` while the capture was on.
    """
    workers = []
    iterator = loader._iterator
    if iterator is not None:
        workers += iterator._workers
        iterator._shutdown_workers()
        loader._iterator = None
    last_iterator, last_workers = getattr(loader, "_chakra_capture_last_workers", None) or (lambda: None, [])
    loader._chakra_capture_last_workers = None
    last = last_iterator()
    if last is not None:
        last._shutdown_workers()
    workers += last_workers
    # The shutdown waits 5 s for each worker, then sends SIGTERM, which a worker ignores while it writes.
    for worker in workers:
        worker.join()
