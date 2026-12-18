# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Wraps Dataset.__getitem__ to emit a ``batch|dl_kind=getitem|idx=...`` region.

The region uses ``batch_region`` (spanning context manager) — the inner
``self._inner[idx]`` call runs INSIDE the region, so any nested ``open``/
``read``/``close`` events emitted by ``posix_fallback`` or the file proxy
become descendants in the ET dep graph (their ``ctrl_deps`` point at this
node). A converter can read these regions as dataloader data operations.

A dataset with ``__getitems__`` fetches a whole batch in one call, and the loader
calls it instead of ``__getitem__``. Its wrapper calls it too, in one region with the
first index of the batch as ``idx`` and the batch size as ``count``.
"""

from __future__ import annotations

import contextlib
import operator

from torch.utils.data import Dataset, IterableDataset, StackDataset, Subset, get_worker_info

from . import marks
from ._emit import batch_region
from ._state import capture_suppressed, get_dataset_idx, get_worker_id, set_dataset_idx


class _WrappedDataset(Dataset):
    def __init__(self, inner: Dataset):
        self._inner = inner

    def __len__(self):
        return len(self._inner)  # type: ignore[arg-type]

    def __getattr__(self, name):
        # A dunder stays on the wrapper: pickle looks up __setstate__ before __init__ has set _inner.
        if name == "_inner" or (name.startswith("__") and name.endswith("__")):
            raise AttributeError(name)
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        # A private name stays on the wrapper. Any other is set on the dataset, whose code reads it.
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)

    def __getitem__(self, idx):
        return self._fetch(idx, lambda: self._inner[idx], "__getitem__")

    def _fetch(self, idx, call, method: str, **fields):
        from . import enable  # enable imports this module, through dataloader_tracker and recipe

        # A wrapped dataset can hold another one (Subset of a wrapped dataset): only the outer sample gets a region.
        if capture_suppressed() or not enable._ENABLED or get_dataset_idx() is not None:
            return call()
        # A sampler can give an integer that is not an int (a 0-d tensor): the trace gets the int. A bool stays a key.
        if not isinstance(idx, bool):
            with contextlib.suppress(TypeError):
                idx = operator.index(idx)
        set_dataset_idx(idx)
        func = f"{type(self._inner).__name__}.{method}"
        # A worker that the capture worker_init_fn did not start has only the worker info of torch.
        # -1 is the main process (a loader without workers).
        worker_id = get_worker_id()
        if worker_id is None:
            info = get_worker_info()
            worker_id = -1 if info is None else info.id
        marks.enter("getitem", idx, worker_id=worker_id)
        try:
            with batch_region(dl_kind="getitem", idx=idx, **fields, worker_id=worker_id, func=func):
                return call()
        finally:
            marks.exit("getitem", idx, worker_id=worker_id)
            set_dataset_idx(None)


class _WrappedBatchedDataset(_WrappedDataset):
    def __getitems__(self, indices):
        if len(indices) == 0:
            return self._inner.__getitems__(indices)
        return self._fetch(indices[0], lambda: self._inner.__getitems__(indices), "__getitems__", count=len(indices))


def _fetches_batches(ds: Dataset) -> bool:
    """
    Return True when `ds` has its own __getitems__. A Subset or a StackDataset has one when a dataset in it has.

    A subclass of Subset or StackDataset can define its own __getitems__, so only the classes themselves look inside.
    """
    if type(ds) is Subset:
        return _fetches_batches(ds.dataset)
    if type(ds) is StackDataset:
        datasets = ds.datasets.values() if isinstance(ds.datasets, dict) else ds.datasets
        return any(_fetches_batches(d) for d in datasets)
    return callable(getattr(ds, "__getitems__", None))


def wrap_dataset(ds: Dataset) -> Dataset:
    """
    Return a wrapper around `ds` that announces each __getitem__ to the trace while the capture is enabled.

    The wrapper gives the other attributes of `ds`, and sets the public ones on `ds`. It has a
    __getitems__ when `ds` has one. A Subset and a StackDataset always have one, which calls __getitem__
    for each index when no dataset in them has one: their wrapper then has none, so that each sample gets
    its own region. A subclass of them keeps its __getitems__. An IterableDataset has no __getitem__, and
    a wrapped dataset has its wrapper: each comes back as it is.
    """
    if isinstance(ds, (IterableDataset, _WrappedDataset)):
        return ds
    if _fetches_batches(ds):
        return _WrappedBatchedDataset(ds)
    return _WrappedDataset(ds)
