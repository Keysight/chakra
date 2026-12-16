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

from torch.utils.data import Dataset, IterableDataset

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

        if capture_suppressed() or not enable._ENABLED:
            return call()
        # A wrapped dataset can hold another one: the index of the outer sample comes back after the inner call.
        outer_idx = get_dataset_idx()
        set_dataset_idx(idx)
        func = f"{type(self._inner).__name__}.{method}"
        # -1 is the main process (a loader without workers).
        wid = get_worker_id()
        worker_id = -1 if wid is None else wid
        marks.enter("getitem", idx, worker_id=worker_id)
        try:
            with batch_region(dl_kind="getitem", idx=idx, **fields, worker_id=worker_id, func=func):
                return call()
        finally:
            marks.exit("getitem", idx, worker_id=worker_id)
            set_dataset_idx(outer_idx)


class _WrappedBatchedDataset(_WrappedDataset):
    def __getitems__(self, indices):
        if len(indices) == 0:
            return self._inner.__getitems__(indices)
        return self._fetch(indices[0], lambda: self._inner.__getitems__(indices), "__getitems__", count=len(indices))


def wrap_dataset(ds: Dataset) -> Dataset:
    """
    Return a wrapper around `ds` that announces each __getitem__ to the trace while the capture is enabled.

    The wrapper gives the other attributes of `ds`, and sets the public ones on `ds`. It has a
    __getitems__ when `ds` has one. An IterableDataset has no __getitem__: it comes back as it is.
    """
    if isinstance(ds, IterableDataset):
        return ds
    if callable(getattr(ds, "__getitems__", None)):
        return _WrappedBatchedDataset(ds)
    return _WrappedDataset(ds)
