# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Capture the DataLoader worker->main batch handoff for the trace.

Multi-process DataLoader assigns batches to workers in round-robin order: batch
``K`` is fetched by worker ``K mod num_workers``. Main puts the batch index on an
``index_queue``; the assigned worker reads it, runs ``fetcher.fetch(indices)``,
and puts the result on a ``data_queue``. The hand-off is invisible to
``ExecutionTraceObserver`` because each side records into its own host JSON.

One monkey-patch makes the worker side visible: wrapping the fetcher's fetch call
with a batch_produce region

    ``batch|dl_kind=produce|seq=<K>|worker_id=<W>``

where ``<K>`` is the GLOBAL batch index this fetch produces -- a worker fetches
round-robin, so its ``wseq``-th fetch is global batch ``wseq*num_workers + W``,
the same global index the main-side ``consume`` marker (dataloader_tracker)
carries.

trace_merge pairs each ``consume[K]`` with ``produce[K]`` after merging the
per-process host JSONs and sets ``inter_thread_dep`` so the chakra ET shows the
IPC causality. ``consume`` is the main-side batch node, so the pairing anchors
on it directly.
"""

from __future__ import annotations

import os
from typing import Any

import torch.utils.data._utils.fetch as _fetch_mod
from torch.profiler import record_function
from torch.utils.data import get_worker_info

from ._patterns import KIND_BATCH, encode


def _maybe_wrap_fetcher_dataset(fetcher) -> None:
    """
    Wrap the fetcher's dataset in place, if the opt-in environment variable is set.

    Opt-in (``CHAKRA_CAPTURE_STORAGE_WRAP_FETCHER_DATASET``): wrap the fetcher's
    dataset in-place so each ``__getitem__`` emits the per-sample marker +
    ``batch|func=…__getitem__`` region. For frameworks that build the dataset
    internally and never call ``wrap_dataset`` (NeMo/Megatron): the marker makes
    the page faults raised *inside* an eager ``__getitem__`` (e.g. Megatron's
    ``torch.from_numpy(text)`` copy of the mmap'd tokens) attributable to that
    getitem, so block/page events link to the dataloader instead of only to the
    process root node that ExecutionTraceObserver writes. Idempotent; no-op for workloads that already
    ``wrap_dataset`` (their dataset is already a ``_WrappedDataset``).
    """
    if not os.environ.get("CHAKRA_CAPTURE_STORAGE_WRAP_FETCHER_DATASET"):
        return
    from .dataset_wrapper import _WrappedDataset, wrap_dataset

    ds = getattr(fetcher, "dataset", None)
    if ds is None or isinstance(ds, _WrappedDataset):
        return
    fetcher.dataset = wrap_dataset(ds)


_INSTALLED = False
_ORIG_MAP_FETCH: Any = None
_ORIG_ITER_FETCH: Any = None

# Process-local per-worker fetch counter. Survives across DataLoader iterators
# within the same worker process, so combined with num_workers it yields the
# global (cumulative) batch index -- see _produce_marker.
_WORKER_SEQ = 0


def _produce_marker() -> str:
    """
    Return the batch_produce marker for this worker's next fetch.

    It is dl_kind=produce with the GLOBAL batch index it produces and the owning worker_id.

    A worker fetches batches round-robin, so its ``wseq``-th fetch (the per-worker
    counter ``_WORKER_SEQ``) is global batch ``wseq*num_workers + worker_id`` --
    the index computed here from ``get_worker_info()``, matching the main-side
    consume seq the merge pairs it with.  Single-process (no worker info): the
    global index is just the fetch counter, and worker_id is -1, the main process.
    """
    global _WORKER_SEQ
    wseq = _WORKER_SEQ
    _WORKER_SEQ += 1
    info = get_worker_info()
    if info is None:
        global_seq, wid = wseq, -1
    else:
        global_seq, wid = wseq * info.num_workers + info.id, info.id
    return encode(KIND_BATCH, dl_kind="produce", seq=global_seq, worker_id=wid)


def _patched_map_fetch(self, possibly_batched_index):
    _maybe_wrap_fetcher_dataset(self)
    with record_function(_produce_marker()):
        return _ORIG_MAP_FETCH(self, possibly_batched_index)


def _patched_iter_fetch(self, possibly_batched_index):
    _maybe_wrap_fetcher_dataset(self)
    with record_function(_produce_marker()):
        return _ORIG_ITER_FETCH(self, possibly_batched_index)


def install() -> bool:
    """
    Install the fetcher monkey-patches (map + iterable).

    Return True when this call installed them, False when they were installed before.
    """
    global _INSTALLED, _ORIG_MAP_FETCH, _ORIG_ITER_FETCH
    if _INSTALLED:
        return False
    _ORIG_MAP_FETCH = _fetch_mod._MapDatasetFetcher.fetch
    _ORIG_ITER_FETCH = _fetch_mod._IterableDatasetFetcher.fetch
    _fetch_mod._MapDatasetFetcher.fetch = _patched_map_fetch
    _fetch_mod._IterableDatasetFetcher.fetch = _patched_iter_fetch
    _INSTALLED = True
    return True


def uninstall() -> None:
    """Restore the patched methods. Idempotent."""
    global _INSTALLED
    if not _INSTALLED:
        return
    _fetch_mod._MapDatasetFetcher.fetch = _ORIG_MAP_FETCH
    _fetch_mod._IterableDatasetFetcher.fetch = _ORIG_ITER_FETCH
    _INSTALLED = False
