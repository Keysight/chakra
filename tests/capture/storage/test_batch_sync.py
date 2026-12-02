# Copyright (c) 2026 Keysight Technologies, Inc.

"""Tests for the worker-side batch_produce marker (chakra.src.capture.storage.batch_sync).

The worker fetch region is emitted canonical at its source: a batch_produce marker
carrying the GLOBAL round-robin batch index and the owning worker_id (no rename at
merge time).
"""

from __future__ import annotations

import chakra.src.capture.storage.batch_sync as batch_sync


class _FakeWorkerInfo:
    def __init__(self, wid: int, num_workers: int):
        self.id = wid
        self.num_workers = num_workers


def test_produce_marker_encodes_global_round_robin_seq(monkeypatch):
    # Worker 1 of 4: its wseq-th fetch is global batch wseq*4 + 1.
    monkeypatch.setattr(batch_sync, "get_worker_info", lambda: _FakeWorkerInfo(1, 4))
    monkeypatch.setattr(batch_sync, "_WORKER_SEQ", 0)
    names = [batch_sync._produce_marker() for _ in range(3)]
    assert names == [
        "batch|dl_kind=produce|seq=1|worker_id=1",
        "batch|dl_kind=produce|seq=5|worker_id=1",
        "batch|dl_kind=produce|seq=9|worker_id=1",
    ]


def test_produce_marker_single_process(monkeypatch):
    # No worker info (num_workers=0): the main process fetches -> worker -1, seq == counter.
    monkeypatch.setattr(batch_sync, "get_worker_info", lambda: None)
    monkeypatch.setattr(batch_sync, "_WORKER_SEQ", 0)
    names = [batch_sync._produce_marker() for _ in range(2)]
    assert names == [
        "batch|dl_kind=produce|seq=0|worker_id=-1",
        "batch|dl_kind=produce|seq=1|worker_id=-1",
    ]
