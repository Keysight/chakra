# Copyright (c) 2026 Keysight Technologies, Inc.

import threading

from chakra.src.capture.storage._state import (
    capture_suppressed,
    get_batch_id,
    get_dataset_idx,
    set_batch_id,
    set_dataset_idx,
    suppress_capture,
)


def test_batch_id_default_is_none():
    assert get_batch_id() is None


def test_set_and_get_batch_id():
    set_batch_id(7)
    assert get_batch_id() == 7
    set_batch_id(None)
    assert get_batch_id() is None


def test_dataset_idx_default_is_none():
    assert get_dataset_idx() is None


def test_set_and_get_dataset_idx():
    set_dataset_idx(42)
    try:
        assert get_dataset_idx() == 42
    finally:
        set_dataset_idx(None)


def test_suppress_capture_is_a_context_manager():
    assert capture_suppressed() is False
    with suppress_capture():
        assert capture_suppressed() is True
    assert capture_suppressed() is False


def test_state_is_thread_local():
    # set in a worker thread should not affect main thread's view
    set_batch_id(1)
    assert get_batch_id() == 1

    seen_in_worker: list = []

    def worker():
        seen_in_worker.append(get_batch_id())
        set_batch_id(99)
        seen_in_worker.append(get_batch_id())

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert seen_in_worker == [None, 99]
    assert get_batch_id() == 1
    set_batch_id(None)
