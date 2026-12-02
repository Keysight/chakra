# Copyright (c) 2026 Keysight Technologies, Inc.

"""Tests for rank_tracker — wraps torch.distributed.init_process_group
and destroy_process_group to maintain a thread-local rank/world_size
that storage events pick up.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch.distributed as dist
from chakra.src.capture.storage import rank_tracker
from chakra.src.capture.storage._state import get_rank, get_world_size


@pytest.fixture(autouse=True)
def _ensure_uninstalled():
    rank_tracker.uninstall_rank_tracker()
    yield
    rank_tracker.uninstall_rank_tracker()


def test_install_is_idempotent():
    rank_tracker.install_rank_tracker()
    rank_tracker.install_rank_tracker()  # second call should not raise


def test_uninstall_is_idempotent():
    rank_tracker.uninstall_rank_tracker()
    rank_tracker.install_rank_tracker()
    rank_tracker.uninstall_rank_tracker()
    rank_tracker.uninstall_rank_tracker()  # second uninstall, no-op


def test_init_process_group_populates_rank_state():
    rank_tracker.install_rank_tracker()
    # Patch rank_tracker._ORIG_INIT directly: the wrapper calls _ORIG_INIT
    # (captured at install time, real torch function). For this unit test
    # we don't want to actually init a process group.
    with (
        patch.object(rank_tracker, "_ORIG_INIT", lambda *a, **_kw: None),
        patch.object(dist, "is_initialized", lambda: True),
        patch.object(dist, "get_rank", lambda: 2),
        patch.object(dist, "get_world_size", lambda: 4),
    ):
        rank_tracker._wrapped_init(backend="gloo")
        assert get_rank() == 2
        assert get_world_size() == 4


def test_destroy_process_group_clears_rank_state():
    rank_tracker.install_rank_tracker()
    with (
        patch.object(rank_tracker, "_ORIG_INIT", lambda *a, **_kw: None),
        patch.object(rank_tracker, "_ORIG_DESTROY", lambda *a, **_kw: None),
        patch.object(dist, "is_initialized", lambda: True),
        patch.object(dist, "get_rank", lambda: 0),
        patch.object(dist, "get_world_size", lambda: 1),
    ):
        rank_tracker._wrapped_init(backend="gloo")
        assert get_rank() == 0
        rank_tracker._wrapped_destroy()
        assert get_rank() is None
        assert get_world_size() is None


def test_rank_state_default_is_none():
    assert get_rank() is None
    assert get_world_size() is None
