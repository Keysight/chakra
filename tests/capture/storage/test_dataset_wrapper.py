# Copyright (c) 2026 Keysight Technologies, Inc.

import contextlib
import warnings

import pytest
import torch
from chakra.src.capture.storage import enable
from chakra.src.capture.storage._state import suppress_capture
from chakra.src.capture.storage.dataset_wrapper import wrap_dataset
from torch.utils.data import DataLoader, Dataset


@pytest.fixture(autouse=True)
def _capture_on(monkeypatch):
    """The wrapper sends only while the capture is on. Mark it on, without the hooks that enable installs."""
    monkeypatch.setattr(enable, "_ENABLED", True)


class _Toy(Dataset):
    def __init__(self):
        self.calls = 0

    def __len__(self):
        return 10

    def __getitem__(self, idx):
        self.calls += 1
        return torch.tensor([idx])


def _captured_record_function_names(monkeypatch):
    captured = []

    class _RFCtx:
        def __init__(self, name):
            captured.append(name)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(
        "chakra.src.capture.storage._emit.record_function",
        lambda name: _RFCtx(name),
    )
    return captured


def test_wrap_emits_canonical_getitem_region(monkeypatch):
    captured = _captured_record_function_names(monkeypatch)
    ds = wrap_dataset(_Toy())
    out = ds[3]
    assert int(out.item()) == 3
    # Canonical getitem marker: dl_kind=getitem + the sample idx.
    assert any("batch|dl_kind=getitem" in n for n in captured), captured
    assert any("idx=3" in n for n in captured), captured
    # func attr names the user dataset's __getitem__ method qualified with
    # the inner Dataset class.
    assert any("func=_Toy.__getitem__" in n for n in captured), captured


def test_a_dataset_wrapped_twice_names_its_own_class(monkeypatch):
    captured = _captured_record_function_names(monkeypatch)
    ds = wrap_dataset(wrap_dataset(_Toy()))
    assert int(ds[3].item()) == 3
    getitems = [n for n in captured if "dl_kind=getitem" in n]
    assert len(getitems) == 1, captured
    assert "func=_Toy.__getitem__" in getitems[0], captured


def test_a_wrapped_dataset_sends_nothing_after_the_capture_is_disabled(monkeypatch, recorder):
    captured = _captured_record_function_names(monkeypatch)
    monkeypatch.setattr(enable, "_ENABLED", False)
    ds = wrap_dataset(_Toy())
    enable.enable_storage_capture()
    try:
        ds[1]
    finally:
        enable.disable_storage_capture()
    assert int(ds[2].item()) == 2
    getitems = [n for n in captured if n.startswith("batch|dl_kind=getitem")]
    assert len(getitems) == 1 and "|idx=1|" in getitems[0], getitems
    assert [ident for event, kind, ident in recorder.seen if (event, kind) == ("enter", "getitem")] == [1]


def test_wrap_passes_through_len(monkeypatch):
    ds = wrap_dataset(_Toy())
    assert len(ds) == 10


def test_wrap_sets_thread_local_dataset_idx_during_call(monkeypatch):
    from chakra.src.capture.storage._state import get_dataset_idx

    seen: list = []

    class _Probe(Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            seen.append(get_dataset_idx())
            return idx

    ds = wrap_dataset(_Probe())
    ds[7]
    assert seen == [7]


def test_a_suppressed_getitem_returns_the_item_and_sends_nothing(monkeypatch, recorder):
    captured = _captured_record_function_names(monkeypatch)
    ds = wrap_dataset(_Toy())
    with suppress_capture():
        out = ds[4]
    assert int(out.item()) == 4
    assert captured == []
    assert recorder.seen == []


class _Broken(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, idx):
        raise KeyError(f"no sample {idx}")


def test_a_getitem_that_raises_reaches_the_caller_and_sends_the_exit_marks(monkeypatch, recorder):
    from chakra.src.capture.storage._state import get_dataset_idx

    _captured_record_function_names(monkeypatch)
    loader = DataLoader(wrap_dataset(_Broken()), batch_size=2, num_workers=0)
    with pytest.raises(KeyError, match="no sample 0"):
        next(iter(loader))
    kinds = [(event, kind) for event, kind, _ in recorder.seen]
    assert kinds[0] == ("enter", "getitem")
    assert ("exit", "getitem") in kinds
    assert kinds.count(("enter", "op")) == kinds.count(("exit", "op")) == 1
    assert kinds.count(("enter", "getitem")) == kinds.count(("exit", "getitem"))
    assert get_dataset_idx() is None


def test_an_early_stop_of_the_loop_leaves_the_loader_usable(monkeypatch, recorder):
    from chakra.src.capture.storage._state import get_dataset_idx

    _captured_record_function_names(monkeypatch)
    loader = DataLoader(wrap_dataset(_Toy()), batch_size=2, num_workers=0)
    for batch in loader:
        assert batch.flatten().tolist() == [0, 1]
        break
    # The capture state is clean after the break: no dataset idx, and every enter has its exit.
    assert get_dataset_idx() is None
    enters = [(kind, ident) for event, kind, ident in recorder.seen if event == "enter"]
    exits = [(kind, ident) for event, kind, ident in recorder.seen if event == "exit"]
    assert enters
    assert sorted(enters) == sorted(exits)
    again = [batch.flatten().tolist() for batch in loader]
    assert again == [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]


class _Stream(torch.utils.data.IterableDataset):
    def __iter__(self):
        yield from (torch.tensor([i]) for i in range(4))


def test_an_iterable_dataset_passes_through_a_loader_without_workers(monkeypatch):
    import chakra.src.capture.storage.batch_sync as batch_sync
    from chakra.src.capture.storage.dataloader_tracker import (
        install_dataloader_tracker,
        uninstall_dataloader_tracker,
    )

    captured = _captured_record_function_names(monkeypatch)
    monkeypatch.setattr(batch_sync, "record_function", lambda name: contextlib.nullcontext(captured.append(name)))
    install_dataloader_tracker()
    assert batch_sync.install() is True
    try:
        loader = DataLoader(_Stream(), batch_size=2, num_workers=0)
        batches = [batch.flatten().tolist() for batch in loader]
    finally:
        batch_sync.uninstall()
        uninstall_dataloader_tracker()
    assert batches == [[0, 1], [2, 3]]
    # The loader fetches once more to find the end of the stream: 3 produce markers for 2 batches.
    produce = [n for n in captured if "dl_kind=produce" in n]
    assert produce == [f"batch|dl_kind=produce|loader=0|iterator=0|seq={seq}|worker_id=-1" for seq in range(3)]
    assert len([n for n in captured if "dl_kind=consume" in n]) == 2, captured


def test_a_loader_with_pin_memory_and_no_workers_returns_the_batches(monkeypatch, recorder):
    # A platform without CUDA can warn that pin_memory has no effect. Any other warning is a failure.
    _captured_record_function_names(monkeypatch)
    loader = DataLoader(wrap_dataset(_Toy()), batch_size=5, num_workers=0, pin_memory=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batches = [batch.flatten().tolist() for batch in loader]
    assert batches == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
    assert all("pin_memory" in str(w.message) for w in caught), [str(w.message) for w in caught]
    assert ("enter", "getitem", 0) in recorder.seen


class _WithClasses(_Toy):
    classes = ["cat", "dog"]


def test_the_wrapper_gives_the_attributes_of_the_dataset():
    ds = wrap_dataset(_WithClasses())
    assert ds.classes == ["cat", "dog"]
    with pytest.raises(AttributeError):
        ds.no_such_attribute  # noqa: B018 (the access is the test)


class _Batched(_Toy):
    def __getitems__(self, indexes):
        return [torch.tensor([100 + i]) for i in indexes]


def test_the_loader_gets_the_batch_from_the_getitems_of_the_dataset_in_one_region(monkeypatch, recorder):
    captured = _captured_record_function_names(monkeypatch)
    loader = DataLoader(wrap_dataset(_Batched()), batch_size=2, num_workers=0)
    assert next(iter(loader)).flatten().tolist() == [100, 101]
    getitems = [n for n in captured if n.startswith("batch|dl_kind=getitem")]
    assert len(getitems) == 1
    assert "|idx=0|" in getitems[0] and "|count=2|" in getitems[0] and "func=_Batched.__getitems__" in getitems[0]
    assert [ident for event, kind, ident in recorder.seen if (event, kind) == ("enter", "getitem")] == [0]


class _OnlyBatched(Dataset):
    def __len__(self):
        return 4

    def __getitems__(self, indexes):
        return [torch.tensor([i]) for i in indexes]


def test_a_dataset_with_only_getitems_works_in_a_loader(monkeypatch):
    _captured_record_function_names(monkeypatch)
    loader = DataLoader(wrap_dataset(_OnlyBatched()), batch_size=2, num_workers=0)
    assert [batch.flatten().tolist() for batch in loader] == [[0, 1], [2, 3]]


def test_the_wrapper_of_a_dataset_without_getitems_has_no_getitems():
    assert not hasattr(wrap_dataset(_Toy()), "__getitems__")


def test_a_read_after_an_inner_wrapped_dataset_returns_has_the_index_of_the_outer_sample(monkeypatch):
    from chakra.src.capture.storage._state import get_dataset_idx

    seen: list = []

    class _Outer(Dataset):
        def __init__(self, inner):
            self.inner = inner

        def __len__(self):
            return 10

        def __getitem__(self, idx):
            self.inner[idx + 1]
            seen.append(get_dataset_idx())
            return idx

    _captured_record_function_names(monkeypatch)
    wrap_dataset(_Outer(wrap_dataset(_Toy())))[3]
    assert seen == [3]
    assert get_dataset_idx() is None


def test_a_subset_of_a_wrapped_dataset_wrapped_again_sends_one_region_for_each_sample(monkeypatch, recorder):
    from torch.utils.data import Subset

    captured = _captured_record_function_names(monkeypatch)
    ds = wrap_dataset(Subset(wrap_dataset(_Toy()), [5, 6]))
    assert int(ds[1].item()) == 6
    getitems = [n for n in captured if n.startswith("batch|dl_kind=getitem")]
    assert len(getitems) == 1 and "|idx=1|" in getitems[0] and "func=Subset.__getitem__" in getitems[0], getitems
    assert [ident for event, kind, ident in recorder.seen if (event, kind) == ("enter", "getitem")] == [1]


class _ProbeIdx(_Toy):
    """Record the dataset index that each sample is read under."""

    def __init__(self):
        super().__init__()
        self.seen: list = []

    def __getitem__(self, idx):
        from chakra.src.capture.storage._state import get_dataset_idx

        self.seen.append((idx, get_dataset_idx()))
        return torch.tensor([idx])


def test_each_sample_of_a_subset_is_read_under_its_own_index(monkeypatch):
    from torch.utils.data import Subset

    _captured_record_function_names(monkeypatch)
    inner = _ProbeIdx()
    # random_split gives a Subset of a Subset: the subset index of each sample is its place in the outer subset.
    loader = DataLoader(wrap_dataset(Subset(Subset(inner, [9, 8, 7, 6]), [3, 2, 1])), batch_size=3, num_workers=0)
    assert next(iter(loader)).flatten().tolist() == [6, 7, 8]
    assert inner.seen == [(6, 0), (7, 1), (8, 2)]


def test_a_subset_of_a_dataset_with_getitems_keeps_one_region_for_the_batch(monkeypatch):
    from torch.utils.data import Subset

    captured = _captured_record_function_names(monkeypatch)
    loader = DataLoader(wrap_dataset(Subset(_Batched(), [4, 5])), batch_size=2, num_workers=0)
    assert next(iter(loader)).flatten().tolist() == [104, 105]
    getitems = [n for n in captured if n.startswith("batch|dl_kind=getitem")]
    assert len(getitems) == 1 and "|idx=0|" in getitems[0] and "|count=2|" in getitems[0], getitems


def test_each_sample_of_a_stack_dataset_is_read_under_its_own_index(monkeypatch):
    from torch.utils.data import StackDataset, Subset

    _captured_record_function_names(monkeypatch)
    first, second = _ProbeIdx(), _ProbeIdx()
    stack = StackDataset(a=Subset(first, [0, 1]), b=Subset(second, [5, 6]))
    batch = next(iter(DataLoader(wrap_dataset(stack), batch_size=2, num_workers=0)))
    assert batch["a"].flatten().tolist() == [0, 1]
    assert batch["b"].flatten().tolist() == [5, 6]
    assert first.seen == [(0, 0), (1, 1)]
    assert second.seen == [(5, 0), (6, 1)]


def test_a_stack_dataset_with_a_dataset_with_getitems_keeps_one_region_for_the_batch(monkeypatch):
    from torch.utils.data import StackDataset

    captured = _captured_record_function_names(monkeypatch)
    loader = DataLoader(wrap_dataset(StackDataset(_Toy(), _Batched())), batch_size=2, num_workers=0)
    toy, batched = next(iter(loader))
    assert (toy.flatten().tolist(), batched.flatten().tolist()) == ([0, 1], [100, 101])
    getitems = [n for n in captured if n.startswith("batch|dl_kind=getitem")]
    assert len(getitems) == 1 and "|idx=0|" in getitems[0] and "|count=2|" in getitems[0], getitems


class _SortedScaledSubset(torch.utils.data.Subset):
    """A Subset subclass with its own __getitems__: it fetches the batch in sorted order and scales it."""

    def __getitems__(self, indices):
        return [self.dataset[self.indices[i]] * 10 for i in sorted(indices)]


class _ScaledStack(torch.utils.data.StackDataset):
    def __getitems__(self, indices):
        return [tuple(t * 10 for t in self[i]) for i in indices]


def _first_tensors(loader):
    return [(batch[0] if isinstance(batch, list) else batch).flatten().tolist() for batch in loader]


@pytest.mark.parametrize(
    "make",
    [lambda: _SortedScaledSubset(_Toy(), [5, 4, 3, 2, 1, 0]), lambda: _ScaledStack(_Toy(), _Toy())],
    ids=["Subset subclass", "StackDataset subclass"],
)
def test_the_getitems_of_a_subset_or_stack_dataset_subclass_gives_the_batches(monkeypatch, make):
    captured = _captured_record_function_names(monkeypatch)
    plain = _first_tensors(DataLoader(make(), batch_size=3))
    assert _first_tensors(DataLoader(wrap_dataset(make()), batch_size=3)) == plain
    # One region for each batch, with the size of the batch.
    getitems = [n for n in captured if n.startswith("batch|dl_kind=getitem")]
    assert [int(n.split("|count=")[1].split("|")[0]) for n in getitems] == [len(b) for b in plain], getitems


def test_a_tensor_index_from_the_sampler_is_sent_as_an_integer(monkeypatch, recorder):
    captured = _captured_record_function_names(monkeypatch)
    inner = _ProbeIdx()
    # SubsetRandomSampler over a tensor gives 0-d tensors.
    loader = DataLoader(wrap_dataset(inner), batch_size=2, sampler=[torch.tensor(3), torch.tensor(4)])
    assert next(iter(loader)).flatten().tolist() == [3, 4]
    getitems = [n for n in captured if n.startswith("batch|dl_kind=getitem")]
    assert ["|idx=3|" in getitems[0], "|idx=4|" in getitems[1]] == [True, True], getitems
    entered = [ident for event, kind, ident in recorder.seen if (event, kind) == ("enter", "getitem")]
    assert [(type(i), i) for i in entered] == [(int, 3), (int, 4)]
    assert [type(dataset_idx) for _, dataset_idx in inner.seen] == [int, int]


def test_an_attribute_set_on_the_wrapper_reaches_the_dataset():
    inner = _Toy()
    ds = wrap_dataset(inner)
    ds.epoch = 3
    assert inner.epoch == 3
    assert ds.epoch == 3


def test_a_wrapped_dataset_pickles(monkeypatch):
    import pickle

    ds = pickle.loads(pickle.dumps(wrap_dataset(_WithClasses())))
    assert ds.classes == ["cat", "dog"]
    assert int(ds[3].item()) == 3


def test_a_wrapped_iterable_dataset_works_in_a_loader():
    loader = DataLoader(wrap_dataset(_Stream()), batch_size=2, num_workers=0)
    assert [batch.flatten().tolist() for batch in loader] == [[0, 1], [2, 3]]


def test_the_fetcher_dataset_option_leaves_an_iterable_dataset_usable(monkeypatch):
    import chakra.src.capture.storage.batch_sync as batch_sync
    from torch.utils.data._utils.collate import default_collate
    from torch.utils.data._utils.fetch import _IterableDatasetFetcher

    monkeypatch.setenv("CHAKRA_CAPTURE_STORAGE_WRAP_FETCHER_DATASET", "1")
    assert batch_sync.install() is True
    try:
        fetcher = _IterableDatasetFetcher(_Stream(), True, default_collate, False)
        assert fetcher.fetch([0, 1]).flatten().tolist() == [0, 1]
        assert next(iter(fetcher.dataset)).tolist() == [0]
    finally:
        batch_sync.uninstall()


def test_a_helper_thread_in_a_worker_names_the_worker(monkeypatch):
    import threading

    from chakra.src.capture.storage._state import set_worker_id

    captured = _captured_record_function_names(monkeypatch)
    ds = wrap_dataset(_Toy())
    set_worker_id(0)
    thread = threading.Thread(target=lambda: ds[1])
    thread.start()
    thread.join()
    (getitem,) = [n for n in captured if n.startswith("batch|dl_kind=getitem")]
    assert "|worker_id=0|" in getitem


class _WorkerIds(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, idx):
        return _getitem_worker_ids[-1], torch.utils.data.get_worker_info().id


_getitem_worker_ids: list[int] = []


def test_a_getitem_in_a_worker_without_the_capture_worker_init_fn_has_the_id_of_its_worker(monkeypatch):
    from chakra.src.capture.storage import marks

    class _Listener(marks.Listener):
        def on_enter(self, kind, ident, fields):
            if kind == "getitem":
                _getitem_worker_ids.append(fields["worker_id"])

    listener = _Listener()
    marks.subscribe(listener)
    try:
        loader = DataLoader(
            wrap_dataset(_WorkerIds()),
            batch_size=1,
            num_workers=2,
            multiprocessing_context="fork",
            collate_fn=lambda b: b[0],
        )
        pairs = list(loader)
    finally:
        marks.unsubscribe(listener)
    assert pairs == [(0, 0), (1, 1), (0, 0), (1, 1)]
