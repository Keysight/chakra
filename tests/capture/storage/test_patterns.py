# Copyright (c) 2026 Keysight Technologies, Inc.

import pytest
from chakra.src.capture.storage._patterns import encode, parse


def test_encode_storage_op_includes_keys_in_order():
    assert encode("storage_op", op="read", uri="file:///a", bytes=10) == "storage_op|op=read|uri=file:///a|bytes=10"


def test_encode_checkpoint():
    assert encode("checkpoint", step=42, total_bytes=99) == "checkpoint|step=42|total_bytes=99"


def test_parse_round_trips():
    s = encode("storage_op", op="write", uri="s3://b/k", bytes=8, sync=True)
    kind, fields = parse(s)
    assert kind == "storage_op"
    assert fields == {"op": "write", "uri": "s3://b/k", "bytes": "8", "sync": "True"}


def test_parse_returns_none_for_non_overlay_string():
    assert parse("aten::add") is None
    assert parse("ProfilerStep#3") is None


def test_encode_escapes_a_pipe_in_a_value():
    # A file name can contain '|'. The value must stay one field.
    name = encode("storage_op", op="read", uri="weird|pipe")
    assert name == "storage_op|op=read|uri=weird%7Cpipe"
    assert parse(name) == ("storage_op", {"op": "read", "uri": "weird|pipe"})


@pytest.mark.parametrize("key", ["", "a=b", "a|b"])
def test_encode_rejects_a_key_that_parse_reads_back_differently(key):
    with pytest.raises(ValueError):
        encode("storage_op", **{key: 1})


def test_known_kinds():
    from chakra.src.capture.storage._patterns import KIND_CHECKPOINT, KIND_STORAGE

    assert KIND_STORAGE == "storage_op"
    assert KIND_CHECKPOINT == "checkpoint"


def test_encode_batch_kind_roundtrip():
    from chakra.src.capture.storage._patterns import KIND_BATCH

    s = encode(KIND_BATCH, func="ImageFolder.__getitem__", dataset_idx=42, worker_id=0)
    assert s == "batch|func=ImageFolder.__getitem__|dataset_idx=42|worker_id=0"
    assert parse(s) == ("batch", {"func": "ImageFolder.__getitem__", "dataset_idx": "42", "worker_id": "0"})


def test_encode_recipe_marker_with_json_value_roundtrips():
    # The recipe rebuild marker carries a compact-JSON value. JSON has no '|' (so
    # encode accepts it) but DOES contain '=' inside a path value; parse partitions
    # each field on the FIRST '=', so the whole JSON must survive as one value.
    from chakra.src.capture.storage._patterns import KIND_BATCH

    recipe = '{"dataset_kwargs":{"root":"/data/imagenet=v2"},"world_size":4}'
    s = encode(KIND_BATCH, dl_kind="recipe", recipe=recipe)
    assert s == f"batch|dl_kind=recipe|recipe={recipe}"
    assert parse(s) == ("batch", {"dl_kind": "recipe", "recipe": recipe})


@pytest.mark.parametrize("value", ["a|b", "a%7Cb", "100%", "%25", "a=b|c"])
def test_parse_reads_back_the_value_that_encode_wrote(value):
    assert parse(encode("storage_op", op="read", uri=value))[1]["uri"] == value


def test_encode_escapes_a_percent_before_a_pipe():
    assert encode("storage_op", uri="a%7Cb") == "storage_op|uri=a%257Cb"
