"""Schema-level tests: typed storage node types + StorageInfo (PR #216)."""
from chakra.schema.protobuf.et_def_pb2 import (
    Node,
    COMP_NODE,
    STORAGE_NODE,
    DATA_OP_NODE,
    DATA_OP_DATALOADER,
    DATA_OP_CHECKPOINT,
    DATA_OP_KV_MGMT,
    EVENT_NODE,
    EventInfo,
    INFERENCE_LIFECYCLE_NODE,
)
from chakra.schema.protobuf.kv_pb2 import KVInfo, KVEntryTierMapping
from chakra.schema.protobuf.inference_pb2 import InferenceLifecycleInfo, InferenceRequestInfo
from chakra.schema.protobuf.storage_pb2 import (
    FsOp,
    PageOp,
    BlockOp,
    STORAGE_LEVEL_FS,
    STORAGE_LEVEL_PAGE,
    STORAGE_LEVEL_BLOCK,
    STORAGE_LEVEL_DEVICE,
)


def test_enum_slots_match_data_op_consolidation():
    assert STORAGE_NODE == 8
    assert DATA_OP_NODE == 9
    assert DATA_OP_DATALOADER == 1
    assert DATA_OP_CHECKPOINT == 2
    assert DATA_OP_KV_MGMT == 3
    assert EVENT_NODE == 10
    assert INFERENCE_LIFECYCLE_NODE == 11
    assert InferenceLifecycleInfo.DESCRIPTOR.fields_by_name["request"].number == 1


def _roundtrip(n):
    m = Node()
    m.ParseFromString(n.SerializeToString())
    return m


def test_inference_request_node_roundtrip():
    n = Node(id=20, name="request", type=INFERENCE_LIFECYCLE_NODE)
    n.inference_lifecycle.request.conversation_id = "conv-a"
    n.inference_lifecycle.request.turn_index = 0
    n.inference_lifecycle.request.input_token_count = 1117
    m = _roundtrip(n)
    assert m.type == INFERENCE_LIFECYCLE_NODE
    assert m.WhichOneof("op_info") == "inference_lifecycle"
    assert m.inference_lifecycle.WhichOneof("detail") == "request"
    assert m.inference_lifecycle.request.conversation_id == "conv-a"
    assert m.inference_lifecycle.request.turn_index == 0
    assert m.inference_lifecycle.request.input_token_count == 1117


def test_inference_decode_start_roundtrip():
    n = Node(id=21, name="response.first_chunk", type=INFERENCE_LIFECYCLE_NODE)
    n.inference_lifecycle.decode_start.token_count = 32
    m = _roundtrip(n)
    assert m.inference_lifecycle.WhichOneof("detail") == "decode_start"
    assert m.inference_lifecycle.decode_start.token_count == 32


def _kv_node(node_id, variant):
    n = Node(id=node_id, type=DATA_OP_NODE)
    n.data_op.type = DATA_OP_KV_MGMT
    getattr(n.data_op.kv, variant).SetInParent()
    return n


GLOBAL_OPS = (
    ("batch_lookup_global", "hit_entry_indices"),
    ("batch_retrieve_global", "retrieved_entry_indices"),
    ("batch_store_global", "stored_entry_indices"),
)
RANK_OPS = (
    ("batch_lookup_rank", "batch_lookup_global_id", "hits"),
    ("batch_retrieve_rank", "batch_retrieve_global_id", "sources"),
    ("batch_store_rank", "batch_store_global_id", "destinations"),
)
KV_VARIANTS = (
    "batch_lookup_global", "batch_lookup_rank",
    "batch_retrieve_global", "batch_retrieve_rank",
    "batch_store_global", "batch_store_rank", "kvt",
)


def test_request_output_token_count_presence_and_roundtrip():
    n = Node(id=1, type=INFERENCE_LIFECYCLE_NODE)
    request = n.inference_lifecycle.request
    request.input_token_count = 4128
    request.input_chunks.add(chunk_index=0, chunk_hash=-7, token_count=256)
    assert not _roundtrip(n).inference_lifecycle.request.HasField("output_token_count")
    for count in (0, 16):
        request.output_token_count = count
        r = _roundtrip(n).inference_lifecycle.request
        assert r.HasField("output_token_count")
        assert (r.input_token_count, r.output_token_count) == (4128, count)
        assert r.input_chunks[0].chunk_hash == -7
        decode = Node(id=2, type=INFERENCE_LIFECYCLE_NODE)
        decode.inference_lifecycle.decode_start.token_count = count
        assert _roundtrip(decode).inference_lifecycle.decode_start.token_count == r.output_token_count
    f = InferenceRequestInfo.DESCRIPTOR.fields_by_name
    assert (f["input_token_count"].number, f["output_token_count"].number,
            f["input_chunks"].number) == (3, 4, 5)


def test_kv_variants_roundtrip_with_discriminators():
    for variant in KV_VARIANTS:
        m = _roundtrip(_kv_node(30, variant))
        assert m.data_op.type == DATA_OP_KV_MGMT
        assert m.data_op.WhichOneof("detail") == "kv"
        assert m.data_op.kv.WhichOneof("detail") == variant


def test_kv_variant_tags():
    f = KVInfo.DESCRIPTOR.fields_by_name
    assert set(f) == set(KV_VARIANTS)
    assert [f[variant].number for variant in KV_VARIANTS] == list(range(1, 8))


def test_kv_transfer_bytes_roundtrip():
    n = _kv_node(34, "kvt")
    n.data_op.kv.kvt.bytes = 1 << 33  # above 32 bits, so a uint32 field would fail
    assert _roundtrip(n).data_op.kv.kvt.bytes == 1 << 33


def test_kv_global_chunk_metadata_ordered_and_aligned():
    # 3 logically ordered chunks, last one partial: 256 + 256 + 93 = 605 tokens.
    hashes, counts = [101, -205, 309], [256, 256, 93]
    for variant, outcome in GLOBAL_OPS:
        n = _kv_node(31, variant)
        g = getattr(n.data_op.kv, variant)
        for i, (chunk_hash, count) in enumerate(zip(hashes, counts)):
            g.requested_chunks.add(chunk_index=i, chunk_hash=chunk_hash, token_count=count)
        getattr(g, outcome).extend([0, 2])
        g = getattr(_roundtrip(n).data_op.kv, variant)
        assert [c.chunk_index for c in g.requested_chunks] == [0, 1, 2]
        assert [c.chunk_hash for c in g.requested_chunks] == hashes
        assert [c.token_count for c in g.requested_chunks] == counts
        assert sum(c.token_count for c in g.requested_chunks) == 605
        assert list(getattr(g, outcome)) == [0, 2]


def test_kv_global_chunks_reference_multiple_requests():
    for variant, outcome in GLOBAL_OPS:
        n = _kv_node(31, variant)
        g = getattr(n.data_op.kv, variant)
        g.requested_chunks.add(chunk_index=0, chunk_hash=101, token_count=256, request_node_id=0)
        g.requested_chunks.add(chunk_index=0, chunk_hash=205, token_count=256, request_node_id=20)
        getattr(g, outcome).extend([0, 1])
        g = getattr(_roundtrip(n).data_op.kv, variant)
        assert [c.chunk_index for c in g.requested_chunks] == [0, 0]
        assert all(c.HasField("request_node_id") for c in g.requested_chunks)
        assert [c.request_node_id for c in g.requested_chunks] == [0, 20]
        assert list(getattr(g, outcome)) == [0, 1]


def test_kv_chunk_request_node_id_absent_when_not_set():
    for variant, _ in GLOBAL_OPS:
        n = _kv_node(31, variant)
        getattr(n.data_op.kv, variant).requested_chunks.add(token_count=256)
        g = getattr(_roundtrip(n).data_op.kv, variant)
        assert not g.requested_chunks[0].HasField("request_node_id")


def test_kv_rank_variants_reference_global():
    for variant, ref, _ in RANK_OPS:
        n = _kv_node(32, variant)
        r = getattr(n.data_op.kv, variant)
        setattr(r, ref, 31)
        r.rank_id = 1
        r = getattr(_roundtrip(n).data_op.kv, variant)
        assert (getattr(r, ref), r.rank_id) == (31, 1)


def test_kv_rank_tier_mapping_presence_and_roundtrip():
    for variant, _, field in RANK_OPS:
        n = _kv_node(32, variant)
        r = getattr(n.data_op.kv, variant)
        f = r.DESCRIPTOR.fields_by_name[field]
        assert f.number == 3
        assert f.message_type == KVEntryTierMapping.DESCRIPTOR
        mappings = getattr(r, field)
        mappings.add(entry_index=0)
        mappings.add(entry_index=1, tier_id=0)
        mappings.add(entry_index=2, tier_id=3)
        r = getattr(_roundtrip(n).data_op.kv, variant)
        unknown, zero, known = getattr(r, field)
        assert [unknown.entry_index, zero.entry_index, known.entry_index] == [0, 1, 2]
        assert not unknown.HasField("tier_id")
        assert zero.HasField("tier_id") and zero.tier_id == 0
        assert known.HasField("tier_id") and known.tier_id == 3


def test_kv_rank_retrieve_mixed_sources():
    n = _kv_node(32, "batch_retrieve_rank")
    r = n.data_op.kv.batch_retrieve_rank
    r.sources.add(entry_index=0, tier_id=1)
    r.sources.add(entry_index=1, tier_id=2)
    r = _roundtrip(n).data_op.kv.batch_retrieve_rank
    assert [(m.entry_index, m.tier_id) for m in r.sources] == [(0, 1), (1, 2)]


def test_kv_rank_store_multiple_destinations():
    n = _kv_node(32, "batch_store_rank")
    r = n.data_op.kv.batch_store_rank
    r.destinations.add(entry_index=0, tier_id=1)
    r.destinations.add(entry_index=0, tier_id=2)
    r.destinations.add(entry_index=1, tier_id=2)
    r = _roundtrip(n).data_op.kv.batch_store_rank
    assert [(m.entry_index, m.tier_id) for m in r.destinations] == [(0, 1), (0, 2), (1, 2)]


def test_kv_rank_bytes_presence_and_roundtrip():
    for variant in ("batch_retrieve_rank", "batch_store_rank"):
        n = _kv_node(32, variant)
        r = getattr(n.data_op.kv, variant)
        assert r.DESCRIPTOR.fields_by_name["bytes"].number == 4
        assert not getattr(_roundtrip(n).data_op.kv, variant).HasField("bytes")
        for count in (0, 1 << 33):
            r.bytes = count
            result = getattr(_roundtrip(n).data_op.kv, variant)
            assert result.HasField("bytes") and result.bytes == count


def test_inference_request_clears_other_op_info():
    n = Node(id=33, type=INFERENCE_LIFECYCLE_NODE)
    n.data_op.type = DATA_OP_KV_MGMT
    n.inference_lifecycle.request.conversation_id = "conv-a"
    assert n.WhichOneof("op_info") == "inference_lifecycle"
    assert not n.HasField("data_op")


def test_subgraph_end_points_at_request_and_kv_starts():
    starts = [Node(id=40, type=INFERENCE_LIFECYCLE_NODE)]
    starts.extend(_kv_node(41 + i, variant) for i, variant in enumerate(KV_VARIANTS))
    starts[0].inference_lifecycle.request.conversation_id = "conv-a"
    for i, start in enumerate(starts):
        end = _roundtrip(Node(id=50 + i, type=EVENT_NODE, event=EventInfo(start_id=start.id)))
        assert end.WhichOneof("op_info") == "event"
        assert end.event.start_id == start.id


def test_event_node_instant_vs_span_from_node_0():
    instant = _roundtrip(Node(id=1, type=EVENT_NODE, event=EventInfo()))
    span = _roundtrip(Node(id=2, type=EVENT_NODE, event=EventInfo(start_id=0)))
    assert instant.WhichOneof("op_info") == span.WhichOneof("op_info") == "event"
    assert not instant.event.HasField("start_id")
    assert span.event.HasField("start_id") and span.event.start_id == 0


def test_data_op_node_roundtrip():
    n = Node(id=6, name="batch|epoch=0", type=DATA_OP_NODE)
    n.data_op.type = DATA_OP_DATALOADER
    m = Node()
    m.ParseFromString(n.SerializeToString())
    assert m.type == DATA_OP_NODE
    assert m.WhichOneof("op_info") == "data_op"
    assert m.data_op.type == DATA_OP_DATALOADER


def test_op_info_oneof_is_mutually_exclusive():
    n = Node(id=7, type=STORAGE_NODE)
    n.storage.level = STORAGE_LEVEL_FS
    assert n.WhichOneof("op_info") == "storage"
    # Setting data_op clears the storage member (oneof semantics).
    n.data_op.type = DATA_OP_CHECKPOINT
    assert n.WhichOneof("op_info") == "data_op"
    assert not n.HasField("storage")


def test_storage_node_fs_roundtrip():
    n = Node(id=1, name="storage_op|storage_level=fs|fs_op=read", type=STORAGE_NODE)
    n.storage.level = STORAGE_LEVEL_FS
    n.storage.fs.op = FsOp.FS_OP_READ
    n.storage.fs.pathname = "file:///tmp/x.bin"
    n.storage.fs.size_bytes = 4096
    m = Node()
    m.ParseFromString(n.SerializeToString())
    assert m.type == STORAGE_NODE
    assert m.storage.level == STORAGE_LEVEL_FS
    assert m.storage.WhichOneof("detail") == "fs"
    assert m.storage.fs.op == FsOp.FS_OP_READ
    assert m.storage.fs.size_bytes == 4096


def test_storage_node_page_roundtrip():
    n = Node(id=2, type=STORAGE_NODE)
    n.storage.level = STORAGE_LEVEL_PAGE
    n.storage.page.op = PageOp.PAGE_OP_ADD_TO_CACHE
    n.storage.page.inode = 131
    n.storage.page.nr_pages = 2
    m = Node()
    m.ParseFromString(n.SerializeToString())
    assert m.storage.WhichOneof("detail") == "page"
    assert m.storage.page.op == PageOp.PAGE_OP_ADD_TO_CACHE
    assert m.storage.page.nr_pages == 2


def test_storage_node_block_roundtrip():
    n = Node(id=3, type=STORAGE_NODE)
    n.storage.level = STORAGE_LEVEL_BLOCK
    n.storage.block.op = BlockOp.BLOCK_OP_WRITE
    n.storage.block.queue_event = BlockOp.BLOCK_EVENT_COMPLETE
    n.storage.block.device = "259:0"
    m = Node()
    m.ParseFromString(n.SerializeToString())
    assert m.storage.WhichOneof("detail") == "block"
    assert m.storage.block.op == BlockOp.BLOCK_OP_WRITE
    assert m.storage.block.queue_event == BlockOp.BLOCK_EVENT_COMPLETE
    assert m.storage.block.device == "259:0"


def test_device_level_has_no_typed_detail():
    n = Node(id=4, type=STORAGE_NODE)
    n.storage.level = STORAGE_LEVEL_DEVICE
    m = Node()
    m.ParseFromString(n.SerializeToString())
    assert m.storage.level == STORAGE_LEVEL_DEVICE
    assert m.storage.WhichOneof("detail") is None


def test_storage_field_absent_by_default():
    n = Node(id=5, type=COMP_NODE)
    m = Node()
    m.ParseFromString(n.SerializeToString())
    assert not m.HasField("storage")
