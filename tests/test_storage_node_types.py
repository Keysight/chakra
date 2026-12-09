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
from chakra.schema.protobuf.kv_pb2 import (
    KVInfo,
    KV_KIND_BUFFER,
    KV_KIND_TIER,
    KV_BACKING_CPU,
    KV_BACKING_DISK,
    KV_BACKING_GPU,
)
from chakra.schema.protobuf.inference_pb2 import InferenceLifecycleInfo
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


def test_kv_variants_roundtrip_with_discriminators():
    for variant in ("kvr_global", "kvr", "kvs_global", "kvs", "kvt"):
        m = _roundtrip(_kv_node(30, variant))
        assert m.data_op.type == DATA_OP_KV_MGMT
        assert m.data_op.WhichOneof("detail") == "kv"
        assert m.data_op.kv.WhichOneof("detail") == variant


def test_kv_retrieval_tags_preserved():
    f = KVInfo.DESCRIPTOR.fields_by_name
    assert (f["kvr_global"].number, f["kvr"].number) == (1, 2)
    assert (f["kvs_global"].number, f["kvs"].number) == (3, 4)
    assert f["kvt"].number == 5


def test_kv_transfer_bytes_roundtrip():
    n = _kv_node(34, "kvt")
    n.data_op.kv.kvt.bytes = 1 << 33  # above 32 bits, so a uint32 field would fail
    assert _roundtrip(n).data_op.kv.kvt.bytes == 1 << 33


def test_kv_chunk_copy_roundtrip():
    # MP retrieve kernel path, first hop: L1 (a CPU tier) to a GPU staging buffer.
    n = _kv_node(35, "chunk_copy")
    c = n.data_op.kv.chunk_copy
    c.chunk_hash = -7  # signed: hashes may use the full int64 range
    c.rank_id = 0
    c.src.kind, c.src.backing, c.src.label = KV_KIND_TIER, KV_BACKING_CPU, "L1"
    c.dst.kind, c.dst.backing = KV_KIND_BUFFER, KV_BACKING_GPU
    c.bytes = 1 << 33
    m = _roundtrip(n).data_op.kv
    assert m.WhichOneof("detail") == "chunk_copy"
    c = m.chunk_copy
    assert c.chunk_hash == -7 and c.bytes == 1 << 33
    assert c.HasField("rank_id") and c.rank_id == 0  # rank 0 is distinct from unset
    assert (c.src.kind, c.src.backing, c.src.label) == (KV_KIND_TIER, KV_BACKING_CPU, "L1")
    assert (c.dst.kind, c.dst.backing, c.dst.label) == (KV_KIND_BUFFER, KV_BACKING_GPU, "")


def test_kv_chunk_copy_whole_chunk_has_no_rank():
    n = _kv_node(36, "chunk_copy")
    n.data_op.kv.chunk_copy.dst.backing = KV_BACKING_DISK
    assert not _roundtrip(n).data_op.kv.chunk_copy.HasField("rank_id")


def test_kv_global_chunk_metadata_ordered_and_aligned():
    # 3 logically ordered chunks, last one partial: 256 + 256 + 93 = 605 tokens.
    hashes, counts = [101, 205, 309], [256, 256, 93]
    for variant in ("kvr_global", "kvs_global"):
        n = _kv_node(31, variant)
        g = getattr(n.data_op.kv, variant)
        g.chunk_count = len(hashes)
        g.chunk_hashes.extend(hashes)
        g.chunk_token_counts.extend(counts)
        g = getattr(_roundtrip(n).data_op.kv, variant)
        assert list(g.chunk_hashes) == hashes
        assert list(g.chunk_token_counts) == counts
        assert g.chunk_count == len(g.chunk_hashes) == len(g.chunk_token_counts)
        assert sum(g.chunk_token_counts) == 605


def test_kv_rank_variants_reference_global():
    for variant, ref in (("kvr", "kvr_global_id"), ("kvs", "kvs_global_id")):
        n = _kv_node(32, variant)
        r = getattr(n.data_op.kv, variant)
        setattr(r, ref, 31)
        r.rank_id = 1
        r.thread_id = 7
        r = getattr(_roundtrip(n).data_op.kv, variant)
        assert (getattr(r, ref), r.rank_id, r.thread_id) == (31, 1, 7)


def test_inference_request_clears_other_op_info():
    n = Node(id=33, type=INFERENCE_LIFECYCLE_NODE)
    n.data_op.type = DATA_OP_KV_MGMT
    n.inference_lifecycle.request.conversation_id = "conv-a"
    assert n.WhichOneof("op_info") == "inference_lifecycle"
    assert not n.HasField("data_op")


def test_subgraph_end_points_at_request_and_kv_starts():
    starts = [
        Node(id=40, type=INFERENCE_LIFECYCLE_NODE),
        _kv_node(41, "kvr_global"),
        _kv_node(42, "kvr"),
        _kv_node(43, "kvs_global"),
        _kv_node(44, "kvs"),
        _kv_node(45, "kvt"),
    ]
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
