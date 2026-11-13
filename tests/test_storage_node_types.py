"""Schema-level tests: typed storage node types + StorageInfo (PR #216)."""
from chakra.schema.protobuf.et_def_pb2 import (
    Node,
    COMP_NODE,
    STORAGE_NODE,
    DATA_OP_NODE,
    DATA_OP_DATALOADER,
    DATA_OP_CHECKPOINT,
    DATA_OP_KV_TRANSFER,
)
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
    assert DATA_OP_KV_TRANSFER == 3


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
