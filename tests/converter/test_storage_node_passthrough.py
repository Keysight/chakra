"""Confirm the typed STORAGE_NODE / DATA_OP_NODE node types coexist with the
existing chakra schema and don't break PyTorchConverter / PyTorchNode imports.

This is a sanity check that the PR #216 schema adoption is transparent to
the existing converter pipeline. The storage_pass that *promotes*
overlay-emitted nodes to typed nodes is covered by test_storage_pass.py.
"""
from chakra.schema.protobuf.et_def_pb2 import (
    Node,
    COMP_NODE,
    COMM_SEND_NODE,
    COMM_RECV_NODE,
    COMM_COLL_NODE,
    STORAGE_NODE,
    DATA_OP_NODE,
    DATA_OP_DATALOADER,
    DATA_OP_CHECKPOINT,
)


def test_pytorch_converter_imports_with_new_schema():
    # If schema changes broke binding generation, this import fails.
    from chakra.src.converter.pytorch_converter import PyTorchConverter
    assert PyTorchConverter is not None


def test_pytorch_node_imports_with_new_schema():
    from chakra.src.converter.pytorch_node import PyTorchNode
    assert PyTorchNode is not None


def test_node_with_new_type_serializes_alongside_legacy():
    """A protobuf trace mixing legacy and new types serializes round-trip."""
    n_comp = Node(id=1, name="aten::add", type=COMP_NODE)
    n_stor = Node(id=2, name="storage_op|storage_level=fs|fs_op=read|pathname=file:///x",
                  type=STORAGE_NODE)
    n_batch = Node(id=3, name="batch|func=D.__getitem__|dataset_idx=0|worker_id=0",
                   type=DATA_OP_NODE)
    n_batch.data_op.type = DATA_OP_DATALOADER
    n_ckpt = Node(id=4, name="checkpoint|step=42", type=DATA_OP_NODE)
    n_ckpt.data_op.type = DATA_OP_CHECKPOINT

    for n in (n_comp, n_stor, n_batch, n_ckpt):
        buf = n.SerializeToString()
        restored = Node()
        restored.ParseFromString(buf)
        assert restored.id == n.id
        assert restored.name == n.name
        assert restored.type == n.type
        assert restored.WhichOneof("op_info") == n.WhichOneof("op_info")


def test_new_types_distinct_from_existing():
    new = {STORAGE_NODE, DATA_OP_NODE}
    existing = {COMP_NODE, COMM_SEND_NODE, COMM_RECV_NODE, COMM_COLL_NODE}
    assert new.isdisjoint(existing)
