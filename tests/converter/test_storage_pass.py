"""Tests for the storage_pass converter pass (typed storage schema, PR #216).

Verifies that overlay-emitted record_function name patterns are promoted to
typed STORAGE_NODE / DATA_OP_NODE nodes with ``Node.storage`` (StorageInfo)
populated from the §4.1 attr contract, that eBPF inject supernodes are typed
from their node attrs, and that ``chakra_global_metadata|...`` regions are
lifted out of the graph into the trace's GlobalMetadata.
"""
from chakra.schema.protobuf.et_def_pb2 import (
    Node,
    COMP_NODE,
    METADATA_NODE,
    STORAGE_NODE,
    DATA_OP_NODE,
    DATA_OP_DATALOADER,
    DATA_OP_CHECKPOINT,
)
from chakra.schema.protobuf.storage_pb2 import (
    BlockOp,
    FsOp,
    PageOp,
    STORAGE_LEVEL_BLOCK,
    STORAGE_LEVEL_DEVICE,
    STORAGE_LEVEL_FS,
    STORAGE_LEVEL_PAGE,
)
from chakra.src.converter.storage_pass import (
    STORAGE_SCHEMA_VERSION,
    apply_storage_pass,
    bridge_thread_roots,
    cleanup_worker_proc_artifacts,
)


def _node(id_: int, name: str, type_=COMP_NODE, **attrs) -> Node:
    """Build a Node with name + optional typed attrs (the post-conversion
    shape of an ebpf_inject supernode)."""
    n = Node(id=id_, name=name, type=type_)
    for k, v in attrs.items():
        a = n.attr.add()
        a.name = k
        if isinstance(v, bool):
            a.bool_val = v
        elif isinstance(v, int):
            if v >= 0:
                a.uint64_val = v
            else:
                a.int64_val = v
        else:
            a.string_val = str(v)
    return n


def _attrs(node: Node) -> dict:
    out = {}
    for a in node.attr:
        f = a.WhichOneof("value")
        out[a.name] = getattr(a, f) if f is not None else None
    return out


def _map(*nodes: Node) -> dict[int, Node]:
    return {n.id: n for n in nodes}


# ---- name-kv path: storage_op → STORAGE_NODE + StorageInfo ----------------


def test_fs_read_marker_becomes_typed_storage_node():
    m = _map(_node(1, "storage_op|storage_level=fs|fs_op=read|func=read|"
                      "pathname=file:///tmp/item.bin|size_bytes=4096|dataset_idx=7"))
    apply_storage_pass(m)
    n = m[1]
    assert n.type == STORAGE_NODE
    assert n.storage.level == STORAGE_LEVEL_FS
    assert n.storage.WhichOneof("detail") == "fs"
    assert n.storage.fs.op == FsOp.FS_OP_READ
    assert n.storage.fs.pathname == "file:///tmp/item.bin"
    assert n.storage.fs.size_bytes == 4096
    # kv fields are still appended as generic attrs (viz/groundtruth use them)
    assert _attrs(n)["dataset_idx"] == 7


def test_fs_op_strings_map_to_enum():
    cases = {
        "open": FsOp.FS_OP_OPEN,
        "close": FsOp.FS_OP_CLOSE,
        "write": FsOp.FS_OP_WRITE,
        "pread": FsOp.FS_OP_PREAD,
        "pwrite": FsOp.FS_OP_PWRITE,
        "fsync": FsOp.FS_OP_FSYNC,
        "fdatasync": FsOp.FS_OP_FDATASYNC,
        "sync_file_range": FsOp.FS_OP_SYNC_FILE_RANGE,
        "bogus": FsOp.FS_OP_UNKNOWN,
    }
    for i, (op, want) in enumerate(cases.items(), start=1):
        n = _node(i, f"storage_op|storage_level=fs|fs_op={op}")
        apply_storage_pass({i: n})
        assert n.type == STORAGE_NODE
        assert n.storage.fs.op == want, op


def test_batch_kind_becomes_batch_node():
    m = _map(_node(1, "batch|func=ImageFolder.__getitem__|dataset_idx=42|worker_id=0"))
    apply_storage_pass(m)
    assert m[1].type == DATA_OP_NODE
    assert m[1].data_op.type == DATA_OP_DATALOADER
    assert not m[1].HasField("storage")
    assert _attrs(m[1])["dataset_idx"] == 42


def test_dataloader_sync_head_becomes_batch_node():
    m = _map(_node(1, "dataloader_sync|batch_id=3"))
    apply_storage_pass(m)
    assert m[1].type == DATA_OP_NODE
    assert m[1].data_op.type == DATA_OP_DATALOADER


def test_checkpoint_kind_unchanged_meaning():
    m = _map(_node(1, "checkpoint|uri=file:///tmp/ckpt.pt|func=torch.save|"
                      "total_bytes=1048576|checkpoint_id=torch_save:5"))
    apply_storage_pass(m)
    assert m[1].type == DATA_OP_NODE
    assert m[1].data_op.type == DATA_OP_CHECKPOINT
    assert not m[1].HasField("storage")
    assert _attrs(m[1])["checkpoint_id"] == "torch_save:5"


def test_storage_op_without_level_stays_untyped_storage_node():
    # mmap_hook / fsspec_callback / dcp_patch keep legacy keys in Phase A.
    m = _map(_node(1, "storage_op|op=mmap|uri=file:///tmp/x.npy"))
    apply_storage_pass(m)
    assert m[1].type == STORAGE_NODE
    assert not m[1].HasField("storage")


def test_unknown_pattern_left_alone():
    m = _map(_node(4, "aten::add"), _node(5, "ProfilerStep#3"))
    before = {nid: (n.name, n.type) for nid, n in m.items()}
    apply_storage_pass(m)
    after = {nid: (n.name, n.type) for nid, n in m.items()}
    assert before == after
    assert not m[4].HasField("storage")


def test_pass_preserves_node_id_for_dep_references():
    m = _map(
        _node(10, "storage_op|storage_level=fs|fs_op=read|pathname=file:///x"),
        Node(id=11, name="follow", type=COMP_NODE, ctrl_deps=[10]),
    )
    apply_storage_pass(m)
    # storage_op was promoted, but id 10 is preserved → dep edge stays valid.
    assert m[10].id == 10
    assert m[11].ctrl_deps == [10]


def test_metadata_typed_input_still_promotable_when_name_matches():
    # If a node has name = storage_op|... but is currently METADATA_NODE
    # (e.g. observer fallback), the pass still promotes it.
    m = _map(_node(20, "storage_op|storage_level=fs|fs_op=read|pathname=file:///z",
                   type_=METADATA_NODE))
    apply_storage_pass(m)
    assert m[20].type == STORAGE_NODE


def test_negative_int_kv_uses_int64_val():
    m = _map(_node(30, "storage_op|storage_level=fs|fs_op=read|"
                       "pathname=file:///x|dataset_idx=-1"))
    apply_storage_pass(m)
    assert _attrs(m[30])["dataset_idx"] == -1


def test_string_value_with_dots_and_slashes_stays_string():
    m = _map(_node(40, "storage_op|storage_level=fs|fs_op=read|"
                       "pathname=s3://bucket/key"))
    apply_storage_pass(m)
    assert _attrs(m[40])["pathname"] == "s3://bucket/key"
    assert m[40].storage.fs.pathname == "s3://bucket/key"


# ---- attr-driven path: eBPF inject supernodes ------------------------------


def test_bpf_block_supernode_typed_from_attrs():
    n = _node(9, "BPF_BLOCK_IO|dev=259:0|idx=42|worker_id=0|op_id=5|bytes=4096|count=1",
              ebpf_event_class="block_io", storage_level="block",
              block_op="read", block_event="complete", device="259:0",
              bytes=4096, count=1)
    apply_storage_pass({9: n})
    assert n.type == STORAGE_NODE
    assert n.storage.level == STORAGE_LEVEL_BLOCK
    assert n.storage.block.op == BlockOp.BLOCK_OP_READ
    assert n.storage.block.queue_event == BlockOp.BLOCK_EVENT_COMPLETE
    assert n.storage.block.device == "259:0"


def test_bpf_page_supernode_typed_from_attrs():
    n = _node(9, "BPF_MMAP_FILL|dev=259|idx=3|worker_id=0|op_id=1|bytes=8192|count=2",
              storage_level="page", page_op="add_to_cache",
              inode=131, nr_pages=2)
    apply_storage_pass({9: n})
    assert n.storage.level == STORAGE_LEVEL_PAGE
    assert n.storage.page.op == PageOp.PAGE_OP_ADD_TO_CACHE
    assert n.storage.page.inode == 131
    assert n.storage.page.nr_pages == 2


def test_nvme_supernode_device_level_no_detail():
    n = _node(9, "BPF_NVME_IO|dev=nvme0n1|idx=-1|worker_id=-1|op_id=-1|bytes=512|count=1",
              storage_level="device", bytes=512)
    apply_storage_pass({9: n})
    assert n.type == STORAGE_NODE
    assert n.storage.level == STORAGE_LEVEL_DEVICE
    assert n.storage.WhichOneof("detail") is None


def test_contract_attrs_promote_common_and_device_fields():
    """idx/worker_id (universal) and the device read (disk/opcode/slba/nlb)
    survive JSON->protobuf via the attr contract. get_protobuf_node copies only
    a fixed attr set, so these must be in the contract or they are silently
    dropped -- matching the canonical DEVICE representation (attrs, no
    submessage) and carrying sample attribution on every storage level."""
    from types import SimpleNamespace
    from chakra.src.converter.storage_pass import contract_attr_protos

    json_node = SimpleNamespace(
        storage_level="device", idx=42, worker_id=3,
        disk="nvme0n1", opcode=2, slba=345139872, nlb=31)
    promoted = {a.name: getattr(a, a.WhichOneof("value"))
                for a in contract_attr_protos(json_node)}
    assert promoted["idx"] == 42
    assert promoted["worker_id"] == 3
    assert promoted["disk"] == "nvme0n1"
    assert promoted["opcode"] == 2
    assert promoted["slba"] == 345139872
    assert promoted["nlb"] == 31


def test_plain_node_with_attrs_but_no_storage_level_untouched():
    n = _node(9, "aten::conv2d", tid=7, scope=0)
    apply_storage_pass({9: n})
    assert n.type == COMP_NODE
    assert not n.HasField("storage")


# ---- chakra_global_metadata lifting ----------------------------------------


def test_global_metadata_node_is_lifted_and_removed():
    m = _map(
        _node(100, "chakra_global_metadata|backend_type=nvmeof_tcp|target=127.0.0.1:4420"),
        _node(101, "storage_op|storage_level=fs|fs_op=read|pathname=file:///x"),
    )
    lifted = apply_storage_pass(m)
    assert lifted["backend_type"] == "nvmeof_tcp"
    assert lifted["target"] == "127.0.0.1:4420"
    assert 100 not in m
    assert 101 in m
    assert m[101].type == STORAGE_NODE


def test_schema_stamp_present_even_without_metadata_node():
    lifted = apply_storage_pass({})
    assert lifted == {"storage_schema": STORAGE_SCHEMA_VERSION}


def test_per_node_attrs_do_not_carry_backend_type_or_target():
    """The overlay no longer stamps backend_type/target on every node, so a
    storage_op|... region without those fields should remain clean."""
    m = _map(_node(300, "storage_op|storage_level=fs|fs_op=read|"
                        "pathname=file:///x|dataset_idx=0"))
    apply_storage_pass(m)
    a = _attrs(m[300])
    assert "backend_type" not in a
    assert "target" not in a
    assert a["dataset_idx"] == 0


def test_multiple_global_metadata_regions_merge():
    """Defensive: if two metadata regions appear (e.g. enable called twice),
    the lifted dict reflects the latter values."""
    m = _map(
        _node(400, "chakra_global_metadata|backend_type=local_nvme"),
        _node(401, "chakra_global_metadata|backend_type=nvmeof_tcp|target=127.0.0.1:4420"),
    )
    lifted = apply_storage_pass(m)
    assert lifted["backend_type"] == "nvmeof_tcp"
    assert lifted["target"] == "127.0.0.1:4420"
    assert 400 not in m and 401 not in m


# -- bridge_thread_roots tests ----------------------------------------------


def _thread_root(id_: int) -> Node:
    return Node(id=id_, name="[pytorch|profiler|execution_trace|thread]", type=COMP_NODE)


def test_bridge_no_op_when_no_thread_roots():
    m = _map(_node(1, "aten::empty"))
    added = bridge_thread_roots(m)
    assert added == 0
    assert list(m[1].data_deps) == []


def test_bridge_no_op_with_single_thread_root():
    m = _map(_thread_root(2), _node(3, "aten::empty"))
    added = bridge_thread_roots(m)
    assert added == 0
    assert list(m[2].data_deps) == []


def test_bridge_links_secondary_thread_root_to_primary():
    """With two thread roots, the second's data_deps gains the first's id.
    Primary is chosen by smallest id (typical: main thread)."""
    m = _map(
        _thread_root(2),   # primary
        _thread_root(50),  # secondary
        _node(3, "aten::a"),
        _node(51, "aten::b"),
    )
    added = bridge_thread_roots(m)
    assert added == 1
    assert 2 in list(m[50].data_deps), m[50].data_deps
    assert list(m[2].data_deps) == []  # primary unchanged


def test_bridge_links_all_secondaries_when_more_than_two():
    m = _map(
        _thread_root(2),   # primary
        _thread_root(20),  # secondary
        _thread_root(40),  # tertiary
    )
    added = bridge_thread_roots(m)
    assert added == 2
    assert 2 in list(m[20].data_deps)
    assert 2 in list(m[40].data_deps)


def test_bridge_is_idempotent():
    """Running the bridge twice should not double-link."""
    m = _map(
        _thread_root(2),
        _thread_root(20),
    )
    n1 = bridge_thread_roots(m)
    n2 = bridge_thread_roots(m)
    assert n1 == 1
    assert n2 == 0
    assert list(m[20].data_deps) == [2]


def test_bridge_handles_legacy_execution_graph_thread_root():
    """Older traces use [pytorch|profiler|execution_graph|thread]; the
    bridge should treat both name styles equivalently."""
    m = _map(
        Node(id=2, name="[pytorch|profiler|execution_graph|thread]", type=COMP_NODE),
        Node(id=20, name="[pytorch|profiler|execution_trace|thread]", type=COMP_NODE),
    )
    added = bridge_thread_roots(m)
    assert added == 1
    # Primary is id=2 (smallest); 20 gets the data_deps edge.
    assert list(m[20].data_deps) == [2]
    assert list(m[2].data_deps) == []


# -- cleanup_worker_proc_artifacts tests ------------------------------------

def _worker_proc(id_: int, wid: int = 0) -> Node:
    return Node(id=id_, name=f"[storage_overlay|worker_proc|wid={wid}]",
                type=COMP_NODE)


def test_cleanup_drops_spurious_data_dep_and_keeps_parent():
    """When convert_ctrl_dep_to_data_dep's last_visited_non_gpu heuristic
    has linked a worker_proc to the previous main-process leaf (e.g.
    CHECKPOINT), cleanup_worker_proc_artifacts must drop that edge AND
    ensure the legitimate ctrl_deps parent is present in data_deps."""
    wp = _worker_proc(726)
    wp.ctrl_deps.append(2)            # legitimate parent (main thread root)
    wp.data_deps.append(725)          # spurious — CHECKPOINT id=725 in main
    wp.data_deps.append(2)            # legitimate — chakra ctrl→data edge
    m = _map(wp)
    edited = cleanup_worker_proc_artifacts(m)
    assert edited == 1
    assert list(m[726].data_deps) == [2]


def test_cleanup_adds_parent_when_data_deps_was_empty():
    """The legitimate parent edge must be in data_deps even when chakra's
    heuristic didn't add it (only added a now-stripped spurious one).
    Downstream consumers that walk data_deps must see worker_proc as
    attached to its main thread root, not as a free-floating root."""
    wp = _worker_proc(726)
    wp.ctrl_deps.append(2)            # parent = main thread root
    # data_deps left empty — chakra added only a spurious edge that some
    # earlier pass already stripped, or never set anything because of
    # traversal ordering.
    m = _map(wp)
    edited = cleanup_worker_proc_artifacts(m)
    assert edited == 1
    assert list(m[726].data_deps) == [2]


def test_cleanup_no_op_when_no_worker_proc():
    m = _map(_node(1, "aten::empty"))
    m[1].data_deps.append(42)
    edited = cleanup_worker_proc_artifacts(m)
    assert edited == 0
    assert list(m[1].data_deps) == [42]


def test_cleanup_no_op_when_worker_proc_already_aligned():
    wp = _worker_proc(726)
    wp.ctrl_deps.append(2)
    wp.data_deps.append(2)
    m = _map(wp)
    edited = cleanup_worker_proc_artifacts(m)
    assert edited == 0
    assert list(m[726].data_deps) == [2]


def test_cleanup_handles_multiple_workers():
    """Both worker_procs get aligned independently; non-worker nodes left alone."""
    wp0 = _worker_proc(726, wid=0)
    wp0.ctrl_deps.append(2)
    wp0.data_deps.extend([725, 2])      # one spurious + one good
    wp1 = _worker_proc(877, wid=1)
    wp1.ctrl_deps.append(2)
    wp1.data_deps.extend([725, 876])    # both spurious, parent missing
    other = _node(5, "aten::empty")
    other.data_deps.append(99)
    m = _map(wp0, wp1, other)
    edited = cleanup_worker_proc_artifacts(m)
    assert edited == 2
    assert list(m[726].data_deps) == [2]
    assert list(m[877].data_deps) == [2]    # parent added back
    assert list(m[5].data_deps) == [99]     # untouched


def test_cleanup_is_idempotent():
    wp = _worker_proc(726)
    wp.ctrl_deps.append(2)
    wp.data_deps.extend([725, 2])
    m = _map(wp)
    n1 = cleanup_worker_proc_artifacts(m)
    n2 = cleanup_worker_proc_artifacts(m)
    assert n1 == 1
    assert n2 == 0
    assert list(m[726].data_deps) == [2]


# ---- converter passthrough of the §4.1 contract attrs ----------------------


def test_contract_attr_protos_passthrough():
    from chakra.src.converter.storage_pass import contract_attr_protos

    class _JsonNode:
        pass

    j = _JsonNode()
    j.storage_level = "block"
    j.block_op = "read"
    j.block_event = "complete"
    j.device = "259:0"
    j.unrelated = "x"  # non-contract attrs must NOT pass through
    attrs = contract_attr_protos(j)
    assert [a.name for a in attrs] == [
        "storage_level", "block_op", "block_event", "device"]
    by_name = {a.name: a for a in attrs}
    assert by_name["storage_level"].string_val == "block"
    assert by_name["device"].string_val == "259:0"


def test_contract_attr_protos_numeric_coercion():
    from chakra.src.converter.storage_pass import contract_attr_protos

    class _JsonNode:
        pass

    j = _JsonNode()
    j.storage_level = "page"
    j.page_op = "add_to_cache"
    j.inode = 131
    j.nr_pages = 2
    attrs = contract_attr_protos(j)
    by_name = {a.name: a for a in attrs}
    assert by_name["inode"].uint64_val == 131
    assert by_name["nr_pages"].uint64_val == 2


def test_contract_attr_protos_passes_block_lifecycle_timestamps():
    from chakra.src.converter.storage_pass import contract_attr_protos

    class _JsonNode:
        pass

    j = _JsonNode()
    j.storage_level = "block"
    j.block_op = "read"
    j.ts_queue_ns = 100
    j.ts_getrq_ns = 110
    j.ts_insert_ns = 120
    j.ts_issue_ns = 130
    j.ts_complete_ns = 200
    by_name = {a.name: a for a in contract_attr_protos(j)}
    for key, want in (("ts_queue_ns", 100), ("ts_getrq_ns", 110),
                      ("ts_insert_ns", 120), ("ts_issue_ns", 130),
                      ("ts_complete_ns", 200)):
        assert by_name[key].uint64_val == want, key
