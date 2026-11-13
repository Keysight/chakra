"""Storage I/O converter pass — typed storage schema (chakra PR #216).

Promotes nodes produced by the storage_overlay capture pipeline:

- ``storage_op|...`` name kv (Python overlay FS markers) → ``STORAGE_NODE``
  with ``Node.storage`` (``StorageInfo``) populated from the typed attr
  contract (spec §4.1) when ``storage_level`` is present.
- ``batch|...`` and legacy ``dataloader_sync|...`` → ``DATA_OP_NODE`` with
  ``Node.data_op.type = DATA_OP_DATALOADER`` (DataLoader work: __getitem__
  regions, per-batch sync).
- ``checkpoint|...`` → ``DATA_OP_NODE`` with ``Node.data_op.type =
  DATA_OP_CHECKPOINT`` (attrs only, no StorageInfo).
- ``chakra_global_metadata|...`` → lifted into GlobalMetadata; the lift
  always stamps ``storage_schema`` so the .et self-identifies its format.
- Nodes with a ``storage_level`` *attr* but a non-overlay name (the eBPF
  inject's BPF_* supernodes) → ``STORAGE_NODE`` + ``StorageInfo`` from attrs.

The contract fields, mapped mechanically (capture owns semantics):
  storage_level: fs|page|block|device
  common: idx + worker_id (the sample index and owning worker; carried on
          every level so a consumer can group I/O by sample)
  fs:    fs_op + pathname/fd/offset/size_bytes/flags
  page:  page_op + inode/page_index/nr_pages
  block: block_op + block_event + device/lba/nr_sectors/req_op_flags
  device: no typed detail (PR #216) — the read rides on attrs
          disk/opcode/slba/nlb

Also provides ``bridge_thread_roots`` and ``cleanup_worker_proc_artifacts``
(defensive post-conversion passes; see their docstrings).

See the design doc at /Users/mihailes/src/storage/docs/superpowers/specs/.
"""
from __future__ import annotations
from typing import Dict

from chakra.schema.protobuf.et_def_pb2 import (
    AttributeProto,
    Node,
    DATA_OP_NODE,
    DATA_OP_DATALOADER,
    DATA_OP_CHECKPOINT,
    STORAGE_NODE,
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

# Stamped into GlobalMetadata by apply_storage_pass. Bump on contract changes.
STORAGE_SCHEMA_VERSION = "typed-storage-v1"

_KIND_STORAGE = "storage_op"
_KIND_BATCH = "batch"
_KIND_CHECKPOINT = "checkpoint"
_KIND_DATALOADER_SYNC = "dataloader_sync"  # legacy head emitted by batch_sync
_KIND_GLOBAL_METADATA = "chakra_global_metadata"
_PER_NODE_KINDS = (
    _KIND_STORAGE, _KIND_BATCH, _KIND_CHECKPOINT, _KIND_DATALOADER_SYNC,
)
_LIFT_KINDS = (_KIND_GLOBAL_METADATA,)
_ALL_KINDS = _PER_NODE_KINDS + _LIFT_KINDS

_LEVELS = {
    "fs": STORAGE_LEVEL_FS,
    "page": STORAGE_LEVEL_PAGE,
    "block": STORAGE_LEVEL_BLOCK,
    "device": STORAGE_LEVEL_DEVICE,
}
_FS_OPS = {
    "open": FsOp.FS_OP_OPEN,
    "close": FsOp.FS_OP_CLOSE,
    "read": FsOp.FS_OP_READ,
    "write": FsOp.FS_OP_WRITE,
    "pread": FsOp.FS_OP_PREAD,
    "pwrite": FsOp.FS_OP_PWRITE,
    "fsync": FsOp.FS_OP_FSYNC,
    "fdatasync": FsOp.FS_OP_FDATASYNC,
    "sync_file_range": FsOp.FS_OP_SYNC_FILE_RANGE,
}
_PAGE_OPS = {
    "add_to_cache": PageOp.PAGE_OP_ADD_TO_CACHE,
    "dirty": PageOp.PAGE_OP_DIRTY,
    "readahead_sync": PageOp.PAGE_OP_READAHEAD_SYNC,
    "readahead_async": PageOp.PAGE_OP_READAHEAD_ASYNC,
}
_BLOCK_OPS = {
    "read": BlockOp.BLOCK_OP_READ,
    "write": BlockOp.BLOCK_OP_WRITE,
    "flush": BlockOp.BLOCK_OP_FLUSH,
}
_BLOCK_EVENTS = {
    "queue": BlockOp.BLOCK_EVENT_QUEUE,
    "get": BlockOp.BLOCK_EVENT_GET,
    "insert": BlockOp.BLOCK_EVENT_INSERT,
    "dispatch": BlockOp.BLOCK_EVENT_DISPATCH,
    "complete": BlockOp.BLOCK_EVENT_COMPLETE,
}

_THREAD_ROOT_NAMES = (
    "[pytorch|profiler|execution_trace|thread]",
    "[pytorch|profiler|execution_graph|thread]",  # legacy
)


def _parse(name: str) -> tuple[str, dict[str, str]] | None:
    """Parse a structured record_function name. Returns None for non-overlay names."""
    if "|" not in name:
        return None
    head, _, rest = name.partition("|")
    if head not in _ALL_KINDS:
        return None
    fields: dict[str, str] = {}
    for part in rest.split("|"):
        if "=" not in part:
            return None
        k, _, v = part.partition("=")
        fields[k] = v
    return head, fields


def _set_attr_value(attr: AttributeProto, raw: str) -> None:
    """Type-coerce a string value into an AttributeProto value field.

    True/False -> bool_val
    Non-negative integers -> uint64_val
    Negative integers -> int64_val
    Anything else -> string_val (incl. URIs, op names, backend hints)
    """
    if raw in ("True", "False"):
        attr.bool_val = raw == "True"
        return
    try:
        i = int(raw)
        if i < 0:
            attr.int64_val = i
        else:
            attr.uint64_val = i
        return
    except ValueError:
        pass
    attr.string_val = raw


def _uint(fields: dict[str, str], key: str) -> int | None:
    raw = fields.get(key)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _populate_storage_info(node: Node, fields: dict[str, str]) -> bool:
    """Fill ``node.storage`` from contract fields. Returns False when the
    node carries no recognizable ``storage_level`` (node left untyped)."""
    level = _LEVELS.get(fields.get("storage_level", ""))
    if level is None:
        return False
    node.storage.level = level
    if level == STORAGE_LEVEL_FS:
        fs = node.storage.fs
        fs.op = _FS_OPS.get(fields.get("fs_op", ""), FsOp.FS_OP_UNKNOWN)
        if "pathname" in fields:
            fs.pathname = fields["pathname"]
        for key in ("fd", "offset", "size_bytes", "flags"):
            v = _uint(fields, key)
            if v is not None:
                setattr(fs, key, v)
    elif level == STORAGE_LEVEL_PAGE:
        pg = node.storage.page
        pg.op = _PAGE_OPS.get(fields.get("page_op", ""), PageOp.PAGE_OP_UNKNOWN)
        for key in ("inode", "page_index", "nr_pages"):
            v = _uint(fields, key)
            if v is not None:
                setattr(pg, key, v)
    elif level == STORAGE_LEVEL_BLOCK:
        blk = node.storage.block
        blk.op = _BLOCK_OPS.get(fields.get("block_op", ""), BlockOp.BLOCK_OP_UNKNOWN)
        blk.queue_event = _BLOCK_EVENTS.get(
            fields.get("block_event", ""), BlockOp.BLOCK_EVENT_UNKNOWN)
        if "device" in fields:
            blk.device = fields["device"]
        for key in ("lba", "nr_sectors", "req_op_flags"):
            v = _uint(fields, key)
            if v is not None:
                setattr(blk, key, v)
    # STORAGE_LEVEL_DEVICE: no typed detail by design (PR #216) — attrs only.
    return True


# §4.1 typed attr contract keys, in canonical order. The eBPF inject writes
# these as host-JSON node attrs on BPF_* supernodes; PyTorchNode setattr()s
# every host-JSON attr onto itself, but get_protobuf_node only copies a fixed
# attr set — so the converter must pass these through explicitly for
# apply_storage_pass's attr-driven path to see them.
_CONTRACT_KEYS = (
    "storage_level",
    "idx", "worker_id",
    "fs_op", "pathname", "fd", "offset", "size_bytes", "flags",
    "page_op", "inode", "page_index", "nr_pages",
    "block_op", "block_event", "device", "lba", "nr_sectors", "req_op_flags",
    "disk", "opcode", "slba", "nlb",
)

# Block-lifecycle timestamps (spec §5: one node per bio, emitted at
# completion, Q/G/I/D timestamps carried as attrs for latency breakdown).
# 0 means "lifecycle point not observed" (e.g. dispatch off a kworker).
_BLOCK_TS_KEYS = (
    "ts_queue_ns", "ts_getrq_ns", "ts_insert_ns",
    "ts_issue_ns", "ts_complete_ns",
)


def contract_attr_protos(json_node) -> list[AttributeProto]:
    """AttributeProto entries for any §4.1 contract attrs and §5
    block-lifecycle timestamps present on a parsed PyTorchNode. Called by
    get_protobuf_node so the typed contract survives JSON→protobuf
    conversion."""
    out: list[AttributeProto] = []
    for key in _CONTRACT_KEYS + _BLOCK_TS_KEYS:
        val = getattr(json_node, key, None)
        if val is None:
            continue
        attr = AttributeProto(name=key)
        _set_attr_value(attr, str(val))
        out.append(attr)
    return out


def _attr_fields(node: Node) -> dict[str, str]:
    """Flatten existing AttributeProto entries to {name: str(value)} for the
    attr-driven path (eBPF inject supernodes carry the contract as attrs)."""
    out: dict[str, str] = {}
    for a in node.attr:
        which = a.WhichOneof("value")
        if which is None:
            continue
        out[a.name] = str(getattr(a, which))
    return out


def apply_storage_pass(node_map: Dict[int, Node]) -> dict[str, str]:
    """Promote overlay/inject nodes in place; lift global metadata.

    Mutates ``node_map``:
      - ``storage_op|...`` → STORAGE_NODE (+ StorageInfo when the typed
        contract fields are present); parsed kv appended as attrs.
      - ``batch|...`` / ``dataloader_sync|...`` → DATA_OP_NODE +
        data_op.type=DATA_OP_DATALOADER (kv as attrs).
      - ``checkpoint|...`` → DATA_OP_NODE + data_op.type=DATA_OP_CHECKPOINT
        (kv as attrs).
      - ``chakra_global_metadata|...`` → removed; fields returned.
      - Non-overlay-named nodes with a ``storage_level`` attr (BPF_*
        supernodes) → STORAGE_NODE + StorageInfo from those attrs.

    Returns the merged global-metadata dict, always including
    ``storage_schema`` = STORAGE_SCHEMA_VERSION. The caller adds these to
    the trace's ``GlobalMetadata`` at write time.
    """
    lifted_global: dict[str, str] = {"storage_schema": STORAGE_SCHEMA_VERSION}
    to_drop: list[int] = []

    for nid, n in node_map.items():
        parsed = _parse(n.name)
        if parsed is not None:
            kind, fields = parsed
            if kind == _KIND_GLOBAL_METADATA:
                lifted_global.update(fields)
                to_drop.append(nid)
                continue
            if kind in (_KIND_BATCH, _KIND_DATALOADER_SYNC):
                n.type = DATA_OP_NODE
                n.data_op.type = DATA_OP_DATALOADER
            elif kind == _KIND_CHECKPOINT:
                n.type = DATA_OP_NODE
                n.data_op.type = DATA_OP_CHECKPOINT
            else:  # _KIND_STORAGE
                n.type = STORAGE_NODE
                _populate_storage_info(n, fields)
            for k, v in fields.items():
                attr = n.attr.add()
                attr.name = k
                _set_attr_value(attr, v)
            continue

        # Attr-driven path: ebpf_inject/blktrace supernodes have display
        # names (BPF_*|...) that aren't overlay kinds, but carry the typed
        # contract as explicit node attrs (set by append_supernode).
        fields = _attr_fields(n)
        if "storage_level" in fields:
            n.type = STORAGE_NODE
            _populate_storage_info(n, fields)

    for nid in to_drop:
        del node_map[nid]

    return lifted_global


def bridge_thread_roots(node_map: Dict[int, Node]) -> int:
    """Defensive post-conversion bridge: ensure all
    ``[pytorch|profiler|execution_trace|thread]`` roots in the same
    chakra ET are weakly connected via ``data_deps``.

    PyTorch's ``ExecutionTraceObserver`` creates a fresh thread root
    each time a ``RecordFunction`` event fires on a previously-unseen
    OS thread. Chakra's ``convert_ctrl_dep_to_data_dep`` propagates
    parent→child relationships into ``data_deps`` per-root, but does
    not bridge sibling thread roots — so a multi-threaded process
    produces a chakra ET with one weakly-connected component per
    thread root. For consumers that want to traverse the whole graph
    (e.g. component-counting validators, replay tools), this fragments
    what should logically be one trace.

    The bridge: pick the thread root with the smallest id as the
    "primary" (typically the main thread; observed in practice as the
    one that hosts the bulk of the events) and add a ``data_deps``
    edge from each other thread root to the primary. The edge is
    semantically harmless (it expresses "this thread's events depend
    on the process having reached the main thread state") and produces
    a single weakly-connected component.

    Idempotent: if the bridge already exists, no edge is added. No-op
    when there's 0 or 1 thread root.

    Returns the number of bridge edges added.
    """
    thread_roots = sorted(
        (n for n in node_map.values() if n.name in _THREAD_ROOT_NAMES),
        key=lambda n: n.id,
    )
    if len(thread_roots) <= 1:
        return 0
    primary = thread_roots[0]
    added = 0
    for tr in thread_roots[1:]:
        if primary.id in tr.data_deps:
            continue
        tr.data_deps.append(primary.id)
        added += 1
    return added


_WORKER_PROC_NAME_PREFIX = "[storage_overlay|worker_proc"


def cleanup_worker_proc_artifacts(node_map: Dict[int, Node]) -> int:
    """Align ``data_deps`` with ``ctrl_deps`` on ``worker_proc`` nodes.

    Two problems chakra's ``convert_ctrl_dep_to_data_dep`` heuristic
    introduces after ``storage_overlay/trace_merge`` reparents each
    worker as a child of the main thread root:

    1. **Spurious cross-process edges.** The heuristic chains sibling
       children of a parent via ``last_visited_non_gpu`` — on each
       non-GPU visit it appends the previously-visited non-GPU node's
       id to ``data_deps``. So when the traversal moves from main's
       last leaf (e.g. ``CHECKPOINT after_save``, id=725) into
       ``worker_proc/0`` (id=726), it links them even though they sit
       in different OS processes and have no real causal relationship.
    2. **Missing legitimate parent.** Conversely, the legitimate
       structural parent (main thread root, set in ``ctrl_deps`` by
       ``storage_overlay/trace_merge``) never lands in ``data_deps``
       on its own. Downstream consumers that walk ``data_deps`` thus
       see ``worker_proc`` as a free-floating root.

    Fix: set ``worker_proc.data_deps`` = ``worker_proc.ctrl_deps``
    (exact mirror). The structural parent edge is now visible in both
    fields; spurious edges are dropped.

    Returns the number of ``worker_proc`` nodes whose ``data_deps``
    were updated.
    """
    edited = 0
    for n in node_map.values():
        if not n.name.startswith(_WORKER_PROC_NAME_PREFIX):
            continue
        desired = list(n.ctrl_deps)
        if list(n.data_deps) != desired:
            del n.data_deps[:]
            n.data_deps.extend(desired)
            edited += 1
    return edited
