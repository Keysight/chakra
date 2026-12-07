# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Merge the per-process host JSONs of each rank into one host JSON.

Merge per-process host JSONs (main + per-worker) into a single host JSON
per rank, so chakra_converter produces one connected ET per rank.

The pre-spawn architecture (`make_worker_init_fn` + `_patched_worker_loop`)
produces one host JSON per process:

    <out>/host_rank<R>.json            main process trace
    <out>/host_rank<R>_w<W>.json       per-worker trace, one per worker

Each is independently consumable by ``chakra_converter PyTorch``. But for
consumers that want a single ET per rank (replay tools, simulators), this
module provides ``merge_per_rank`` which produces:

    <out>/host_rank<R>_merged.json     merged: main + all workers

Merge semantics: each worker keeps its real process→thread structure. The
worker's primary thread-root stays a canonical thread root, so chakra_converter
gives it its own parallel data_deps spine (one ``convert_ctrl_dep_to_data_dep``
traversal per thread root) -- exactly like a genuine multi-process DataLoader
trace. Only the structural wrappers are renamed/reparented:

    worker process-root → ``[chakra_capture|worker_proc|wid=<W>]``, reparented
        under the main trace's PROCESS root. It must be a sibling of the main
        thread root, not a child of it: under the main thread root the worker
        gets swallowed into main's single spine, which serializes all worker
        nodes after all main nodes and so contradicts the consumer→producer
        batch-sync edges, producing a cyclic graph.
    secondary worker thread → ``[chakra_capture|worker_handoff|wid=<W>|tid=<K>]``,
        reparented under its worker's primary thread root so its subtree folds
        into that worker's spine.

All worker node ids are rebased so they don't collide with main's. The main and
worker spines stay parallel; the cross-thread ``inter_thread_dep`` edges added
by ``_pair_batch_sync_edges`` are what keep the per-rank ET a single weakly-
connected component.

After merge, ``chakra_converter PyTorch --input host_rank<R>_merged.json``
produces one acyclic, connected chakra.et per rank.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

from ._patterns import decode_value, name_worker_id
from .checkpoint_total import fold_checkpoint_totals
from .fs_op_result import fold_fs_op_results


def _infer_chakra_attr_type(value: Any) -> str:
    """
    Map a Python value to the chakra-canonical attr ``type`` string.

    The host JSON uses chakra's list-of-records attr shape — every record
    is ``{"name": str, "type": str, "value": Any}`` and ``type`` is one of
    ``"bool" | "uint64" | "int64" | "double" | "string"`` (mirroring the
    types the ETObserver uses).

    The mapping:
      - ``bool``  → ``"bool"``  (checked before ``int`` because ``bool``
        is a subclass of ``int`` in Python and would otherwise be misread
        as a uint64)
      - ``int``   → ``"uint64"`` if value >= 0 else ``"int64"``
      - ``float`` → ``"double"``
      - ``str``   → ``"string"``
      - anything else → ``"string"`` (caller is responsible for the
        value being JSON-serializable; we stringify defensively at the
        call site if needed)
    """
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "uint64" if value >= 0 else "int64"
    if isinstance(value, float):
        return "double"
    if isinstance(value, str):
        return "string"
    return "string"


# Patterns for the host-JSON shapes the overlay produces.
_MAIN_RE = re.compile(r"^host_rank(\d+)\.json$")
_WORKER_RE = re.compile(r"^host_rank(\d+)_w(\d+)\.json$")
_MERGED_RE = re.compile(r"^host_rank(\d+)_merged\.json$")

# Node names ExecutionTraceObserver writes for the synthetic process /
# thread roots at the top of every host JSON.
_PROC_ROOT_NAME = "[pytorch|profiler|execution_trace|process]"
_THREAD_ROOT_NAME = "[pytorch|profiler|execution_trace|thread]"

# The worker_id every node of the main process carries; a DataLoader worker's
# nodes carry its worker index.
MAIN_PROCESS_WORKER_ID = -1


def _stamp_worker_id(node: dict, worker_id: int) -> None:
    """
    Record the process that ran ``node`` as a ``worker_id`` attr.

    A marker whose name already carries ``worker_id`` (produce, getitem) is left
    alone: a converter can turn every name field into an attr, so
    stamping it too would give the node two. Its name must agree with the process
    the node came from.
    """
    named = name_worker_id(node)
    if named is not None:
        if worker_id == MAIN_PROCESS_WORKER_ID and named == 0:
            raise ValueError(
                f"node {node['id']} {node['name']!r} marks the main process as worker_id=0: "
                f"the capture predates main-process worker_id={MAIN_PROCESS_WORKER_ID} "
                "and is not supported. Re-capture it."
            )
        if named != worker_id:
            raise ValueError(
                f"node {node['id']} {node['name']!r} names worker_id={named} "
                f"but was recorded by the process with worker_id={worker_id}"
            )
        return
    node["attrs"].append({"name": "worker_id", "type": _infer_chakra_attr_type(worker_id), "value": worker_id})


def merge_per_rank(output_dir: str, rank: int) -> str:  # noqa: C901 (copied as is: one pass over main and workers)
    """
    Merge per-worker host JSONs into the main host JSON of one rank.

    Merge per-worker host JSONs into the main host JSON for ``rank``,
    writing the result to ``host_rank<rank>_merged.json`` in the same dir.

    Each worker keeps its own thread root so chakra_converter gives it an
    independent data_deps spine -- ``convert_ctrl_dep_to_data_dep`` runs once
    per thread root.
    The cross-thread ``inter_thread_dep`` edges added by
    ``_pair_batch_sync_edges`` keep main and all workers a single connected
    component without forcing them into one serial spine.

    Hiding the worker thread roots collapsed everything
    into one spine, which serializes all worker nodes after all main nodes and
    so contradicts the consumer->producer batch-sync edges, producing a cyclic graph.

    Node remapping per worker:

      worker process root → ``[chakra_capture|worker_proc|wid=<W>]``,
          reparented under main's *process* root. It must be a sibling of
          main's thread root, not a child of it -- a worker hung under main's
          thread root gets swallowed into main's single traversal.
      first worker thread → kept as the ``[...|thread]`` root name so chakra's
          ``is_root_node`` matches it and it gets its own parallel spine.
      any secondary thread → ``[chakra_capture|worker_handoff|wid=<W>|tid=<K>]``,
          renamed (so it is not a separate root) and reparented under this
          worker's primary thread root, so its subtree (e.g. the tensor-handoff
          ops) folds into that worker's spine instead of going dangling.

    Kineto records every OS thread that fires a ``RecordFunction`` with its
    own thread root in the worker's host JSON. The first is the worker's main
    thread; subsequent ones are typically the DataLoader's tensor-handoff
    thread. All worker node ids are rebased by an offset so they don't collide
    with main's. Returns the merged file path.

    Raises ``FileNotFoundError`` if the main host JSON for ``rank`` is
    missing.
    """
    d = Path(output_dir)
    main_path = d / f"host_rank{rank}.json"
    if not main_path.exists():
        raise FileNotFoundError(f"main trace missing: {main_path}")

    main = json.loads(main_path.read_text())
    main_nodes: list[dict] = main["nodes"]
    for n in main_nodes:
        _stamp_worker_id(n, MAIN_PROCESS_WORKER_ID)
    # Backfill timing on main's nodes from its kineto chrome trace. Its base is
    # the one every merged node's ts is relative to, recorded on the merged
    # trace so events added later can be put on the same clock. Null means main
    # wrote no kineto trace: main's nodes are untimed and no event can be put
    # on the trace's clock, so every added node is untimed.
    # Worker nodes are still timed from their own files, each relative to its
    # own base.
    kineto_base_time_ns = _enrich_with_kineto_timing(main_nodes, d / f"device_rank{rank}.json")
    main["kineto_base_time_ns"] = kineto_base_time_ns

    try:
        main_proc_root_id = next(n["id"] for n in main_nodes if n["name"] == _PROC_ROOT_NAME)
    except StopIteration:
        raise ValueError(f"{main_path} has no process root ({_PROC_ROOT_NAME!r})") from None

    next_id = max((n["id"] for n in main_nodes), default=0) + 1
    num_workers_seen = 0

    for worker_path in sorted(d.glob(f"host_rank{rank}_w*.json")):
        m = _WORKER_RE.match(worker_path.name)
        if m is None:
            continue
        wid = int(m.group(2))

        worker = json.loads(worker_path.read_text())
        worker_nodes: list[dict] = worker["nodes"]
        if not worker_nodes:
            continue
        # Backfill timing on the worker's nodes from its kineto chrome
        # trace BEFORE id rebasing, so the rf_id keys still match.
        _enrich_with_kineto_timing(worker_nodes, d / f"device_rank{rank}_w{wid}.json", kineto_base_time_ns)

        worker_proc_root_id = next(
            (n["id"] for n in worker_nodes if n["name"] == _PROC_ROOT_NAME),
            None,
        )
        # ALL thread roots in the worker JSON, in encounter order. The first
        # is the worker's main thread; any subsequent ones are kineto-tracked
        # secondary threads (typically the DataLoader's tensor-handoff thread).
        worker_thread_root_ids: list[int] = [n["id"] for n in worker_nodes if n["name"] == _THREAD_ROOT_NAME]
        if not worker_thread_root_ids or worker_proc_root_id is None:
            # Pathological: worker file missing one of the synthetic
            # roots. Skip it rather than crash the whole merge.
            continue
        primary_worker_thread_root_id = worker_thread_root_ids[0]
        handoff_worker_thread_root_ids = {tid: idx for idx, tid in enumerate(worker_thread_root_ids[1:])}

        offset = next_id - min(n["id"] for n in worker_nodes)

        for n in worker_nodes:
            new_node = dict(n)
            new_node["id"] = n["id"] + offset
            _stamp_worker_id(new_node, wid)

            if n["id"] == worker_proc_root_id:
                # Reparent under main's PROCESS root (a sibling of main's thread root).
                new_node["name"] = f"[chakra_capture|worker_proc|wid={wid}]"
                new_node["ctrl_deps"] = main_proc_root_id
            elif n["id"] == primary_worker_thread_root_id:
                # Keep the thread-root name so chakra's is_root_node matches it
                # and convert_ctrl_dep_to_data_dep gives this worker its own
                # parallel data_deps spine.
                # Parent remains the worker_proc root, but ID is rebased.
                cd = n.get("ctrl_deps")
                if cd is not None and cd >= 0:
                    new_node["ctrl_deps"] = cd + offset
            elif n["id"] in handoff_worker_thread_root_ids:
                # Secondary kineto thread inside the worker (e.g. tensor-
                # handoff). Rename so chakra's is_root_node does not match it
                # (no separate spine), and reparent under this worker's primary
                # thread root so its subtree folds into that worker's spine
                # rather than going dangling -- which would drop the handoff ops
                # and break the single connected component.
                tid = handoff_worker_thread_root_ids[n["id"]]
                new_node["name"] = f"[chakra_capture|worker_handoff|wid={wid}|tid={tid}]"
                new_node["ctrl_deps"] = primary_worker_thread_root_id + offset
            else:
                cd = n.get("ctrl_deps")
                if cd is not None and cd >= 0:
                    new_node["ctrl_deps"] = cd + offset

            main_nodes.append(new_node)

        next_id = max(n["id"] for n in main_nodes) + 1
        num_workers_seen += 1

    fold_checkpoint_totals(main_nodes)
    fold_fs_op_results(main_nodes)

    # Per-batch IPC sync: pair each main-side consume[K] with the worker
    # batch_produce[K] that produced it (matched by global seq) and set
    # inter_thread_dep so chakra_converter emits the edges as data_deps, and anchor
    # each produce to its epoch's iterator or prefetch slot.  The prefetch window
    # uses the loader's prefetch_factor from the recipe marker (default 2 only if
    # absent).
    recipe = _recipe_from_nodes(main_nodes)
    prefetch_factor = (recipe or {}).get("prefetch_factor") or 2
    _pair_batch_sync_edges(main_nodes, num_workers_seen, prefetch_factor)

    # chakra_converter keeps a node's ctrl_deps only if its parent comes earlier
    # in the node list. ExecutionTraceObserver writes a node when its op ends, so
    # a parent follows its children, but it assigns ids when an op starts, so a
    # parent's id is lower. Writing in id order keeps every nesting edge; a step that
    # appends nodes later gives them higher ids than their parents, so the order holds.
    main_nodes.sort(key=lambda n: n["id"])

    merged_path = d / f"host_rank{rank}_merged.json"
    merged_path.write_text(json.dumps(main))
    return str(merged_path)


def _recipe_from_nodes(nodes: list[dict]) -> dict | None:
    """
    Decode the DataLoader recipe from its marker, if present.

    The marker is ``batch|dl_kind=recipe|recipe_b64=...``. The dataloader_tracker
    emits it on the first ``__next__``.

    The recipe carries ``num_workers`` and ``prefetch_factor`` -- what the
    prefetch-window pairing needs.  Returns the recipe dict, or None when no
    recipe marker is in the trace.
    """
    for n in nodes:
        name = n.get("name", "")
        if not name.startswith("batch|") or "dl_kind=recipe" not in name:
            continue
        for part in name.split("|")[1:]:
            key, _, value = part.partition("=")
            if key == "recipe_b64":
                return json.loads(base64.b64decode(decode_value(value)).decode())
    return None


def _kineto_base_time_ns(chrome: dict, chrome_path: Path) -> int:
    """Return the Unix-epoch instant, in ns, that a kineto trace's ``ts`` values count from."""
    base_time_ns = chrome.get("baseTimeNanoseconds")
    if base_time_ns is None:
        raise ValueError(f"{chrome_path} has no baseTimeNanoseconds, so its ts values have no known origin")
    return base_time_ns


def _enrich_with_kineto_timing(
    host_nodes: list[dict], chrome_path: Path, base_time_ns: int | None = None
) -> int | None:
    """
    Backfill ``exclusive_dur`` and ``ts`` on each host JSON node from the matching kineto chrome-trace event.

    PyTorch's ``ExecutionTraceObserver`` (schema 1.1.1-chakra.0.0.4)
    writes only structural info per node — no timestamps, no durations.
    Kineto's chrome trace, on the other hand, records ``ts``/``dur`` for
    every X-phase event. The two profilers share a stable correlation
    key: each host node has an ``rf_id`` attribute, and each kineto
    event has ``args["Record function id"]`` equal to that rf_id.

    Merge them: for every host node whose rf_id appears in the chrome
    trace, set ``exclusive_dur`` (microseconds, what chakra_converter
    reads to fill ``duration_micros``) and ``ts`` (event start
    timestamp, microseconds) on the JSON node.

    ``exclusive_dur`` holds kineto's ``dur``, which is INCLUSIVE time: the
    op plus every op nested inside it, so a parent's span covers its
    children's. The name is the converter's, the only field it reads for a
    duration. trace_link puts self time there instead (its
    ``calculate_exclusive_dur``), so these traces and upstream Chakra traces
    mean different things by ``duration_micros``.

    Kineto writes ``ts`` relative to the file's ``baseTimeNanoseconds`` (Unix
    epoch, wall clock), and each process writes its own file. ``ts`` is
    re-expressed against ``base_time_ns`` when given, so the nodes of every
    process merged into one trace share one base. Returns the file's own base,
    or None when the file is missing.

    No-op when ``chrome_path`` doesn't exist (e.g., the workload didn't
    register a kineto profile alongside the ETObserver). No-op for
    threads kineto doesn't see (e.g., the worker's tensor-handoff
    thread, where the events never reach kineto's per-thread TLS).
    """
    if not chrome_path.exists():
        return None
    chrome = json.loads(chrome_path.read_text())
    file_base_time_ns = _kineto_base_time_ns(chrome, chrome_path)
    shift_us = 0 if base_time_ns is None else (file_base_time_ns - base_time_ns) / 1000
    rf_to_timing: dict[int, tuple[float, float]] = {}
    for e in chrome.get("traceEvents", []):
        if e.get("ph") != "X":
            continue
        rf = e.get("args", {}).get("Record function id")
        if rf is None:
            continue
        rf_to_timing[int(rf)] = (e.get("ts", 0.0), e.get("dur", 0.0))
    for n in host_nodes:
        rf = None
        for a in n.get("attrs", []):
            if a.get("name") == "rf_id":
                rf = a.get("value")
                break
        if rf is None:
            continue
        timing = rf_to_timing.get(int(rf))
        if timing is None:
            continue
        ts, dur = timing
        n["ts"] = ts + shift_us
        n["exclusive_dur"] = dur
    return file_base_time_ns


def _pair_batch_sync_edges(  # noqa: C901 (copied as is: several pairing rules)
    nodes: list[dict],
    num_workers: int,
    prefetch_factor: int = 2,
) -> int:
    """
    Connect DataLoader batch production and consumption across threads.

    Each batch has a ``batch_produce`` marker on the worker side and a
    ``consume`` marker on the main side. Both carry the same global batch
    sequence number K (see batch_sync._produce_marker and
    dataloader_tracker).

    We create two cross-thread dependencies for each batch:

    1. **Data-return**: The main process cannot consume a batch until the
       worker has finished producing it.

       We make ``consume[K]`` depend on the last descendant of
       ``batch_produce[K]``, rather than on the produce marker itself.
       After ``convert_ctrl_dep_to_data_dep``, the produce marker represents
       the start of a subtree containing open, read, close, and transform
       operations. Depending on the marker alone would not ensure those
       operations have completed.

       We use the last node of ``batch_produce``'s subtree in the converter's
       walk order as the end of batch production. ``convert_ctrl_dep_to_data_dep``
       chains a thread's nodes depth-first with children in ascending id order,
       so every other node in the subtree is upstream of that node. In an
       ExecutionTraceObserver trace it is the highest-id descendant, because ids
       are assigned in start order. Nodes added later under that last node
       would not be covered.

           last_descendant(produce[K]) --> consume[K]

    2. **Prefetch**: A worker cannot start producing a batch until the
       DataLoader has scheduled it.

       Each DataLoader iterator starts with a fresh prefetch window of
       ``prefetch_window`` batches. Once those initial batches are scheduled,
       each batch consumed by the main process allows one additional batch
       to be scheduled.

       We model these scheduling constraints as dependencies on ``produce``:

       - The first ``prefetch_window`` batches of each iterator depend on
         that iterator's ``iter`` marker.
       - Every subsequent batch depends on the ``consume`` marker for the
         batch ``prefetch_window`` positions earlier in the same iterator.

       The ``iter`` marker is emitted on the first ``__next__`` call, not
       when the iterator is created. We use it as a proxy for iterator
       creation because the latter is not directly observed. Consequently,
       this dependency is approximate: prefetching may actually begin
       before the ``iter`` marker.

    The prefetch window is ``prefetch_factor * num_workers`` (PyTorch's
    default prefetch_factor is 2).

    For example, with 2 workers, prefetch_factor=2, and two epochs of
    6 batches each, the window is 4:

        Epoch 0:
            produce 0-3   <-- iter 0
            produce 4-5   <-- consume 0-1

        Epoch 1:
            produce 6-9   <-- iter 1
            produce 10-11 <-- consume 6-7

    Notice that prefetching restarts with each iterator, even when workers
    persist across epochs. The first batches of epoch 1 do not depend on
    consumption from epoch 0.

    **Identifying iterators**

    We assign each consume to the most recent ``iter`` marker on the main
    thread, using node IDs to determine event-start order. Each produce
    inherits the iterator assignment of its matching consume.

    This requires produce and consume sequence numbers to match exactly.
    If either side has unmatched batches, we raise ValueError rather than
    construct potentially incorrect dependencies. See the error message
    for the limitations of the current sequence numbering scheme.

    **Edge representation**

    The resulting dependencies are stored in ``inter_thread_dep``:

    - ``consume`` depends on the terminal operation of its produce subtree.
    - ``produce`` depends on its iterator's ``iter`` marker or the consume
      that freed a prefetch slot.

    Each node receives at most one such dependency because
    chakra_converter reads only one ``inter_thread_dep`` per node.

    Returns the number of edges set.
    """
    if num_workers == 0:
        return 0
    consume_by_seq: dict[int, dict] = {}
    produce_by_seq: dict[int, dict] = {}
    # (node id, consume seq or None for an iter marker), the main-thread markers.
    iter_and_consume: list[tuple[int, int | None]] = []
    for n in nodes:
        nm = n["name"]
        if not nm.startswith("batch|"):
            continue
        fields = {k: decode_value(v) for k, v in (part.split("=", 1) for part in nm.split("|")[1:])}
        dl_kind = fields.get("dl_kind")
        if dl_kind == "consume":
            consume_by_seq[int(fields["seq"])] = n
            iter_and_consume.append((n["id"], int(fields["seq"])))
        elif dl_kind == "iter":
            iter_and_consume.append((n["id"], None))
        elif dl_kind == "produce":
            produce_by_seq[int(fields["seq"])] = n

    produce_only = sorted(set(produce_by_seq) - set(consume_by_seq))
    consume_only = sorted(set(consume_by_seq) - set(produce_by_seq))
    if produce_only or consume_only:
        # Keeping this error verbose so that a developer can start work on a fix
        # when this error is hit.
        raise ValueError(
            f"batch produce and consume seqs do not match: {len(produce_only)} produce seqs have no consume "
            f"(first {produce_only[:8]}), {len(consume_only)} consume seqs have no produce (first {consume_only[:8]}). "
            "batch_sync numbers a worker's fetches wseq * num_workers + worker_id, counted over the whole "
            "loader, which equals the consume seq only when every epoch runs to its end and its batch count "
            "is a multiple of num_workers. An uneven epoch shifts every later seq of the workers that did one "
            "fetch more, and an epoch left early (e.g. --max_steps) leaves queued batches the workers still "
            "fetch and main never consumes. To support those, number fetches per iterator at capture time: "
            "torch's worker loop builds a new fetcher on every _ResumeIteration (one per iterator), so "
            "batch_sync's fetch patch can start a new iterator count when it sees a new fetcher, and stamp "
            "the iterator and its task index (fetch_in_iterator * num_workers + worker_id, round robin "
            "restarts at worker 0 each iterator) on the produce marker; consume carries its iterator and "
            "position (dataloader_tracker's _epoch_seq); then pair on (iterator, index) here. A produce with "
            "no consume then keeps only its prefetch edge."
        )

    # Consume seq -> (its iterator's iter marker id, its iterator's first consume seq).
    iterator_of_seq: dict[int, tuple[int, int]] = {}
    iter_id = first_seq = None
    for node_id, seq in sorted(iter_and_consume):
        if seq is None:
            iter_id, first_seq = node_id, None
            continue
        if iter_id is None:
            raise ValueError(f"consume seq={seq} (node {node_id}) comes before any iter marker")
        if first_seq is None:
            first_seq = seq
        iterator_of_seq[seq] = (iter_id, first_seq)

    # Build ctrl_deps children map once.
    children: dict[int, list[int]] = {}
    for n in nodes:
        p = n.get("ctrl_deps")
        if p is not None and p >= 0 and p != n["id"]:
            children.setdefault(p, []).append(n["id"])

    def _last_descendant_id(start_id: int) -> int:
        """
        Return the highest-id transitive descendant of ``start_id``.

        Highest-id transitive descendant of ``start_id`` via the
        ctrl_deps tree, or ``start_id`` itself if it has no children.
        """
        max_id = start_id
        stack = list(children.get(start_id, []))
        while stack:
            x = stack.pop()
            if x > max_id:
                max_id = x
            kids = children.get(x)
            if kids:
                stack.extend(kids)
        return max_id

    added = 0
    # Data-return: consume[K] cannot complete until the last op of the
    # batch_produce[K] subtree (open + read + close + transforms) has finished.
    # Both carry the global batch index as seq, so the pairing is a direct lookup.
    for k, consume_node in consume_by_seq.items():
        consume_node["inter_thread_dep"] = _last_descendant_id(produce_by_seq[k]["id"])
        added += 1

    # Prefetch edges: the iterator's first window waits for the iterator to open,
    # each later batch for the consume that freed its slot (same iterator, since
    # consume seqs are consecutive within one).
    prefetch_window = prefetch_factor * num_workers
    for k, produce in produce_by_seq.items():
        iter_id, first_seq = iterator_of_seq[k]
        if k - first_seq < prefetch_window:
            produce["inter_thread_dep"] = iter_id
        else:
            produce["inter_thread_dep"] = consume_by_seq[k - prefetch_window]["id"]
        added += 1
    return added


def merge_all(output_dir: str) -> list[str]:
    """
    Run ``merge_per_rank`` for every rank that has a main host JSON.

    Run ``merge_per_rank`` for every rank that has a main host JSON in
    ``output_dir``. Returns the list of merged file paths.
    """
    d = Path(output_dir)
    ranks = sorted(
        {int(m.group(1)) for f in d.glob("host_rank*.json") for m in [_MAIN_RE.match(f.name)] if m is not None}
    )
    return [merge_per_rank(output_dir, r) for r in ranks]
