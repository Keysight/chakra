# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Merge the per-process host JSONs of each rank into one host JSON.

The main and per-worker JSONs become a single host JSON per rank, so
chakra_converter produces one connected ET per rank.

The pre-spawn architecture (`make_worker_init_fn` + `_patched_worker_loop`)
produces one host JSON per process:

    <out>/host_rank<R>.json            main process trace
    <out>/host_rank<R>_l<L>_i<I>_w<W>.json   per-worker trace, one per worker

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

All worker node ids and rf_ids are rebased so they don't collide with main's. The main and
worker spines stay parallel; the cross-thread ``inter_thread_dep`` edges added
by ``_pair_batch_sync_edges`` are what keep the per-rank ET a single weakly-
connected component.

The worker files and records that the merge keeps:

    - A worker file whose trace does not overlap the trace of main in time is from
      another run (an earlier run in the same folder). It is skipped with a warning.
    - A worker file that is not valid JSON is not finished, and the merge raises
      ``RuntimeError``. When its worker still runs (before ``finalize_worker_traces``),
      call that function first. Else the worker died and
      its records are lost: delete the file to merge without it.
    - A top-level worker op that ran outside the profiled window of main goes with
      its subtree, unless it holds a batch that main consumed in the window.

Timing: each node with a kineto event gets ``ts`` (us after ``kineto_base_time_ns``),
``inclusive_dur`` (the kineto ``dur``) and ``exclusive_dur`` (its own time: the
``inclusive_dur`` less the time of the timed nodes under it). ``kineto_base_time_ns``
is the base of main's kineto trace, else the earliest base of a worker.

After merge, ``PyTorchConverter().convert("host_rank<R>_merged.json", out, False, passes=[StoragePass()])``
produces one acyclic, connected chakra.et per rank with typed storage nodes. The ``chakra_converter``
command line takes no passes, so its output has no typed storage nodes.
"""

from __future__ import annotations

import base64
import json
import multiprocessing
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._patterns import name_worker_id, parse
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
_WORKER_RE = re.compile(r"^host_rank(\d+)_l(\d+)_i(\d+)_w(\d+)\.json$")
# ExecutionTraceObserver writes the pid in the header, before the nodes, so an unfinished file has it.
_HEADER_PID_RE = re.compile(r'"pid"\s*:\s*(\d+)')

# The key of an ``iter`` marker is (loader, iterator).
# The key of a ``consume`` or ``produce`` marker is (loader, iterator, seq).
_Key2 = tuple[int, int]
_Key3 = tuple[int, int, int]

# Node names ExecutionTraceObserver writes for the synthetic process /
# thread roots at the top of every host JSON.
_PROC_ROOT_NAME = "[pytorch|profiler|execution_trace|process]"
_THREAD_ROOT_NAME = "[pytorch|profiler|execution_trace|thread]"

# The worker_id every node of the main process carries; a DataLoader worker's
# nodes carry its worker index.
MAIN_PROCESS_WORKER_ID = -1


@dataclass(frozen=True)
class _Clock:
    """The time origin of one kineto trace, and what its complete events cover."""

    base_time_ns: int
    # The first start and the last end of the complete events, in us after base_time_ns. None without events.
    span_us: tuple[float, float] | None
    # The highest "Record function id" of the events, 0 without one.
    max_rf_id: int


@dataclass
class _Worker:
    """One worker host file of the run, timed on the base of its own kineto trace."""

    loader: int
    wid: int
    nodes: list[dict]
    clock: _Clock | None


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


def merge_per_rank(output_dir: str, rank: int) -> str:  # noqa: C901 (one pass over main and workers)
    """
    Merge per-worker host JSONs into the main host JSON for ``rank``.

    The result goes to ``host_rank<rank>_merged.json`` in the same dir.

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
      lowest worker thread root → kept as the ``[...|thread]`` root name so chakra's
          ``is_root_node`` matches it and it gets its own parallel spine.
      any other thread root → ``[chakra_capture|worker_handoff|wid=<W>|tid=<K>]``,
          renamed (so it is not a separate root) and reparented under this
          worker's primary thread root, so its subtree (e.g. the tensor-handoff
          ops) folds into that worker's spine instead of going dangling.

    Kineto records every OS thread that fires a ``RecordFunction`` with its
    own thread root in the worker's host JSON. The worker's main thread starts
    first, so its root has the lowest id; the others are typically the
    DataLoader's tensor-handoff thread. Returns the merged file path.

    A worker file is ``host_rank<R>_l<L>_i<I>_w<W>.json``: loader ``L``, the iterator ``I`` of the
    ``iter()`` call that forked the worker, and worker id ``W``. Its kineto file is
    ``device_rank<R>_l<L>_i<I>_w<W>.json``. The module docstring tells which worker files and
    records the merge keeps.

    Raises ``FileNotFoundError`` if the main host JSON for ``rank`` is
    missing, and ``ValueError`` if it is not valid JSON, or if a worker file has the old name
    ``host_rank<R>_w<W>.json`` (a capture from an older version: capture again). Raises
    ``RuntimeError`` when a worker file is not finished: call ``finalize_worker_traces(loader)``
    first, or delete the file of a worker that died. Warns when ``device_rank<R>.json`` is missing.
    """
    d = Path(output_dir)
    main_path = d / f"host_rank{rank}.json"
    if not main_path.exists():
        raise FileNotFoundError(f"main trace missing: {main_path}")

    try:
        main = json.loads(main_path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"main trace {main_path} is not valid JSON: {exc}") from exc
    main_nodes: list[dict] = main["nodes"]
    for n in main_nodes:
        _stamp_worker_id(n, MAIN_PROCESS_WORKER_ID)
    main_device_path = d / f"device_rank{rank}.json"
    main_clock = _enrich_with_kineto_timing(main_nodes, main_device_path)

    try:
        main_proc_root_id = next(n["id"] for n in main_nodes if n["name"] == _PROC_ROOT_NAME)
    except StopIteration:
        raise ValueError(f"{main_path} has no process root ({_PROC_ROOT_NAME!r})") from None

    # A worker file without the loader and iterator numbers comes from an older capture version.
    for old_path in sorted(d.glob(f"host_rank{rank}_w[0-9]*.json")):
        raise ValueError(
            f"{old_path.name} has the name of a worker file from an older capture version. "
            "Its loader is not known: capture again."
        )

    workers = _load_workers(d, rank, main)
    if main_clock is None:
        warnings.warn(
            f"{main_device_path} is missing, so the main process has no timing and the worker records from "
            "outside the profiled window stay in the trace. After the profiler stops, export that file with "
            "prof.export_chrome_trace().",
            stacklevel=2,
        )
    worker_bases = [w.clock.base_time_ns for w in workers if w.clock is not None]
    base_time_ns = main_clock.base_time_ns if main_clock is not None else min(worker_bases, default=None)
    main["kineto_base_time_ns"] = base_time_ns
    window_us = main_clock.span_us if main_clock is not None else None
    consumed = {key for n in main_nodes if (key := _mark_key(n, "consume")) is not None}

    next_id = max((n["id"] for n in main_nodes), default=0) + 1
    next_rf_id = max(_max_rf_id(main_nodes), main_clock.max_rf_id if main_clock is not None else 0) + 1
    # The worker ids of each loader that have a merged file. A loader with no recipe uses their count.
    worker_ids_seen: dict[int, set[int]] = {}

    for worker in workers:
        if worker.clock is not None and base_time_ns is not None:
            shift_us = (worker.clock.base_time_ns - base_time_ns) / 1000
            for n in worker.nodes:
                if "ts" in n:
                    n["ts"] += shift_us
        nodes = worker.nodes if window_us is None else _drop_outside_window(worker.nodes, window_us, consumed)
        rebased = _rebase_worker(nodes, worker.wid, main_proc_root_id, next_id, next_rf_id)
        if rebased is None:
            # Pathological: worker file missing one of the synthetic
            # roots. Skip it rather than crash the whole merge.
            continue
        main_nodes.extend(rebased)
        next_id = max(n["id"] for n in main_nodes) + 1
        next_rf_id = max(next_rf_id, _max_rf_id(rebased) + 1)
        worker_ids_seen.setdefault(worker.loader, set()).add(worker.wid)

    fold_checkpoint_totals(main_nodes)
    fold_fs_op_results(main_nodes)

    # Pair consume↔produce on (loader, iterator, seq); set inter_thread_dep.
    # Prefetch window comes from each loader's recipe (else prefetch_factor 2 /
    # distinct worker ids among that loader's merged files).
    _pair_batch_sync_edges(
        main_nodes,
        _recipes_from_nodes(main_nodes),
        {loader: len(wids) for loader, wids in worker_ids_seen.items()},
    )

    # chakra_converter keeps a node's ctrl_deps only if its parent comes earlier
    # in the node list. ExecutionTraceObserver writes a node when its op ends, so
    # a parent follows its children, but it assigns ids when an op starts, so a
    # parent's id is lower. Writing in id order keeps every nesting edge; a step that
    # appends nodes later gives them higher ids than their parents, so the order holds.
    main_nodes.sort(key=lambda n: n["id"])

    merged_path = d / f"host_rank{rank}_merged.json"
    merged_path.write_text(json.dumps(main))
    return str(merged_path)


def _load_workers(d: Path, rank: int, main: dict) -> list[_Worker]:
    """
    Read and time the worker files of ``rank`` that are of the run of ``main``.

    Raise ``RuntimeError`` that names the unfinished files whose workers still run, else the unfinished
    files whose workers no longer run (they died, and their records are lost). Skip with a warning the
    files of another run. Skip a file without nodes.

    ExecutionTraceObserver buffers its writes, so the file of a worker that did little can still
    be empty, without the pid of its header. Such a file counts as running while this process has
    a live child.
    """
    live_pids = {child.pid for child in multiprocessing.active_children()}
    running: list[str] = []
    dead: list[str] = []
    other_run: list[str] = []
    workers: list[_Worker] = []
    for path in sorted(d.glob(f"host_rank{rank}_l*_i*_w*.json")):
        m = _WORKER_RE.match(path.name)
        if m is None:
            continue
        loader, iterator, wid = (int(m.group(i)) for i in (2, 3, 4))
        # A file cut inside a UTF-8 character must fail as JSON, not as text, to count as unfinished.
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            worker = json.loads(text)
        except json.JSONDecodeError:
            pid = _header_pid(text)
            (running if pid in live_pids or (pid is None and live_pids) else dead).append(path.name)
            continue
        if not _overlaps_main(worker, main):
            other_run.append(path.name)
            continue
        if not worker["nodes"]:
            continue
        clock = _enrich_with_kineto_timing(worker["nodes"], d / f"device_rank{rank}_l{loader}_i{iterator}_w{wid}.json")
        workers.append(_Worker(loader, wid, worker["nodes"], clock))
    if running:
        raise RuntimeError(
            f"the worker files {', '.join(running)} in {d} are not finished, and their workers still run. "
            "A DataLoader worker writes the end of its files only when it stops, also after the epoch ends. Call "
            "finalize_worker_traces(loader) for each loader after the profiler stops and before the merge."
        )
    if dead:
        raise RuntimeError(
            f"the worker files {', '.join(dead)} in {d} are not finished, and their workers no longer run: "
            "they died before they wrote the end of their files, and their records are lost. A persistent "
            "worker that runs in another process also looks dead: call finalize_worker_traces(loader) "
            "in that process. Else delete these files to merge without them."
        )
    if other_run:
        warnings.warn(
            f"the worker files {', '.join(other_run)} in {d} are skipped: their trace does not overlap the trace "
            "of main, so they are from another run, or their workers stopped before the profiler started. "
            "Use one folder for each run.",
            stacklevel=3,
        )
    return workers


def _header_pid(text: str) -> int | None:
    """Return the pid in the header of a host file that is not finished, or None."""
    m = _HEADER_PID_RE.search(text.split('"nodes"', 1)[0])
    return int(m.group(1)) if m else None


def _overlaps_main(worker: dict, main: dict) -> bool:
    """
    Return False when the trace of a worker ended before the trace of main started, or started after it ended.

    ``start_ts`` and ``finish_ts`` come from the steady clock of the host, which all its processes share.
    A file without them overlaps.
    """
    worker_start, worker_finish = worker.get("start_ts"), worker.get("finish_ts")
    main_start, main_finish = main.get("start_ts"), main.get("finish_ts")
    if worker_start is None or worker_finish is None or main_start is None or main_finish is None:
        return True
    return worker_start <= main_finish and worker_finish >= main_start


def _drop_outside_window(nodes: list[dict], window_us: tuple[float, float], consumed: set[_Key3]) -> list[dict]:
    """
    Return the nodes of one worker without the top-level ops that ran outside the profiled window of main.

    A top-level op is a child of a process or thread root, and it goes with its subtree. A persistent
    worker runs before and after the profiler of main, so its file holds the batches of other epochs.
    A batch made before the window and consumed in it (a key in ``consumed``) stays: main waited for it
    in the window. An untimed op stays.
    """
    roots = {n["id"] for n in nodes if n["name"] in (_PROC_ROOT_NAME, _THREAD_ROOT_NAME)}
    by_id = {n["id"]: n for n in nodes}
    children = _children_by_parent(nodes)
    start, end = window_us
    dropped: set[int] = set()
    for n in nodes:
        if n["id"] in roots or n.get("ctrl_deps") not in roots or "ts" not in n:
            continue
        if n["ts"] <= end and n["ts"] + n["inclusive_dur"] >= start:
            continue
        subtree = _subtree_ids(children, n["id"])
        if not any(_mark_key(by_id[i], "produce") in consumed for i in subtree):
            dropped |= subtree
    return [n for n in nodes if n["id"] not in dropped]


def _subtree_ids(children: dict[int, list[int]], start_id: int) -> set[int]:
    """Return ``start_id`` and the ids of all its transitive descendants."""
    found = {start_id}
    stack = [start_id]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in found:
                found.add(child)
                stack.append(child)
    return found


def _mark_key(node: dict, dl_kind: str) -> _Key3 | None:
    """Return the (loader, iterator, seq) of a ``consume`` or ``produce`` marker of kind ``dl_kind``, else None."""
    if not node["name"].startswith("batch|"):
        return None
    parsed = parse(node["name"])
    if parsed is None or parsed[1].get("dl_kind") != dl_kind or "seq" not in parsed[1]:
        return None
    fields = parsed[1]
    return (_mark_number(node, fields, "loader"), _mark_number(node, fields, "iterator"), int(fields["seq"]))


def _rebase_worker(
    nodes: list[dict], wid: int, main_proc_root_id: int, next_id: int, next_rf_id: int
) -> list[dict] | None:
    """
    Return the nodes of one worker with new ids and rf_ids, under the process root of main.

    Each process counts ids and rf_ids from its own start. The ids start at ``next_id``, and the
    ``ctrl_deps``, ``inter_thread_dep`` and ``sync_dep`` that name them move with them. The rf_ids start
    at ``next_rf_id``: chakra_trace_link times a node by its rf_id. Return None when the worker has
    no process root or no thread root.
    """
    proc_root_id = next((n["id"] for n in nodes if n["name"] == _PROC_ROOT_NAME), None)
    thread_root_ids = sorted(n["id"] for n in nodes if n["name"] == _THREAD_ROOT_NAME)
    if proc_root_id is None or not thread_root_ids:
        return None
    # The converter keeps a ctrl edge only when the parent comes first in id order.
    primary_id = thread_root_ids[0]
    handoff_tids = {root_id: tid for tid, root_id in enumerate(thread_root_ids[1:])}
    offset = next_id - min(n["id"] for n in nodes)
    rf_ids = [rf for n in nodes if (rf := _rf_id(n)) is not None]
    rf_offset = next_rf_id - min(rf_ids) if rf_ids else 0

    rebased = []
    for n in nodes:
        new_node = dict(n)
        new_node["id"] = n["id"] + offset
        _stamp_worker_id(new_node, wid)
        for attr in new_node["attrs"]:
            if attr.get("name") == "rf_id":
                attr["value"] += rf_offset
        for field in ("ctrl_deps", "inter_thread_dep"):
            dep = n.get(field)
            if isinstance(dep, int) and dep >= 0:
                new_node[field] = dep + offset
        if isinstance(n.get("sync_dep"), list):
            new_node["sync_dep"] = [dep + offset for dep in n["sync_dep"]]

        if n["id"] == proc_root_id:
            # Reparent under main's PROCESS root (a sibling of main's thread root).
            new_node["name"] = f"[chakra_capture|worker_proc|wid={wid}]"
            new_node["ctrl_deps"] = main_proc_root_id
        elif n["id"] in handoff_tids:
            # Secondary kineto thread inside the worker (e.g. tensor-
            # handoff). Rename so chakra's is_root_node does not match it
            # (no separate spine), and reparent under this worker's primary
            # thread root so its subtree folds into that worker's spine
            # rather than going dangling -- which would drop the handoff ops
            # and break the single connected component.
            new_node["name"] = f"[chakra_capture|worker_handoff|wid={wid}|tid={handoff_tids[n['id']]}]"
            new_node["ctrl_deps"] = primary_id + offset
        rebased.append(new_node)
    return rebased


def _rf_id(node: dict) -> int | None:
    """Return the ``rf_id`` attribute of a host node, or None."""
    for attr in node.get("attrs", []):
        if attr.get("name") == "rf_id":
            return int(attr["value"])
    return None


def _max_rf_id(nodes: list[dict]) -> int:
    """Return the highest ``rf_id`` of the nodes, 0 without one."""
    return max((rf for n in nodes if (rf := _rf_id(n)) is not None), default=0)


def _mark_number(node: dict, fields: dict[str, str], key: str) -> int:
    """Return the number in the field ``key`` of a batch mark. Raise ``ValueError`` when an older capture has none."""
    if key not in fields:
        raise ValueError(
            f"batch mark {node['name']!r} has no {key} field: the capture is older than the loader and "
            "iterator fields. Make the capture again."
        )
    return int(fields[key])


def _recipes_from_nodes(nodes: list[dict]) -> dict[int, dict]:
    """
    Decode the DataLoader recipe of each loader from its marker, by loader number.

    The marker is ``batch|dl_kind=recipe|loader=<L>|recipe_b64=...``. The dataloader_tracker
    emits it on the first ``__next__`` of each loader.

    A recipe carries ``num_workers`` and ``prefetch_factor`` -- what the
    prefetch-window pairing needs. A loader with no recipe marker is not in the result.
    """
    recipes: dict[int, dict] = {}
    for n in nodes:
        name = n.get("name", "")
        if not name.startswith("batch|"):
            continue
        parsed = parse(name)
        if parsed is None or parsed[1].get("dl_kind") != "recipe":
            continue
        fields = parsed[1]
        if "recipe_b64" in fields:
            recipes.setdefault(
                _mark_number(n, fields, "loader"), json.loads(base64.b64decode(fields["recipe_b64"]).decode())
            )
    return recipes


def _kineto_base_time_ns(chrome: dict, chrome_path: Path) -> int:
    """Return the Unix-epoch instant, in ns, that a kineto trace's ``ts`` values count from."""
    base_time_ns = chrome.get("baseTimeNanoseconds")
    if base_time_ns is None:
        raise ValueError(f"{chrome_path} has no baseTimeNanoseconds, so its ts values have no known origin")
    return base_time_ns


def _read_device_trace(chrome_path: Path) -> dict:
    """Read a kineto chrome trace. Raise ``ValueError`` with the file name when it is not valid JSON."""
    try:
        return json.loads(chrome_path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"device trace {chrome_path} is not valid JSON: {exc}") from exc


def _enrich_with_kineto_timing(host_nodes: list[dict], chrome_path: Path) -> _Clock | None:
    """
    Backfill ``ts``, ``inclusive_dur`` and ``exclusive_dur`` on each host JSON node from the matching kineto event.

    PyTorch's ``ExecutionTraceObserver`` (schema 1.1.1-chakra.0.0.4)
    writes only structural info per node — no timestamps, no durations.
    Kineto's chrome trace, on the other hand, records ``ts``/``dur`` for
    every X-phase event. The two profilers share a stable correlation
    key: each host node has an ``rf_id`` attribute, and each kineto
    event has ``args["Record function id"]`` equal to that rf_id.

    Merge them: for every host node whose rf_id appears in the chrome
    trace, set ``ts`` (event start, microseconds after the file's
    ``baseTimeNanoseconds``) and ``inclusive_dur`` (kineto's ``dur``: the op
    plus every op nested inside it). Then set ``exclusive_dur``, the field
    chakra_converter reads to fill ``duration_micros``, to the node's self
    time: its ``inclusive_dur`` less the time its timed descendants cover, as
    trace_link's ``calculate_exclusive_dur`` does. The converter puts a parent
    before its children on one spine, so an inclusive duration there counts
    the children twice.

    Each process writes its own file with its own base (Unix epoch, wall
    clock). Return that base, the span of the file's complete events and their
    highest rf_id, or None when the file is missing.

    No-op when ``chrome_path`` doesn't exist (e.g., the workload didn't
    register a kineto profile alongside the ETObserver). No-op for
    threads kineto doesn't see (e.g., the worker's tensor-handoff
    thread, where the events never reach kineto's per-thread TLS).
    """
    if not chrome_path.exists():
        return None
    chrome = _read_device_trace(chrome_path)
    base_time_ns = _kineto_base_time_ns(chrome, chrome_path)
    rf_to_timing: dict[int, tuple[float, float]] = {}
    span_us: tuple[float, float] | None = None
    for e in chrome.get("traceEvents", []):
        if e.get("ph") != "X":
            continue
        ts, dur = e.get("ts", 0.0), e.get("dur", 0.0)
        span_us = (ts, ts + dur) if span_us is None else (min(span_us[0], ts), max(span_us[1], ts + dur))
        rf = e.get("args", {}).get("Record function id")
        if rf is None:
            continue
        rf_to_timing[int(rf)] = (ts, dur)
    for n in host_nodes:
        rf = _rf_id(n)
        timing = rf_to_timing.get(rf) if rf is not None else None
        if timing is None:
            continue
        n["ts"], n["inclusive_dur"] = timing
    _set_self_time(host_nodes)
    return _Clock(base_time_ns, span_us, max(rf_to_timing, default=0))


def _set_self_time(nodes: list[dict]) -> None:
    """
    Set ``exclusive_dur`` of each timed node to its ``inclusive_dur`` less the time its timed descendants cover.

    A descendant counts for the nearest timed node above it.
    """
    by_id = {n["id"]: n for n in nodes}
    covered_by: dict[int, list[tuple[float, float]]] = {}
    for n in nodes:
        if "ts" not in n:
            continue
        parent = by_id.get(n.get("ctrl_deps"))
        while parent is not None and "ts" not in parent:
            grandparent = by_id.get(parent.get("ctrl_deps"))
            parent = None if grandparent is parent else grandparent
        if parent is not None:
            covered_by.setdefault(parent["id"], []).append((n["ts"], n["ts"] + n["inclusive_dur"]))
    for n in nodes:
        if "ts" in n:
            start, end = n["ts"], n["ts"] + n["inclusive_dur"]
            n["exclusive_dur"] = max(n["inclusive_dur"] - _covered_us(covered_by.get(n["id"], []), start, end), 0)


def _covered_us(intervals: list[tuple[float, float]], start: float, end: float) -> float:
    """Return the length of the part of [start, end] that the union of ``intervals`` covers."""
    covered: float = 0
    reach = start
    for low, high in sorted(intervals):
        low, high = max(low, reach), min(high, end)
        if high > low:
            covered += high - low
            reach = high
    return covered


def _batch_marks_by_key(
    nodes: list[dict],
) -> tuple[dict[_Key2, dict], dict[_Key3, dict], dict[_Key3, dict]]:
    """
    Return the ``iter`` markers by (loader, iterator).

    Return the ``consume`` and ``produce`` markers by (loader, iterator, seq).

    A ``consume`` with no ``seq`` is left out. An iterator sends an ``iter`` marker in each profiler
    window, and a profiler schedule writes its windows into one file: the first ``iter`` marker (the
    lowest id) stays. Two ``consume`` or two ``produce`` markers should never have the same key. When
    they do, the key gets no edge and one warning names it.
    """
    found: dict[str, dict] = {"iter": {}, "consume": {}, "produce": {}}
    duplicates: set[tuple[str, tuple[int, ...]]] = set()
    for n in nodes:
        if not n["name"].startswith("batch|"):
            continue
        parsed = parse(n["name"])
        if parsed is None:
            continue
        fields = parsed[1]
        dl_kind = fields.get("dl_kind")
        if dl_kind not in found:
            continue
        key = (_mark_number(n, fields, "loader"), _mark_number(n, fields, "iterator"))
        if dl_kind != "iter":
            if dl_kind == "consume" and "seq" not in fields:
                continue
            key = (*key, _mark_number(n, fields, "seq"))
        if key not in found[dl_kind] or (dl_kind == "iter" and n["id"] < found[dl_kind][key]["id"]):
            found[dl_kind][key] = n
        elif dl_kind != "iter":
            duplicates.add((dl_kind, key))
    for dl_kind, key in sorted(duplicates):
        warnings.warn(
            f"two {dl_kind} markers have the key {key}: the key gets no edge",
            stacklevel=2,
        )
        del found[dl_kind][key]
    return found["iter"], found["consume"], found["produce"]


def _children_by_parent(nodes: list[dict]) -> dict[int, list[int]]:
    """Return the ids of the children of each node, through ``ctrl_deps``."""
    children: dict[int, list[int]] = {}
    for n in nodes:
        p = n.get("ctrl_deps")
        if p is not None and p >= 0 and p != n["id"]:
            children.setdefault(p, []).append(n["id"])
    return children


def _last_descendant_id(children: dict[int, list[int]], start_id: int) -> int:
    """
    Return the highest-id transitive descendant of ``start_id``.

    Walks the ctrl_deps tree. Return ``start_id`` itself if it has no children.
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


def _pair_batch_sync_edges(
    nodes: list[dict],
    recipes: dict[int, dict],
    default_num_workers: dict[int, int],
) -> int:
    """
    Connect DataLoader batch production and consumption across threads.

    Each batch has a ``batch_produce`` marker on the worker side and a
    ``consume`` marker on the main side. Both carry the same key: the loader
    number ``loader`` (the order in which the process first called ``iter()`` on its
    loaders, from 0), the iterator number ``iterator`` (the count of ``iter()`` calls
    on that loader, from 0) and ``seq`` (the task index of the batch in that iterator).
    See batch_sync and dataloader_tracker. The two sides do not need the same number of marks:

    - A ``produce`` with no ``consume`` is a fetch that main never used. The
      epoch ended early, a fetch raised, or an ``IterableDataset`` ended.
    - A ``consume`` with no ``produce`` is a batch whose worker left no trace
      (for example a worker that died).
    - A ``consume`` of a loader that is not in order (``in_order=False``) also has
      ``order``, the place of the batch in the order main received them. A ``consume``
      with no ``seq`` (the tracker could not tell the task) has no key: it gets no edge,
      and no prefetch edge uses it.

    We create two cross-thread dependencies for each batch:

    1. **Data-return**: The main process cannot consume a batch until the
       worker has finished producing it.

       We make ``consume`` depend on the last descendant of its
       ``batch_produce``, rather than on the produce marker itself.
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

           last_descendant(produce[L, I, K]) --> consume[L, I, K]

       A ``consume`` with no ``produce`` gets no data-return edge.

    2. **Prefetch**: A worker cannot start producing a batch until the
       DataLoader has scheduled it.

       Each DataLoader iterator starts with a fresh prefetch window of
       ``prefetch_window`` batches. Once those initial batches are scheduled,
       each batch consumed by the main process allows one additional batch
       to be scheduled.

       We model these scheduling constraints as dependencies on ``produce``,
       for every ``produce``, also one that has no ``consume``:

       - The first ``prefetch_window`` batches of each iterator depend on
         that iterator's ``iter`` marker.
       - Every subsequent batch depends on the ``consume`` marker that freed
         its slot: the consume ``prefetch_window`` places earlier in the order
         main received the batches of the same iterator (``order``, else ``seq``).
         When that ``consume`` does not exist, the batch depends on the
         ``iter`` marker of its iterator.
       - When the iterator has no ``iter`` marker either, the batch has no
         prefetch edge.

       The ``iter`` marker is emitted on the first ``__next__`` call, not
       when the iterator is created. We use it as a proxy for iterator
       creation because the latter is not directly observed. Consequently,
       this dependency is approximate: prefetching may actually begin
       before the ``iter`` marker.

    The prefetch window of a loader is ``prefetch_factor * num_workers`` (PyTorch's
    default prefetch_factor is 2). Both come from the recipe of that loader
    (``recipes`` by loader number). A loader with no recipe uses prefetch_factor 2 and
    ``default_num_workers[loader]`` (0 when absent). A loader without workers (``num_workers`` 0) has no
    hand-off, so this function sets no edge for it.

    Two ``consume`` or two ``produce`` markers with the same key get no edge, and one warning
    names the key. Of the ``iter`` markers of one iterator, the first is used.
    A mark with no ``loader`` or ``iterator`` field comes from an older capture and
    raises ``ValueError``.

    For example, with 2 workers, prefetch_factor=2, and two epochs of
    6 batches each, the window is 4:

        Epoch 0 (iterator 0):
            produce 0-3   <-- iter 0
            produce 4-5   <-- consume 0-1

        Epoch 1 (iterator 1):
            produce 0-3   <-- iter 1
            produce 4-5   <-- consume 0-1 of iterator 1

    Notice that prefetching restarts with each iterator, even when workers
    persist across epochs. The first batches of epoch 1 do not depend on
    consumption from epoch 0.

    **Edge representation**

    The resulting dependencies are stored in ``inter_thread_dep``:

    - ``consume`` depends on the terminal operation of its produce subtree.
    - ``produce`` depends on its iterator's ``iter`` marker or the consume
      that freed a prefetch slot.

    Each node receives at most one such dependency because
    chakra_converter reads only one ``inter_thread_dep`` per node.

    Returns the number of edges set.
    """
    iter_by_key, consume_by_key, produce_by_key = _batch_marks_by_key(nodes)
    if not produce_by_key:
        return 0

    def window_of(loader: int) -> int:
        recipe = recipes.get(loader) or {}
        return (recipe.get("prefetch_factor") or 2) * recipe.get("num_workers", default_num_workers.get(loader, 0))

    children = _children_by_parent(nodes)
    # Each consume frees one slot in receive order. Out of order, a task index is not that place.
    consume_by_slot = {
        (loader, iterator, int((parse(n["name"]) or ("", {}))[1].get("order", seq))): n
        for (loader, iterator, seq), n in consume_by_key.items()
    }

    added = 0
    # Data-return: consume cannot complete until the last op of the
    # batch_produce subtree (open + read + close + transforms) has finished.
    for key, consume_node in consume_by_key.items():
        produce_node = produce_by_key.get(key)
        if produce_node is not None and window_of(key[0]) > 0:
            consume_node["inter_thread_dep"] = _last_descendant_id(children, produce_node["id"])
            added += 1

    # Prefetch edges: the iterator's first window waits for the iterator to open,
    # each later batch for the consume that freed its slot (same iterator).
    for (loader, iterator, seq), produce_node in produce_by_key.items():
        prefetch_window = window_of(loader)
        if prefetch_window == 0:
            continue
        dependency = iter_by_key.get((loader, iterator))
        if seq >= prefetch_window:
            dependency = consume_by_slot.get((loader, iterator, seq - prefetch_window), dependency)
        if dependency is not None:
            produce_node["inter_thread_dep"] = dependency["id"]
            added += 1
    return added


def _process_rank() -> int | None:
    """Return the rank of this process: of its default process group, else of ``RANK``. None for neither."""
    from ._state import process_rank

    return process_rank()


def merge_all(output_dir: str, rank: int | None = None) -> list[str]:
    """
    Run ``merge_per_rank`` for the rank of this process, or for every rank in a process that has none.

    The rank is `rank`, else the rank of the default process group, else ``RANK``. A rank that ends first
    must not read the main host JSON of a rank that still writes it. A process with no rank (a merge after
    the run) merges every rank that has a main host JSON in ``output_dir``.

    Returns the list of merged file paths. Raises ``FileNotFoundError`` when ``output_dir`` has no
    main host JSON ``host_rank<R>.json``: there is nothing to merge, and an empty list would hide it.
    """
    if rank is None:
        rank = _process_rank()
    if rank is not None:
        return [merge_per_rank(output_dir, rank)]
    d = Path(output_dir)
    ranks = sorted(
        {int(m.group(1)) for f in d.glob("host_rank*.json") for m in [_MAIN_RE.match(f.name)] if m is not None}
    )
    if not ranks:
        raise FileNotFoundError(
            f"no main trace host_rank<R>.json in {d}: register the ExecutionTraceObserver of the main "
            "process with the path <output_dir>/host_rank<R>.json, where R is the rank."
        )
    return [merge_per_rank(output_dir, r) for r in ranks]
