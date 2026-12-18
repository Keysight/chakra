# Storage capture design

## What

Storage capture records dataset reads, checkpoint writes, and related file I/O
during PyTorch training as named regions in the host execution trace. A
converter pass turns those regions into typed Chakra nodes (`STORAGE_NODE`,
`DATA_OP_NODE`) that carry `StorageInfo`.

The capture path has three stages:

1. **Enable** — install process-global hooks (`enable_storage_capture`).
2. **Merge** — combine main and worker host JSONs per rank (`merge_per_rank` /
   `merge_all`).
3. **Convert** — run `PyTorchConverter.convert(..., passes=[StoragePass()])`.

Block-level attribution (page / block / device from eBPF) is **out of this
repository**. Capture emits mark names and optional scope device lists so an
external tracer can correlate I/O. That tracer is not part of Chakra.

## Why

Simulators and analysis tools need storage events linked to the training
graph. Host traces from PyTorch alone do not name dataset `__getitem__`,
checkpoint saves, or POSIX reads in a form the converter can type. Storage
capture fills that gap without forking the converter: a generic **pass hook**
lets `StoragePass` (or another pass) extend conversion.

## Boundaries

| In scope | Out of scope |
|----------|--------------|
| Mark naming (`kind\|k=v\|...`) | eBPF / bpftrace sidecars |
| DataLoader, POSIX, `torch.save` / DCP hooks | NVMe-oF fabric setup |
| Atomic enable / disable with rollback | A CLI `chakra capture` command (future) |
| Per-rank / per-worker host JSON merge | Changing `storage.proto` (already on main) |
| `ConverterPass` + `StoragePass` | Baking StoragePass into the CLI converter |

## Non-goals

- Replacing Holistic Trace Analysis or Kineto.
- Guaranteeing physical I/O on every read (page cache may absorb reads unless
  the workload forces cold I/O).
- Installing `rank_tracker` inside `enable_storage_capture`. Callers that use
  DDP install it themselves (or set rank via env / explicit APIs).

## Data shapes

### Mark names

Regions use a pipe-separated encoding:

```text
kind|key=value|key=value|...
```

Known kinds include `storage_op`, `batch`, `checkpoint`, and
`chakra_global_metadata`. A value writes each `%`, `|`, `"`, `\`, control
character and lone surrogate as the `%XX` of its UTF-8 bytes, so parsers stay
unambiguous and the host JSON stays valid.

### Host JSON

PyTorch `ExecutionTraceObserver` writes one host JSON per process. With
workers, each worker writes `host_rank<R>_l<L>_i<I>_w<W>.json`: `L` is the
loader number, `I` the iterator number of the `iter()` call that forked the
worker, and `W` the worker id. Merge produces
`host_rank<R>_merged.json` (or the documented merge output name) for convert.

Merge keeps:

- the worker files of this run: their trace overlaps the trace of main in
  time. It skips the other files with a warning.
- the worker records in the profiled window of main (the span of
  `device_rank<R>.json`), and each batch that main consumed in that window.

Merge raises `RuntimeError` when a worker file is not finished: its worker
still runs (call `finalize_worker_traces`), or it died and its records are
lost (delete the file to merge the rest). `merge_all` raises
`FileNotFoundError` when the folder has no `host_rank<R>.json`. Merge leaves a
`checkpoint|...` node without `checkpoint_id` as it is: it is a
`record_function` of the workload. It drops, with a warning, an fs result marker or a checkpoint
`total_bytes` marker whose span or region began before the profiler. It
rebases the worker ids and rf_ids, so that they do not collide with main's.
A timed node carries `ts`, `inclusive_dur` and `exclusive_dur` (self time).

### Typed storage

`StoragePass` maps mark fields onto protobuf `StorageInfo` and related attrs.
The pass may also move global-metadata fields into trace `GlobalMetadata`
(for example `storage_schema`). It lifts `worker_id` only when every
metadata node and every node with a `worker_id` names the same worker.

A host JSON that no merge folded (one process without workers) still has
the fs result and checkpoint `total_bytes` markers. The pass folds them
first, with the fold functions of the merge.

### Listener / scope contract

`marks.Listener` is a subscribe/enter/exit seam for an **external** listener
(out-of-repo block tracer). Enable may seed scope device ids from `/sys` when
`dataset_root` or `checkpoint_root` is set, so the tracer knows which block
devices belong to the workload. Chakra itself does not consume those marks.

The roots also gate the POSIX capture. Every `open`, `read`, `write` and
`close` of a file under a root is captured, also outside a dataset region
and with `unconditional=False`. A file outside the roots is captured only
in a region (`wrap_dataset`, a checkpoint save) or with `unconditional=True`.
So a dataset that opens its files in `__init__` needs a root (or
`unconditional=True`): without one, the reads of its `__getitem__` are not
captured.

## Enable / disable contract

- `enable_storage_capture(...)` installs hooks. A failure mid-install rolls
  back hooks this call installed.
- A second enable without disable is a no-op (idempotent arm).
- `disable_storage_capture()` uninstalls hooks this enable installed and
  restores prior wrappers when a hook was already present. A dataset that
  `wrap_dataset` wrapped sends nothing until the next enable.
- Optional args: `backend_hint`, `target`, `unconditional`, `dataset_root`,
  `checkpoint_root` (see USER_GUIDE).

### How to enable (operator steps)

1. Install the package with the `capture` extra (`pip install "mlc-chakra[capture]"`
   or `uv sync` in this repo).
2. In the training process, before the profiler, call
   `chakra.src.capture.storage.enable.enable_storage_capture(...)`.
3. Prefer `wrap_dataset` on the training dataset. For frameworks that own the
   DataLoader, set `unconditional=True` and/or
   `CHAKRA_CAPTURE_STORAGE_WRAP_FETCHER_DATASET`.
4. With DataLoader workers, use fork, `make_worker_init_fn(output_dir)`, and
   pre-spawn (`iter(loader)` before `ExecutionTraceObserver`).
5. Profile with `execution_trace_observer` writing `host_rank<R>.json`. After
   the profiler stops, export `device_rank<R>.json` with
   `prof.export_chrome_trace`.
6. With persistent workers, call
   `dataloader_tracker.finalize_worker_traces(loader)` for each loader. It
   waits until the workers have written their files.
7. `disable_storage_capture()`, then `trace_merge.merge_all(output_dir)`. Use
   one output folder for each run. A worker that starts after the disable
   records nothing. In a rank (a process group, or `RANK` set), `merge_all`
   merges only that rank: another rank can still write its trace. A process
   with no rank merges every rank in the folder.
8. Convert the merged JSON with `passes=[StoragePass()]`.

Full commands and environment variables: USER_GUIDE § Storage capture.

## Converter pass hook

`PyTorchConverter.convert` accepts `passes: Sequence[ConverterPass]`.

1. For each node, call `node_attrs` on every pass (attrs append).
2. Call `apply` on each pass in order (in-place node map; returned metadata
   merges into global metadata, later pass wins on key clash). A returned key
   in `METADATA_KEYS` (`schema`, `pid`, `time`, `start_ts`, `finish_ts`) is
   dropped: the trace keeps its own value.
3. Then run the usual dependency walk.

Empty `passes=()` preserves pre-pass convert behavior.

## Verification

- Unit tests under `tests/capture/storage/` and converter pass tests.
- Integration tests for workers / DDP.
- An end-to-end demo-style test: enable → synthetic on-disk dataset → short
  train loop + checkpoint → host ET → merge → convert with
  `StoragePass` → assert typed storage / dataloader nodes, and the same
  typed nodes from the host ET converted without the merge.

## How this document relates to the code

This spec is the design target. Commits that add capture code should match
these contracts. If code and spec disagree, update the spec in the same
change or fix the code.
