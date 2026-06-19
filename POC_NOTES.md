# POC notes — storage-pass converter fork

Fork of [`mlcommons/chakra`](https://github.com/mlcommons/chakra), branch **`storage-pass`**,
based on the upstream **`storage_proposal`** branch (PR #216). PR #216 provides the typed
storage schema; this branch adds **one converter pass** that consumes it. The companion
runtime-overlay repo lives at `~/src/storage` (branch `overlay-v2`).

## What this fork adds (and what it doesn't)

**Schema: nothing.** PR #216's `storage.proto` already defines `StorageInfo` (+ `FsOp`,
`PageOp`, `BlockOp`, `StorageLevel`), and `et_def.proto`'s `NodeType` already has
`STORAGE_NODE` (8), `DATALOADER_NODE` (9), `CHECKPOINT_NODE` (10). This branch uses them as-is.

**Converter pass (`src/converter/storage_pass.py`)** — promotes the `record_function`
regions + eBPF supernodes emitted by the storage-overlay runtime into typed nodes:

- `apply_storage_pass(node_map)` — `storage_op|...` → `STORAGE_NODE` + `StorageInfo` (typed
  `fs`/`page`/`block` detail when the §4.1 contract attrs are present; `device` carries no
  typed detail); `batch|...` / `dataloader_sync|...` → `DATALOADER_NODE`; `checkpoint|...` →
  `CHECKPOINT_NODE`; `chakra_global_metadata|...` lifted into `GlobalMetadata`. Mutates in
  place — node ids are preserved, so `ctrl_deps` / `data_deps` references stay valid.
- `contract_attr_protos(json_node)` — passes the typed §4.1 attr contract + block-lifecycle
  timestamps through the JSON→protobuf conversion (the converter otherwise copies only a
  fixed attr set, so the attr-driven typing path wouldn't see them).
- `bridge_thread_roots` / `cleanup_worker_proc_artifacts` — defensive post-conversion passes
  for multi-thread-root / multi-worker traces; wired in when the multi-worker rungs need them.

Wired into `PyTorchConverter` immediately after `convert_json_to_protobuf_nodes()`
(`apply_storage_pass` + the `contract_attr_protos` passthrough); the lifted metadata flows
into `write_protobuf_execution_trace()` via `json_metadata`.

## Tests

- `tests/converter/test_storage_pass.py` — typed promotion (fs/page/block/device levels,
  op-enum mapping), `DATALOADER_NODE`/`CHECKPOINT_NODE`, global-metadata lifting,
  passthrough, dep-id preservation, eBPF supernode typing.
- `tests/test_storage_node_types.py` — node-type slots + `StorageInfo` round-trip.
- `tests/converter/test_storage_node_passthrough.py` — schema/converter import sanity.

## Build workaround

Upstream's `setuptools-grpc` + the `setup.cfg` `[build_grpc]` section is broken (rejects the
option names). So `[build_grpc]` is stripped from `setup.cfg` and the protobuf bindings are
**pre-generated** (the `*_pb2*` files are gitignored — never committed).

```bash
# 0. (one-time) protoc:  brew install protobuf  /  sudo apt-get install protobuf-compiler
# 1. generate BOTH protos (et_def.proto imports storage.proto since PR #216):
protoc --python_out=schema/protobuf --pyi_out=schema/protobuf \
       -I schema/protobuf schema/protobuf/et_def.proto schema/protobuf/storage.proto
# 1b. protoc emits a flat `import storage_pb2` in et_def_pb2.py that fails inside the
#     chakra.schema.protobuf package — rewrite it to a package-relative import:
perl -i -pe 's/^import storage_pb2 as storage__pb2$/from . import storage_pb2 as storage__pb2/' \
       schema/protobuf/et_def_pb2.py
# 2. venv + editable install (skip build isolation + the heavy HTA dep):
python3 -m venv .venv && . .venv/bin/activate
pip install --upgrade pip setuptools setuptools-grpc grpcio-tools wheel
pip install --no-build-isolation -e . --no-deps
pip install protobuf graphviz networkx pydot
# 3. sanity:
python -c "from chakra.schema.protobuf import et_def_pb2, storage_pb2; print(et_def_pb2.STORAGE_NODE, et_def_pb2.DATALOADER_NODE, storage_pb2.STORAGE_LEVEL_FS)"
# -> 8 9 1
pytest tests/converter
```
