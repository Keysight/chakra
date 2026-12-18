# Chakra User Guide

This guide is for people who use Chakra. If you change the Chakra code, read the [Development Guide](doc/DEVELOPMENT.md) too.

* [Installation](#installation)
* [Quick start](#quick-start)
* [Tools overview](#tools-overview)
* [Troubleshooting](#troubleshooting)

## Installation

### Requirements

* **Python 3.11 or later.** CI tests Python 3.11, 3.12, 3.13, 3.14 and 3.15 on Linux. The [version bounds](doc/DEVELOPMENT.md#version-bounds) say why 3.11 is the lowest.
* **pip**, which comes with Python in a virtual environment.

Check your Python version with `python3 --version`. If it is older than 3.11, use `python3.11` (or a newer one) in the commands below.

### Install from PyPI

Chakra is on PyPI as `mlc-chakra`. Install it in a virtual environment.

```bash
python3 -m venv chakra_env
source chakra_env/bin/activate
pip install mlc-chakra
```

For storage capture (needs torch 2.4 or later), install the `capture` extra instead:

```bash
pip install "mlc-chakra[capture]"
```

Check that the tools run:

```bash
chakra_trace_link --help
```

### Alternative: install with uv

[uv](https://docs.astral.sh/uv/) can replace `venv` and `pip`. The steps are the same as above.

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install mlc-chakra
```

### Install from source (for contributors)

Use this only if you change the Chakra code. Everyone else installs from PyPI, as above.

Install [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/) first. The [Development Guide](doc/DEVELOPMENT.md#what-you-need) says how.

```bash
git clone https://github.com/mlcommons/chakra.git
cd chakra
just setup
```

`just setup` installs Python 3.11, the Chakra package and the test and lint tools into `.venv`. The install is editable, so a change to the code takes effect at once. Run `just gate` to check a change. The [Development Guide](doc/DEVELOPMENT.md) explains the daily steps.

### Uninstall

Run this in the virtual environment. With uv, run `uv pip uninstall mlc-chakra`.

```bash
pip uninstall mlc-chakra
```

## Quick start

This example links the host trace and the device trace of one GPU rank. It uses a sample from the Chakra repository.

```bash
mkdir chakra_sample
cd chakra_sample
curl -fLO https://github.com/mlcommons/chakra/raw/main/tests/data/simple_onerank_traces.tar.gz
tar -xzf simple_onerank_traces.tar.gz
chakra_trace_link \
    --rank 0 \
    --chakra-host-trace gpu/host.0.json \
    --chakra-device-trace gpu/device.0.json \
    --output-file gpu/host_device.0.json
```

The command prints `INFO` lines and, for this sample, a few `WARNING:hta` lines from the trace parser. They are normal. The run worked when the last lines say `Linking process successful`. It writes `gpu/host_device.0.json`. The [tools overview](#tools-overview) shows the next step, `chakra_converter`.

## Tools overview

### Execution Trace Link (chakra_trace_link)

Merge Chakra host execution trace and Chakra device execution trace to encode GPU operators into the output execution trace.

```bash
chakra_trace_link \
    --chakra-host-trace /path/to/chakra_host_trace \
    --chakra-device-trace /path/to/chakra_device_trace \
    --rank [RANK] \
    --output-file /path/to/chakra_host_device_trace.json \
    [--log-level LEVEL]
```
* --log-level: (Optional) Log verbosity: DEBUG, INFO (the default), WARNING or ERROR.

When stderr is a terminal, the linker shows its progress on one line of stderr.

The linker adds dependencies between GPU operators on different streams from the `cudaStreamWaitEvent` calls in the
device trace. The first GPU operator submitted to the waiting stream after the wait depends on the last GPU operator
submitted to the event's stream before `cudaEventRecord`; the linker writes this edge to the `sync_dep` field. Kineto
records these waits only when the device trace is collected with
`experimental_config=torch.profiler._ExperimentalConfig(enable_cuda_sync_events=True)`.

### Storage capture (optional `[capture]` extra)
Storage capture records dataset reads and checkpoint writes into the PyTorch host execution trace. Install the `capture` extra so `torch` is present. Design detail lives in [doc/storage-capture.md](doc/storage-capture.md).

**Enable in the training process**

1. Install `mlc-chakra[capture]` (or `uv sync` in this repo, which includes the `capture` group).
2. Before the profiler and the training loop, call `enable_storage_capture`. The dataset and checkpoint roots have two roles. They give block-device scope marks to an external listener (for example kaitrace). They also capture every POSIX open, read, write and close of a file under a root, also outside a `__getitem__` and with `unconditional=False`. A dataset that opens its files in `__init__` needs a root (or `unconditional=True`): without one, the reads of its `__getitem__` are not captured.
```python
from chakra.src.capture.storage.enable import enable_storage_capture, disable_storage_capture
from chakra.src.capture.storage.dataset_wrapper import wrap_dataset
from chakra.src.capture.storage.dataloader_tracker import finalize_worker_traces, make_worker_init_fn
from chakra.src.capture.storage.trace_merge import merge_all

enable_storage_capture(
    backend_hint="local",  # optional; stored once in global metadata
    target=None,  # optional fabric / volume label
    dataset_root="/data/train",  # or set CHAKRA_CAPTURE_STORAGE_DATASET_ROOT
    checkpoint_root="/ckpt",  # or set CHAKRA_CAPTURE_STORAGE_CHECKPOINT_ROOT
)
# For frameworks that do not wrap datasets (NeMo / Megatron), also pass
# unconditional=True so POSIX open/read/write outside getitem is recorded.
```
3. Wrap the dataset with `wrap_dataset(...)` when you control the DataLoader. That ties each `__getitem__` to a `batch|...` region so FS ops nest under it.
4. If `num_workers > 0`, use the fork start method, set `worker_init_fn=make_worker_init_fn(output_dir)`, and call `iter(loader)` **before** you register `ExecutionTraceObserver` (pre-spawn). Keep `persistent_workers=True`.
5. Run training under `prof = torch.profiler.profile(..., execution_trace_observer=et)`, where `et` writes the host trace of the main process to `<output_dir>/host_rank<R>.json` (`R` is the rank): `et = ExecutionTraceObserver().register_callback(f"{output_dir}/host_rank{rank}.json")`. The merge finds the main trace by this name. Save checkpoints inside the profiler window so they appear in the host trace.
6. After the profiler stops, export the kineto trace of the main process: `prof.export_chrome_trace(f"{output_dir}/device_rank{rank}.json")`. The merge takes the timing of the main process from this file, and the profiled window. Without it, the merge warns, the main process has no timing, and worker records from outside the window stay in the trace.
7. With `persistent_workers=True`, call `finalize_worker_traces(loader)` for each loader. A persistent worker writes the end of its trace files only when it stops. The function stops the workers and waits until they have written their files, with no time limit: a worker with many records takes longer. A merge while a worker still runs raises `RuntimeError`.
8. Call `disable_storage_capture()` when the run ends. A worker that starts after it records nothing, so a later pass over a loader leaves the trace files as they are.
9. Merge per-worker host traces: `merge_all(output_dir)` → `host_rank<R>_merged.json`. In a rank (a process group, or `RANK` set), `merge_all` merges only that rank, so each rank can merge while another still writes its trace. A process with no rank merges every rank in the folder. Use one output folder for each run: the merge skips, with a warning, a worker file whose trace does not overlap the trace of the main process in time. `merge_all` raises `FileNotFoundError` when the folder has no `host_rank<R>.json`. It raises `RuntimeError` for the unfinished file of a worker that died: that worker's records are lost, so delete the file to merge the rest.
10. Convert with `StoragePass` (see the converter section below). To add the GPU operators, run `chakra_trace_link` on `host_rank<R>_merged.json` first: the linked trace keeps the batch edges of the merge.

The merged trace keeps the worker records of the profiled window. A worker op that ran outside the window goes, but a batch that the main process consumed in the window stays, also with `in_order=False`. Each timed node has `ts`, `inclusive_dur` (with the nested ops) and `exclusive_dur` (its self time, which the converter writes to `duration_micros`).

**Environment variables** (used when the matching keyword argument is omitted):

| Variable | Role |
|---|---|
| `CHAKRA_CAPTURE_STORAGE_DATASET_ROOT` | Absolute dataset directory for inode / device scope, and for the capture of every file operation under it |
| `CHAKRA_CAPTURE_STORAGE_CHECKPOINT_ROOT` | Absolute checkpoint directory for device scope, and for the capture of every file operation under it |
| `CHAKRA_CAPTURE_STORAGE_WRAP_FETCHER_DATASET` | Set to wrap the DataLoader fetcher dataset when the workload cannot call `wrap_dataset` itself |

Limits: PyTorch 2.4 or later; DataLoader workers must use `fork`. An end-to-end example is `tests/capture/storage/test_storage_capture_demo_e2e.py`.

### Execution Trace Converter (chakra_converter)

Converts the execution traces from `chakra_trace_link` into traces in the protobuf format. It is responsible for identifying and encoding dependencies for simulation as well. The converter is designed for any downstream simulators that take Chakra execution traces in the protobuf format. It takes an input file in another format and generates a Chakra execution trace output in the protobuf format.

The converter chains the CPU operators of each thread in execution order. A GPU operator depends on the CPU operator
that launched it and on the GPU operators in its `sync_dep` field, such as those on other streams that it waits for
through `cudaStreamWaitEvent`. A CPU operator does not wait for a GPU operator launched before it unless the trace
records a synchronization between them. The converter adds no edges from launch or stream order.

```bash
chakra_converter PyTorch \
    --input /path/to/chakra_host_device_trace.json \
    --output /path/to/chakra_trace \
    [--simulate]
```
* --input: Path to the input file containing the merged Chakra host and device traces in JSON format.
* --output: Path to the output file where the converted Chakra trace will be saved in protobuf format.
* --simulate: (Optional) Enable simulation of operators after the conversion for validation and debugging purposes. This option allows simulation of traces without running them through a simulator. Users can validate the converter or simulator against actual measured values using tools like chrome://tracing or https://perfetto.dev/. Read the duration of the timeline and compare the total execution time against the final simulation time of a trace. Disabled by default because it takes a long time.

In Python, `PyTorchConverter().convert` takes an optional `passes=` argument. A pass is an object with two methods. `node_attrs(json_node)` returns the attributes to add to each protobuf node. `apply(node_map)` changes the protobuf node map in place and returns extra global metadata. The command line has no option for passes. This example adds the typed storage nodes of the storage capture hooks. Its input is the merged per-rank trace that the merge step of the storage capture writes:
```python
from chakra.src.capture.storage.storage_pass import StoragePass
from chakra.src.converter.pytorch_converter import PyTorchConverter

PyTorchConverter().convert("host_rank0_merged.json", "trace.et", False, passes=[StoragePass()])
```
The pass also takes the host trace of one process without the merge (`host_rank0.json` of a loader without workers). It folds the fs call results and the checkpoint sizes into their nodes, as the merge does. Only the merge adds the timing from `device_rank<R>.json`.

### Host traces read by chakra_trace_link and chakra_converter

Both tools read Chakra host traces (PyTorch execution traces) with the same parser, whether the trace comes straight from PyTorch or from `chakra_trace_link`.
* **PyTorch versions:** traces from PyTorch 2.2 or later (schema `1.0.2` and later, for example `1.1.1-chakra.0.0.4`). PyTorch 2.0 and 2.1 wrote an older format, which both tools reject with an error. A schema newer than the newest one Chakra knows is read with the newest known rules, after a warning.
* **Compressed traces:** a path ending in `gz` is read as gzip-compressed JSON, by both tools. `chakra_trace_link` also writes gzip-compressed JSON when `--output-file` ends in `gz`.
* **Errors** name the file, the node id and what is missing, for example `node 13 (aten::normal_): missing attribute(s) tid, which chakra_converter needs`.
* **A trace without a thread root** (a node named `[pytorch|profiler|execution_trace|thread]`) converts to an `.et` without nodes; the converter warns about it.

* **Batch edges from storage capture:** `chakra_trace_link` keeps the `inter_thread_dep` of the input trace (the storage capture merge sets one on each DataLoader batch) and maps it to the new node ids.

### Execution Trace Visualizer (chakra_visualizer)

This tool visualizes execution traces in various formats. Here is an example command:

```bash
chakra_visualizer \
    --input_filename /path/to/chakra_et \
    --output_filename /path/to/output.[graphml|pdf|dot]
```

### Execution Trace Jsonizer (chakra_jsonizer)

Provides a readable JSON format of execution traces:

```bash
chakra_jsonizer \
    --input_filename /path/to/chakra_et \
    --output_filename /path/to/output_json
```

### Timeline Visualizer (chakra_timeline_visualizer)

Visualizes the execution timeline of traces. This tool serves as a reference implementation for visualizing the simulation of Chakra traces. After simulating Chakra traces, you can visualize the timeline of operator executions. Update the simulator to present when operators are issued and completed. Below is the format needed:

```csv
issue,<dummy_str>=npu_id,<dummy_str>=curr_cycle,<dummy_str>=node_id,<dummy_str>=node_name
callback,<dummy_str>=npu_id,<dummy_str>=curr_cycle,<dummy_str>=node_id,<dummy_str>=node_name
...
```

You can visualize the timeline with the command below.

```bash
chakra_timeline_visualizer \
    --input_filename /path/to/input.csv \
    --output_filename /path/to/output.json \
    --num_npus 4 \
    --npu_frequency 1.5GHz
```

When you open the output file with `chrome://tracing`, you will see an execution timeline like the one below.
![](doc/timeline_visualizer.png)

### Execution Trace Feeder (removed)

The C++ execution trace feeder is no longer part of this repository. Simulators read Chakra execution traces in the protobuf format with their own feeder. ASTRA-sim has one built in.
* ASTRA-sim repository: https://github.com/astra-sim/astra-sim
* ASTRA-sim setup instructions: https://astra-sim.github.io/astra-sim-docs/getting-started/setup.html

## Troubleshooting

### `VersionError` about the protobuf gencode and runtime

A tool stops with a message that starts `google.protobuf.runtime_version.VersionError: Detected` and names a gencode and a runtime version, for example `gencode 6.31.1 runtime 6.30.2`. It means that another package, or a later install, replaced protobuf with an older version.

The tools that read or write Chakra traces in the protobuf format show this error. Examples are `chakra_converter`, `chakra_jsonizer` and `chakra_visualizer`. `chakra_trace_link` does not, so it can work while the others fail. Install Chakra again. Pip checks the dependencies of an installed package and replaces protobuf with a version that Chakra supports:

```bash
pip install --upgrade mlc-chakra
```

### Two Chakra installs

Before the rename, the package was called `chakra`. If you installed it then, remove it before you install `mlc-chakra`. Both packages provide the same `chakra` import package, so both together leave two installs that own the same files.

```bash
pip uninstall chakra
```
