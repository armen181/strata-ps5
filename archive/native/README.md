# Native PS5 Strata work

> **Speed work (10 Nov 2026): read [NATIVE_SPEED_HANDOVER.md](NATIVE_SPEED_HANDOVER.md) first.**
> Decode is 4.47 t/s (was 0.64) with exact routing on the downloaded IQ2_XS;
> it lists why Linux is faster, everything measured, and the plan to continue.

This directory holds the native homebrew port: a storage replay library, the
GGUF reader, the Vulkan operator substrate, the qwen4exp graph executors and the
native title's engine thread. It builds and runs on a POSIX host without a PS5,
GPU, model or running Strata server, and it is separate from the Linux engine.

The current target is **ISTA-DASLab IQ2_XS**. Both shards (63.35 GiB) are
downloaded and SHA-256 verified on native M.2. Strata's GGUF parser inspects the
real split through a local bounded-mapping override; the original engine files
are unchanged.

Status: the native title runs this engine, serves the real model and returns
generated tokens. The host suite covers the operator substrate, the complete
qwen4exp trunk on a tiny fixture, the server, the tokenizer, the sampler and the
second completion audit's defects. See [current state](CURRENT_STATE.md) for the
measured console state, [the second-audit fixes](strata-missing-audit-2-fixes.md)
for the latest changes, and the
[feasibility investigation](../docs/background/PS5_NATIVE_STRATA_FEASIBILITY_2026-11-08.md)
for runtime, memory and storage constraints.
For console preparation, see [native remote access](REMOTE_ACCESS.md).
For the latest measured console state and continuation commands, read
[track.md](track.md) first.

No native speed claim is made here. The 20/30 decode and 250/350 prefill t/s
targets are unachieved and unmeasured on the current source, and the native
2K/1,000-output qualification still requires a console run.

## Completed IQ2_XS download

The source files and exact hashes are pinned in [models/iq2-xs.json](models/iq2-xs.json).
The transfer writes only to `/mnt/ext1/strata-native/models/qwen38-iq2-xs`.
It does not use the old Linux model directory or stage the model on this PC.

Both full files passed SHA-256 verification on the console. The host relay
exited and its temporary receiver stopped. Check
`ps5-native/build-iq2xs-download/download-progress.json` for the receipt;
do not start another relay. The original automatic GGUF inspection failed on a
whole-shard mapping. Bounded native reinspection now passes and is recorded in
the same receipt, with the original failure preserved. See [track.md](track.md).

The host uses ordinary HTTPS with certificate validation. Native `libSceHttp2`
failed in the loader process, so an explicitly started, temporary file receiver
handles writes. It accepts this host plus a per-run random key, has no shell or
arbitrary-path commands, and permits only two fixed model files. A failed
transfer retains `.part` data for resume; a hash mismatch never publishes it as
a complete GGUF. See [track.md](track.md) for exact status/resume commands.

## Native model reader

The default host `ps5-strata-model-check` uses the engine's existing GGUF reader,
split resolver and architecture guard. Native payload builds use
`tools/snapshot_gguf.py` to prepare a local override: at most 16 MiB is mapped per
shard, and payload samples use explicit `pread`. A header exceeding that cap is
refused. The script checks exact upstream patch anchors and records hashes.
It checks all shard files and split metadata, tensor payload bounds and overlaps, inventories types
and samples two bytes per tensor. This is a loader check, not a complete model
checksum, kernel qualification, tokenizer or text generation.

The IQ2_XS pack has mixed formats and contains no literal type-17 tensors.
Routed gate/up uses IQ2_XXS, IQ2_S and IQ1_M; down uses Q2_0. Those four formats
now have Vulkan row operators and streamed-expert correctness coverage on the
workstation. Dense IQ3_S/IQ4_XS/Q6_K/Q8_0 row support is also implemented and
checked. The full Qwen executor remains unfinished. See
[current state](CURRENT_STATE.md) for exact measurements.

```sh
ps5-native/build/ps5-strata-model-check /readable/path/to/model-00001-of-00002.gguf

# No model path: read-only, bounded discovery in /mnt/ext1; excludes our fixtures.
python3 ps5-native/tools/build_payloads.py --kind model-check

# Once a real native model path is established:
python3 ps5-native/tools/build_payloads.py --kind model-check \
  --model-path /native/path/to/model-00001-of-00002.gguf
```

The script only builds. Execution requires a separate, explicit `console.py`
call with a new result directory, as documented in [track.md](track.md).
Every result reports `inference_available: false` and `generated_tokens: 0`.
`status: ok` means its stated discovery/inspection operation succeeded.

The optional `--diagnostic-fixture` creates one **new** 238-byte synthetic file
on the M.2, refuses an existing file, and never runs the downloaded model. It has
already been used; read the retained file instead of trying to create it again.
See the exact read-only repeat command in [track.md](track.md).

## Build and check locally

From the repository root, with a C++17 compiler, CMake, Ninja and Python 3.9+:

```sh
cmake -S ps5-native -B ps5-native/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build ps5-native/build -j 4
ctest --test-dir ps5-native/build --output-on-failure
```

Create a new small fixture directory, containing two identical ordinary files:

```sh
python3 ps5-native/tools/prepare_trace.py synthetic --directory ps5-native/fixtures/demo
ps5-native/build/ps5-storage-replay --trace ps5-native/fixtures/demo/requests.tsv \
  --source0 ps5-native/fixtures/demo/source0.bin \
  --source1 ps5-native/fixtures/demo/source1.bin --placement balanced --verify
```

The fixture generator refuses to replace an existing directory. It writes only
the requested local fixture. The replay program opens all input files read-only,
rejects device nodes/FIFOs/directories, and never formats, mounts or scans drives.
Two files in the fixture directory normally share one filesystem and drive.
Their rates do not establish dual-drive or PS5 bandwidth.

To check host memory handling:

```sh
cmake -S ps5-native -B ps5-native/build-sanitize -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug -DPS5_NATIVE_SANITIZERS=ON
cmake --build ps5-native/build-sanitize -j 4
ctest --test-dir ps5-native/build-sanitize --output-on-failure
```

## What the replay does

- Keeps a persistent worker pool for each source. `--workers 2` permits at most
  two outstanding blocking `pread` calls per active source, four across two.
- Runs all requests within a batch concurrently. Every read and optional byte
  check finishes before the next batch starts. It does not invent cross-layer
  prefetch or cache hits.
- Supports `single0`, `single1`, stable expert-key `hash`, and `balanced`
  placement. Balanced placement greedily minimizes assigned read bytes divided
  by the drive weight within each batch. Use measured relative drive rates with
  `--weights 2,1`, for example; weights are not predictions of PS5 performance.
- Uses two replicas with identical logical offsets. Both drives must contain
  the same packed data for any ranges assigned to them. Arbitrary GGUF shards
  and independently packed halves need a placement manifest not implemented yet.
- Handles interrupted/short reads, errors, checksum mismatches and worker cleanup.
  A failed run emits an error JSON and exits nonzero; it emits no success rate.
- Limits each request to 64 MiB, each input line to 4096 bytes, the trace to one
  million requests, and each source to 32 workers. Worker buffers have a separate
  256 MiB default budget. Parsed requests and result samples use additional RAM.

`--direct` requests `O_DIRECT`; unsupported opens/reads fail without a buffered
fallback. Logical requests need not be aligned: the reader expands each range
to the configured `--alignment` (4096 by default), reads into an aligned buffer,
and checks only the requested bytes. Padding must fit inside the existing file.
There is no implicit file extension. Filesystems may impose different alignment
rules or cache semantics; the flag alone does not prove a cold SSD read.

`--verify` requires a 16-digit FNV-1a-64 checksum on every request and hashes all
requested bytes after reading. It is an accidental-corruption check, not model
math validation. Verification adds CPU work inside the timed run. Use a verified
run to establish matching data, then compare equivalent unverified storage runs.

## Trace format and existing Strata traces

Whitespace-separated UTF-8 text, with comments starting with `#`:

```text
# origin=example-only
batch key offset bytes fnv1a64
0 0:3 6144 2176000 -
0 0:19 4096000 2176000 -
1 1:9 8192000 1510400 -
```

Offsets and sizes are decimal bytes. Each batch id must be larger than the last
completed batch's id; rows in the current batch can share an id. Keys identify
the same expert across batches for stable hash placement. `-` means no expected
checksum and cannot be used with `--verify`.

Convert an existing binary routing capture and its native layout:

```sh
python3 ps5-native/tools/prepare_trace.py routes \
  --routing-bin ps5/results/q38-iq3s-tune4-2026-11-06/raw/trace-routing.bin \
  --native-experts ps5/results/q38-iq3s-tune4-2026-11-06/native-experts-source.txt \
  --output ps5-native/build/iq3s-demands.tsv --max-batches 96
```

The converter understands records of little-endian int32 layer/count, followed
by int32 expert ids and float32 weights. It merges adjacent records for the
same layer and deduplicates experts within that batch. It uses layout columns
`offset` and `blob_bytes` as packed `experts.bin` offsets. These are not the
gate/up/down offsets in the original GGUF. The source file must match the layout.

The converted trace includes **all unique expert demands, including cache hits**.
It has no payload checksums or exact output-token correspondence. It must not
be labelled a byte-exact replay of live SSD misses. A future export at Strata's
file-read boundary is needed for that comparison. No engine instrumentation is
changed by this work.

## Measurements

The result JSON identifies the build target, workload, trace origin/fingerprint,
placement, workers, weights, source identities and verification count. It reports:

- `bytes`: logical expert bytes requested; `read_bytes`: bytes returned by
  `pread`, including any direct-read padding. `aggregate_GB_s` uses read bytes;
  `logical_GB_s` uses logical bytes. GB means 1,000,000,000 bytes.
- Per-source bytes and rates divided by the **same overall wall time**. These
  rates can be added without adding independently measured peaks.
- Per-read p50/p99 latency, batch-ready-to-request-complete p50/p99 latency, and
  whole-batch p50/p99 latency. Percentiles use nearest rank over all samples.
- Process CPU seconds and percentage relative to one core, when `getrusage`
  works. This includes other threads in the same process; it is not console-wide
  CPU utilization. A value above 100% can represent several busy cores.
- Maximum overlapping reader-call windows and active sources. These establish
  software concurrency, not simultaneous SSD media service or GPU overlap.
- Worker buffer bytes, filesystem equality and file identity. Different
  filesystem ids do not establish independent physical drives.

File opening, trace parsing, buffer allocation and initial page touching are
outside the timed region. Placement, batch scheduling, reads, and optional hashes
are inside it. Trace/result memory and file caches are outside the worker-buffer
budget. Cache state is explicitly uncontrolled; no cache dropping is attempted.
This program reports storage throughput, never inference tokens/s or prefill.

## Cross-compile without a console

The optional setup downloads only the public homebrew SDK v0.42 archive, checks
its pinned SHA-256, and extracts it under ignored `build-deps`. It keeps upstream
licenses and refuses to overwrite modified SDK files. Host LLVM tools must already
be installed. The SDK wrapper can select LLVM via `LLVM_CONFIG`.

```sh
python3 ps5-native/tools/setup_sdk.py
export PS5_PAYLOAD_SDK="$PWD/ps5-native/build-deps/ps5-payload-sdk"
export PS5_NATIVE_CXX="$PS5_PAYLOAD_SDK/bin/prospero-clang++"
cmake -S ps5-native -B ps5-native/build-ps5 -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=cmake/ps5-toolchain.cmake -DCMAKE_BUILD_TYPE=Release
cmake --build ps5-native/build-ps5 -j 4
```

This produces `libps5_native_storage.a` using native PS5 headers/libc++ and the
`x86_64-sie-ps5` compiler target. It does not link, sign, package, install or run
a title. Compile success does not establish native libc imports, thread behavior,
file access, direct-read semantics, memory availability or performance.

A title can call `read_trace`, `open_read_only_file`, `replay` and `Report::json`
from [the public interface](include/ps5_native/replay.hpp). Native title startup,
runtime linking and a finite memory admission check are now cross-built as a
separate milestone below. The public base SDK does not include the title SDK's
platform patches. No Vulkan or HIP compute backend is integrated yet.

Native `/data` and Linux `/data` identify different storage. Follow the existing
[M.2 storage policy](../docs/background/CRITICAL_M2_PS5_STORAGE.md); this module supplies no ext4
mount path or partition changes. Later native probes found a mounted `bfs` volume
at `/mnt/ext1` and verified our fresh files there. Existing Linux model-file
access and the older ext4 mapping remain unverified. No console connection is
part of the local host build/test workflow.

## Native payload implementation

The user has authorized console work. Two project payloads can now be linked
without fetching a third-party implementation:

```sh
python3 ps5-native/tools/build_payloads.py --kind info
python3 ps5-native/tools/build_payloads.py --kind replay
```

`info` reads firmware, OS, mount and selected directory information without
writing files or allocating the direct pool. `replay` links our storage library
and creates fresh 4 MiB fixtures under each of `/data/strata-native` and
`/mnt/ext1/strata-native`. It verifies five small read cases. These paths are
native storage, not Linux `/data`. Fixtures are retained for inspection and
existing fixture directories/files are never replaced.

Sending an explicit ELF **executes that program** on the console:

```sh
python3 ps5-native/tools/console.py --host <ps5-ip> \
  --elf ps5-native/build-payloads/strata-native-info.elf --timeout 15 \
  --output ps5-native/results/NEW-INFO-RUN --summary
```

The result directory must be new. It preserves the exact ELF, its hash, raw stdout and
parsed JSON, including transport/payload errors. A connection alone is not
execution evidence. A host timeout does not terminate the remote program. The
loopback-only transport tests are included in CTest and never contact a PS5.

The successful loader payloads have zero direct-pool memory. Their small cached
fixture results verify native CPU/I/O behavior; they do not establish a native
title's budget, media bandwidth, model inference or decode/prefill throughput.

## Native title and CPU kernel bring-up

The selected model is now **IQ2_XS**. Read [track.md](track.md) before console
work: a separate worker is still downloading it to native M.2 storage. Leave
that worker, its configuration and TCP 9023 alone.

The default title uses the public clean-room startup/runtime and SDK platform layer
at the pinned PS5LM CI revisions. It owns no display and makes no GPU command
submission. It checks a 2 MiB direct-memory allocation/mapping, verifies a CPU
pattern, releases it, inspects only the selected model's existing header, and
requests exit through `sceSystemServiceLoadExec("exit")`. Its outbound report
and file receipt explicitly say that inference is unavailable.

Build locally, without console access:

```sh
python3 ps5-native/tools/setup_title_tools.py
python3 ps5-native/tools/build_title.py --callback-ip WORKSTATION_LAN_IP \
  --output ps5-native/build-title-NEW
python3 ps5-native/tools/build_title_deploy.py \
  --title-build ps5-native/build-title-NEW
```

Build outputs must be new directories. Static validation does not establish
successful title loading. The scripts retain dependency revisions, file hashes,
licenses and compiler commands. See [the native title notice](title/NOTICE.md).

The create-only installer embeds the exact title files; it never installs a
general file receiver. Running `deploy/install.elf` through `tools/console.py`
creates `/data/homebrew/PPSA99584`, hashes every installed file on the PS5, and
refuses an existing directory, including a previous Strata build. It does not
register the title, change a launcher or overwrite another application.
Future updates need a separate owned-title update path. Do not remove an
existing title just to get past this collision check.

**Current console state:** the v2 title's seven files were installed and
verified, but the launch returned `0x80940031`; `/system_ex/app/PPSA99584` was
absent. No title execution, direct-memory budget or exit was confirmed. The
loader log on disk describes an older session and cannot identify the active
loader. The earlier v3 admission build is local only, with a broken-pipe fix for the report
socket and readable directory/file modes in its installer. It was not copied
over v2. Resolve title registration in the existing homebrew environment before
retrying; do not restart anything while the model receiver is active.

When the exact staged build is registered, one launch with result collection is:

```sh
python3 ps5-native/tools/run_title.py --host <ps5-ip> \
  --title-build ps5-native/build-title-v2 \
  --launcher ps5-native/build-title-v2/deploy-v2/launch.elf \
  --output ps5-native/results/NEW-TITLE-RUN
```

The listener binds only the compiled workstation address on TCP 9024 and accepts
the console's matching build report. A launch return alone is not execution
proof; a report does not prove shell teardown. The title self-terminates and has
no remote command listener.

Strata's actual AVX2 IQ2_XS row and fused gate/up kernels also build unchanged
for native OS, independently of title registration. The recipe snapshots all
source inputs. The entry checks AVX2/FMA/F16C and the OS vector state before
calling those kernels; it never calls AVX-512 or AVX-VNNI paths.

```sh
python3 ps5-native/tools/build_cpu_check.py --host \
  --output ps5-native/build-cpu-host-NEW
ps5-native/build-cpu-host-NEW/cpu-iq2-check.elf
python3 ps5-native/tools/build_cpu_check.py \
  --output ps5-native/build-cpu-native-NEW
```

On this console, the native CPU check passed **18 cases / 1,014 scalar
comparisons**, widths 256/512/2560 and token windows 1/4/8. Worst scaled error
was `2.6210223e-7` against tolerance `1e-5`. These are synthetic weights with
finite scales, zero blocks and signed Q8_K activations, not a complete CPU
model backend, trained weights or a speed benchmark. The native title's engine
now performs full generation through the qwen4exp graph; the host suite is the
current numerical evidence and the 1,000-output native qualification has not been
run. A later benchmark uses 1,000 actual output tokens and 2K–32K input; do not
prefill 128K for these tests.

## Vulkan operators and streamed expert compute

This is an opt-in component backend. It implements IQ2_XS, IQ4_NL, FP16, BF16
and FP32 row products, SiLU(gate)*up, weighted expert combine, residual add and
weighted RMS norm. It uses Vulkan 1.1, without shader int64, 8-bit storage or a
fixed subgroup size. The driver resolver is supplied by the caller.

The expert reader derives gate/up/down spans from Strata's existing `GgufModel`.
It reads the selected expert's roles from their actual shards, using 64-bit file
offsets. Persistent workers write to a fixed set of stage slots. `try_submit`
returns false when all slots are busy; the caller must consume/release a lease
before retrying. A lease keeps its bytes and owners alive through compute and
even after the reader is destroyed. Shutdown cancels queued work and joins active
readers. Externally supplied stage mappings must have shared owners and disjoint
ranges. Direct-I/O alignment expansion is not used by this buffered expert path.

`ExpertCompute` connects these reads directly to mapped Vulkan buffers and
evaluates `down(SiLU(gate(x)) * up(x))`, with persistent scratch allocations.
Dispatches currently wait on a fence. This is one expert's arithmetic, not a
full transformer executor, asynchronous graph backend or token generator.

The initial workstation Intel Arc MTL checks passed 14 operator cases / 3,433
comparisons and 12 streamed-expert cases / 42,240 comparisons. Later checks
extend these results; see the current dense/GDN section below. Native PS5
passed the reader's five lifecycle groups, including a fresh M.2 file and an
intentional short read. Large-offset and overlapping-worker cases use synthetic
sources. No throughput claim follows from these small checks.

Host GPU build (requires an installed Vulkan loader, glslangValidator and spirv-val):

```sh
python3 ps5-native/tools/setup_vulkan_headers.py
cmake -S ps5-native -B ps5-native/build-operators-NEW -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPS5_NATIVE_VULKAN_OPERATORS=ON \
  -DVulkan_INCLUDE_DIR="$PWD/ps5-native/build-deps/Vulkan-Headers/include" \
  -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build ps5-native/build-operators-NEW -j 4
ctest --test-dir ps5-native/build-operators-NEW --output-on-failure
```

Build the public native driver and finite GPU-check title locally:

```sh
python3 ps5-native/tools/setup_title_tools.py
python3 ps5-native/tools/setup_radv.py
python3 ps5-native/tools/build_title.py --callback-ip WORKSTATION_LAN_IP \
  --gpu-check --output ps5-native/build-title-gpu-NEW
python3 ps5-native/tools/build_title_deploy.py \
  --title-build ps5-native/build-title-gpu-NEW
```

RADV preparation also needs the workstation's LLVM/Clang, libclc, SPIR-V
translator, Ninja, pkg-config and rsync. It creates an isolated Python tool
environment and records exact source revisions and archive identity. The current
staged title is `build-title-qsa-v1`; SELF/ELF cross-link checks passed and
the owned updater verified its files on PS5. It has not executed as a title.

The embedded GPU-title installer exceeds the console tool's default 16 MiB
admission. `console.py --max-payload-mib 64` explicitly admits these larger
payloads. The owned update path has run successfully. The create-only installer
still refuses an existing `PPSA99584` directory. Build an updater against the
exact staged build with `--previous-title-build`; keep its backup. Registration
remains unresolved.

For a new small reader check, independently of title registration:

```sh
PS5_PAYLOAD_SDK="$PWD/ps5-native/build-deps/ps5-payload-sdk" \
  python3 ps5-native/tools/build_payloads.py --kind expert-stream \
  --library-build ps5-native/build-operators-native \
  --output ps5-native/build-stream-native-NEW
```

The library directory must already be cross-built with the explicit PS5
toolchain. Running this payload creates only one fresh fixture in our M.2
directory; it does not inspect partial model shards or use the GPU. See
[the validation record](validation/native-vulkan-stream-2026-11-08.json) and
[track.md](track.md) for exact console commands and retained evidence.

## Dense matrices, GDN and real model planning

`DenseCompute` loads small matrices once and reads larger matrices in bounded
row tiles. It uses the row shaders for F32/BF16 and quantized types, reuses
mapped scratch, and propagates short reads. `dense_matrix_span` resolves actual
split-GGUF byte ranges without keeping whole-weight pointers.

`GdnCompute` runs one layer's convolution, Q/K normalization, gates, recurrent
state and output normalization. It carries state/history for one sequence and
supports reset and windows up to 32 tokens. Its inputs are already projected
QKV, z, alpha and beta; the surrounding model graph is not implemented here.
`load_gdn_weights` decodes the layer's actual F32/F16/BF16 constants with shape,
finite-value and decay checks. Native builds use bounded reads.

`GdnLayerCompute` supplies dense projections and the output projection around
that recurrence. `HcCompute` supplies the hyper-connection read/write, and
`MoeCompute` supplies routing, grouped expert streaming and the gated shared
expert. These use FP32 activations. Small HC/routing/aggregation operations run
on CPU; matrix products and recurrence run through Vulkan. They are synchronous
components. `QsaLayerCompute` adds the six dense projections around a bounded
CPU text QSA implementation: weighted norms, partial RoPE, index-key pooling,
stable sparse selection, causal GQA and sigmoid output gating. Its FP32 K/V
cache has explicit capacity and memory limits. PLE and the complete
model/session graph remain.

On the workstation's Intel Arc MTL, the operator suite passes **591 cases /
5,185,717 comparisons** at tolerance `2e-5`, worst scaled error
`2.38418579e-6`. They include sequence state and tile/residency checks using
synthetic inputs/weights. Thirty-three CTest suites pass in Release and under
ASan/UBSan. Those are correctness checks, not PS5 throughput or
generated-token measurements.

The independent NumPy QSA oracle passes 5 sequences / 104,178 comparisons;
selected IDs match exactly and worst scaled error is `6.01033173e-8`. Host tests
need a Python interpreter with NumPy. The command above selects the workstation's
`/usr/bin/python3` (NumPy 2.5.3); choose another NumPy-capable interpreter if
needed. Native CPU QSA checks pass 6 cases / 86,950 comparisons. They allocate
a real-head 32K-capacity cache but execute only 12 synthetic real-head tokens;
this is not a 32K prefill. See [the receipt](validation/native-qsa-2026-11-08.json).

The real native model planner passes 736 dense matrices, 48 expert-layer plans,
36 complete GDN plans, 12 complete QSA plans, 97 HC plans and 48 MoE plans. It
loads 1,482,624 GDN, 993,280 HC gamma, 122,880 shared scalar-gate and 9,216 QSA
norm values. Evidence: `results/native-model-plan-qsa-2026-11-08-run2/`.
To build a new read-only planner:

```sh
python3 ps5-native/tools/build_payloads.py --kind model-plan \
  --library-build ps5-native/build-ps5 \
  --model-path /mnt/ext1/strata-native/models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
  --output ps5-native/build-model-plan-NEW
```

The library must use the native toolchain. The builder reuses its generated
reader override, avoiding incompatible class layouts. This does not launch a
GPU or run generation. Read [CURRENT_STATE.md](CURRENT_STATE.md) before console
work; the exact staged title, failed launch and pending work are recorded there.
