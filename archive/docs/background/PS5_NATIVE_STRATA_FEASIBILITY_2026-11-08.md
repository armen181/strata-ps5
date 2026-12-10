# Strata as a native PS5 homebrew application: feasibility

8 November 2026. Investigation only. No PS5 connection, deployment, benchmark,
service change, drive change or reboot was performed. The other agent's live
Linux work and current-state/handover files were left alone.

**A native port is technically plausible. It is not a ready installation or a
demonstrated speed improvement.** Native GPU inference and access to mounted
internal/M.2 storage already exist in PS5LM. Strata still needs a compatible
compute runtime, native memory/I/O integration and explicit scheduling across
both drives. Our existing ext4 M.2 is a separate compatibility obstacle.

The best first experiment, during a later console work window, is a native
two-drive expert-read replay. Establish the storage gain before committing to
an entire inference-engine port.

## Evidence and its limits

Sources were inspected locally and on public GitHub. Conclusions about our
unbuilt native port are **unconfirmed static analysis**. Public hardware results
below are their authors' reports, not measurements produced in this session.

| Source | Revision or observation |
| --- | --- |
| [PS5LM](https://github.com/cobanov/PS5LM/tree/73dd67421bcd0bab3c4518c7a8b722b672412e75) | HEAD `73dd67421bcd0bab3c4518c7a8b722b672412e75`; latest release returned by GitHub is v0.11.0, published 2 November |
| [Native PS5 HIP](https://github.com/quatrixone/ps5-hip/tree/4d9480d5302fd39d30b82abdeb8ed317409a3d0e) | HEAD `4d9480d5302fd39d30b82abdeb8ed317409a3d0e`; experimental compute/inference subset |
| [PS5_Vulkan](https://github.com/mihawk-99/PS5_Vulkan/tree/ace98a99460c95a8d2821a9e33935c7b71070f7f) | Inspected commit `ace98a99460c95a8d2821a9e33935c7b71070f7f`; build pins PS5_Mesa `1ba9874f478657ccf6da72ce55f0260164cc0bd0` |
| Local Strata | Base checkpoint `3309774`; relevant working-tree files inspected without modification |
| Local Linux baseline | Current state (`QWEN38_IQ3_S_CURRENT_STATE.md`) and [8 November SSD assessment](PS5_64GB_SSD_ASSESSMENT_2026-11-08.md); these may continue changing with the other agent's work |

Exact source URLs, hashes, local input identities and calculations are retained
in the investigation evidence (`results/ps5-native-strata-feasibility-20261108/README.md`).

## What PS5LM establishes

PS5LM packages llama.cpp/ggml-vulkan as a native title, using the homebrew RADV
driver. Its library can use ordinary model files on internal storage and mounted
M.2/USB drives; [PR44](https://github.com/cobanov/PS5LM/pull/44) fixes discovery of
drives outside the original fixed mount list. This is evidence for the native
application route. It does not implement concurrent expert reads from two SSDs.

[PR38](https://github.com/cobanov/PS5LM/pull/38) reports a real PS5 13.59 run with
a 12.0000 GiB direct-memory pool after removing oversized page-table reservations.
This supersedes older PS5LM notes saying 12 GiB was only expected. The reported
planner allowance is approximately 11.6 GiB after application overhead, not an
extra 12 GiB on top of separate CPU RAM.

The current [model planner](https://github.com/cobanov/PS5LM/blob/73dd67421bcd0bab3c4518c7a8b722b672412e75/ps5/app/model_plan.cpp)
budgets model-file bytes as resident weights and selects full GPU offload.
Its standard plan cannot admit our many-tens-of-GB IQ3_S model. The
[roadmap](https://github.com/cobanov/PS5LM/blob/73dd67421bcd0bab3c4518c7a8b722b672412e75/docs/ROADMAP.md)
still puts Flash-Next expert streaming under future work. Some early roadmap
checkboxes lag the newer release, so this conclusion is also checked against
the current planner and probe code.

[Issue18](https://github.com/cobanov/PS5LM/issues/18) already proposes Strata.
It was closed in October over memory requirements. That is not a benchmark of
our later private Linux file-tier build. The local Linux evidence shows that
streaming with a small cache can make IQ3_S run on this console; it does not
prove that the same allocation plan fits a native title's different budget.

PS5LM's published dense-model speeds refer to different models and quantizations.
They cannot predict Flash-Next IQ3_S throughput.

## The two port routes

| Route | Useful existing work | Main remaining work | Assessment |
| --- | --- | --- | --- |
| Strata over native HIP | Existing Strata HIP kernels and the experimental PS5 HIP runtime | Runtime API coverage, BLAS, graphs/ordering, quantized-kernel qualification, native file tier and memory accounting | Best prospect for preserving our optimizations; runtime work is substantial |
| Native Vulkan, using PS5LM infrastructure | Working title packaging, GPU inference, model/API frontend and public driver | Add a real expert-streaming/cache backend, or port Strata's execution to Vulkan; requalify IQ3_S and speculation | Most established native inference substrate; substantial engine work remains |

PS5 OS uses a different ABI and GPU interface from Linux. PS5LM's
[toolchain](https://github.com/cobanov/PS5LM/blob/73dd67421bcd0bab3c4518c7a8b722b672412e75/ps5/app/toolchain.cmake)
targets FreeBSD/x86_64 through the PS5 compiler wrapper. Copying our Linux ELF
and ROCm libraries into a title does not provide native compatibility.

The practical scope would be the inference engine plus a small native HTTP
adapter. Strata's desktop shell, Python server and Terminal installer are
separate components; their availability on PS5 OS is not established. PS5LM's
embedded C++ server is a useful architectural example for avoiding that extra
porting work.

### Native HIP is a real lead, with a narrow demonstrated scope

[ps5-hip](https://github.com/quatrixone/ps5-hip) reports compiler-generated HIP
kernels running natively and four generated TinyLlama 1.1B Q4_0 tokens per run,
repeated after reset. Its initial model context is 512 tokens. Its diagnostic
timings include readback and file writes, and the project explicitly declines
to qualify throughput. This is evidence of a compiler/runtime foundation, not
a working large-model Strata backend.

One particularly direct incompatibility is in
[hip_runtime.cpp](https://github.com/quatrixone/ps5-hip/blob/4d9480d5302fd39d30b82abdeb8ed317409a3d0e/src/hip_runtime.cpp):
kernel launch rejects a non-null stream with `hipErrorNotSupported`. Our source
uses nonblocking streams, events, mapped-host allocations and graph capture.
The [first-release plan](https://github.com/quatrixone/ps5-hip/blob/4d9480d5302fd39d30b82abdeb8ed317409a3d0e/docs/LLM_V1_PLAN.md)
excludes full hipBLAS/rocBLAS and graph optimization. Its separate GEMM subset
is synchronous FP32 NN, not our batched/mixed-precision BLAS contract.

The source-only API inventory in `strata-api-footprint.json` records examples
from `q36_engine.cu` and `generate.cpp`; it is not a preprocessed or linked
inventory of every active call. Supporting those semantics, rather than
silencing missing symbols, is necessary to preserve overlap and correctness.
The repository has no selected project-wide code license at the inspected
revision; no code was imported here.

### Vulkan has a different performance envelope

The inspected [RADV project](https://github.com/mihawk-99/PS5_Vulkan) says its
compute/transfer queue families currently share the graphics ring; true
cross-queue concurrency remains future work. CPU storage reads can still
overlap GPU work, but separate queue names do not establish parallel GPU engines.

PS5LM's [research notes](https://github.com/cobanov/PS5LM/blob/73dd67421bcd0bab3c4518c7a8b722b672412e75/docs/RESEARCH.md)
describe an FP16 shader path without cooperative matrices or accelerated integer
dot products. The pinned Mesa source also gates cooperative matrices on GFX11+.
Our HIP dense tiles, MMQ and integer-dot kernels cannot be assumed to retain
their speed under Vulkan. Each active operator needs a real parity/performance
check, including the model's GDN/QSA, IQ3_S and draft/verification operations.

## Memory and native file I/O

Linux exposes approximately 14 GiB shared RAM in the recorded setup. Its
6,606,028,800-byte GTT ceiling is our retained guard, not an independent bank of
RAM. A native title's reported 12 GiB direct pool likewise serves CPU/GPU data
from shared physical memory. Moving native may make a larger fraction directly
GPU-accessible, but does not increase total physical capacity and may reduce
the overall application budget. Allocation reuse could help; this is unmeasured.

Native admission must count dense weights, resident expert cache, full 128K
capacity KV/state, drafter, prefill workspace, I/O buffers, executable and UI.
A headless title could reduce UI overhead, but no additional usable memory is
claimed. Large CPU data must use an appropriate direct-memory allocator rather
than assuming ordinary heap/mmap behavior. PS5LM's
[console notes](https://github.com/cobanov/PS5LM/blob/73dd67421bcd0bab3c4518c7a8b722b672412e75/docs/CONSOLE.md)
document the distinction between title and payload memory budgets.

There is also a concrete Strata OS branch to port:
`expert_source.cpp` implements direct expert I/O
for Windows and Linux; the other-platform branch returns false. Its Linux
reader uses `io_setup`, `io_submit` and `io_getevents`. Native storage needs its
own read/completion implementation, short-read/error handling and buffer
lifetime rules. A bounded `pread` worker pool is an initial design candidate,
not a measured replacement for Linux AIO. CPU/GPU visibility and cache flushes
must follow the chosen native runtime.

## Can the built-in SSD and M.2 add their bandwidth?

**Potentially, if both are accessible and the engine issues independent reads
concurrently.** PS5LM establishes file access to mounted drives, not additive
throughput on our machine. Sony's
[published 5.5 GB/s raw internal-SSD specification](https://blog.playstation.com/2023/10/10/new-look-for-ps5-console-this-holiday-season/)
is a hardware figure, not a homebrew `pread` result. Its decompression hardware
does not automatically accelerate our existing packed expert files.

The separate [PS5 SSD Benchmark](https://github.com/BRGZ3/PS5-SSD-Benchmark)
explicitly excludes the built-in SSD because its application I/O policy differs
from expansion M.2/USB storage. Its results cannot fill this evidence gap.

Our recorded native-storage obstacle is especially important:

- The Linux `/data` is the expansion M.2's ext4 partition.
- Native PS5 `/data` refers to internal storage; it is not that Linux directory.
- PS5LM's M.2 discovery presumes a volume already mounted by PS5 OS. It does
  not supply an ext4 driver. No working native access to our existing ext4
  partition was established by this investigation.
- [The existing storage policy](CRITICAL_M2_PS5_STORAGE.md) preserves that
  partition. Its formatting/layout was not changed. A future native experiment
  needs a separately established access path or a separate compatible drive;
  merely accepting a PS5 format prompt would destroy the current setup.

Even with two accessible SSDs, simple placement by layer is insufficient.
If every miss for the current layer is on one drive, the other drive can sit
idle. The design should distribute experts within a layer, stripe read ranges,
or retain replicas and balance each batch by expected bytes and latency.
Prefetch across layers is another option where dependencies allow it.
Weighted placement should reflect measured drive rates; 50/50 is not always
optimal. Merely putting the n-gram table on one SSD and all experts on the
other may leave the dominant expert stream on a single device.

For read volume `D`, balanced parallel I/O has the optimistic bound
`time >= max(D_internal/B_internal, D_m2/B_m2)`. The familiar `B1+B2` result
requires a balanced distribution, adequate outstanding work and no shared
bottleneck. Real decode also includes GPU execution, synchronization, CPU work
and dependent read latency.

The local 8 November assessment records 227.9 MB/output-token on the real
thinking-on, app-default workload with 128K configured capacity. Holding that
read volume fixed gives these **calculated requirements, not new benchmarks**:

| Decode target | Required sustained expert-read bandwidth |
| --- | ---: |
| 20 t/s | 4.558 GB/s |
| 25 t/s | 5.698 GB/s |
| 30 t/s | 6.837 GB/s |
| 40 t/s | 9.116 GB/s |

For illustration only, 8 GB/s aggregate would impose a storage-only ceiling of
35.10 t/s; 10 GB/s gives 43.88. These omit every non-storage cost. Native memory
placement, caching and draft acceptance can also change bytes/token, so a native
result must measure it again. Linux drive results cannot be labelled native
results or added to a marketing specification to predict achieved decode speed.

Faster storage alone does not establish faster prefill. The local work records
compute and memory-admission limits as well. A native allocator might permit a
different workspace plan, but 350/400 prefill remains unproved by this research.

## A staged investigation after the current work window

1. **Native storage access and memory, without inference.** In an agreed later
   console window, enumerate actual readable files and native memory budgets.
   Establish the M.2 compatibility path while preserving the ext4 setup.
2. **Per-drive expert-sized reads.** Use existing ordinary files and read-only
   handles. PS5LM's [probe_read](https://github.com/cobanov/PS5LM/blob/73dd67421bcd0bab3c4518c7a8b722b672412e75/ps5/app/probes.cpp)
   already covers 64 KiB, 256 KiB, 1 MiB and 4 MiB random reads, one/four threads,
   and cached/`O_DIRECT` variants. Extend to actual expert sizes/queue depths.
   Verify cache behavior; a flag alone is not a media-bandwidth measurement.
3. **Simultaneous dual-drive replay.** Extend that single-path probe to issue
   both sets together. Reuse a captured expert-request trace, validate returned
   bytes and record aggregate bandwidth, per-drive bytes, p50/p99 completion
   latency, CPU use and memory. Test balanced/weighted placement and realistic
   cache hits. A uniform random test alone does not establish decode benefit.
4. **Small compute/I/O integration.** Choose native HIP for code preservation
   or Vulkan for an established inference foundation. Prove one real IQ3_S
   expert and the required dense/recurrent operations against CPU/HIP references,
   with bounded buffers and correct publication/cleanup.
5. **Full admission, then sustained inference.** Retain the chosen IQ3_S model,
   thinking on, app sampling, and 131072 configured capacity. Start with 2K
   inputs, then up to 32K; generate at least 1000 actual output tokens per speed
   screen. Preserve completed-answer quality checks and rolling-rate evidence.
   There is no need to prefill 128K for these initial comparisons.

The storage experiment is the decision point: if representative native dual-read
throughput and latency do not materially beat the existing single-M.2 path,
porting the whole engine has no demonstrated storage justification. If they do,
native HIP and a Vulkan expert-streamer are credible engineering directions.
Neither has yet demonstrated our IQ3_S, 128K-capacity workload or its speed target.
