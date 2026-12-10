# Native PS5 Strata: requirements for Linux performance parity

Investigation date: **10 November 2026**.
Target: **ISTA-DASLab Qwen3.8-Flash-Next-GSQ-RCO IQ2_XS** on native PS5 OS.
Requested outcome: explain the roughly 1 t/s native speed, compare it with the
preserved Linux implementation, and specify the missing work in enough detail
for another coding agent to implement and verify it.

This is an implementation requirements document, **not a claim that parity has
been achieved**. This investigation read local source and saved receipts. It did
not connect to, restart, upload to, or benchmark the PS5. Another agent's
2K/1,000-output qualification was already running and was left alone.

## 1. Main finding

The native application runs the real model, but it does **not execute the
optimized Linux engine with a different graphics API**. It is a separate,
correctness-oriented implementation of the graph, using some shared model
reading and quantization definitions. The scheduling, expert memory hierarchy,
GPU kernels, prefill path and draft model differ substantially.

The main gaps found in source and saved evidence are:

1. Native expert staging has a **256 MiB budget and 126 persistent entries**.
   The fast Linux configuration has a **4 GiB base expert cache plus a 1 GiB
   decode extension**, with a demand policy designed for the repeated layer
   sweep. These quantities have different implementations, but the base-cache
   budget alone is sixteen times larger in Linux.
2. Native executes ordinary projections synchronously and a routed expert as a
   four-operation synchronous batch. CPU code consumes intermediate results
   throughout the graph. Linux keeps much more work on the GPU and overlaps
   ready expert computation with outstanding cold reads.
3. Native's generic shader decodes individual weights into FP32 and uses a
   shared-memory reduction for each output row. Linux has specialized quantized
   dot-product and multi-row kernels. A saved native request averages
   **178.5 ms per output-head evaluation**. A complete output token at 40 t/s
   has a **25 ms** budget.
4. Native's deployed `reference` preset runs QSA attention/index selection,
   HC boundaries and PLE state work on the CPU. Several GPU alternatives exist,
   but are disabled in this run and still cross CPU boundaries when enabled.
5. Native prefill is limited to **32-token windows** and row-oriented products.
   Linux uses a separate large-batch prefill path, grouped quantized matrix
   products, layer-major scheduling and bounded asynchronous staging.
6. Native has working **MTP**, but Linux's fast preset uses **DFlash2**. In the
   saved native comparison, MTP makes the same answer slower: **0.635 t/s off
   versus 0.344 t/s on**. Functional drafting is not yet beneficial drafting.
7. Linux's saved **39.9 t/s** code result also uses **approximate expert routing**.
   Its full-top10 baseline is **18.2 t/s**, still with DFlash2 and compressed KV.
   Both are far above native, but they are different quality/configuration
   targets and must be reproduced separately.

The source explains credible mechanisms for a large slowdown. It does not
measure how much of the current critical path belongs to each mechanism.
Per-stage native profiling is therefore the first implementation requirement.

**Vulkan itself has not been shown to impose a 1 t/s limit.** Neither has this
driver been demonstrated to match HIP on the important kernels. The correct
approach is to port the Linux execution contracts and measure the native
subsystems, then decide whether a specific driver limitation needs work.

## 2. Evidence and reproducibility

Supporting artifacts are in
`results/linux-parity-investigation-2026-11-10`.

| Artifact | Purpose |
| --- | --- |
| `native-digest.json` | Six saved native responses, effective health/configuration, counts and timings |
| `linux-digest.json` | Seven saved Linux results, their complete embedded configurations and fixture hashes |
| `derived.json` | Arithmetic used here, with scope warnings |
| `manifest.json` | Source/receipt SHA-256 and extracted Linux archive provenance |
| `collect_evidence.py` | Rebuild the digests from local receipts; no network or console actions |
| `linux-selected-source` | Selected source/patches from the preserved Tune5 Linux archive |

Evidence labels in this document:

- **Saved console measurement:** a receipt produced by an earlier agent on the
  PS5. It was inspected here; it was not rerun in this investigation.
- **Static finding:** behavior found in the current source or archived source.
- **Requirement:** work proposed here, not a completed implementation.
- **Budget/example:** arithmetic for design, not a predicted benchmark result.

Do not cite the host Vulkan test GPU as the PS5. Passing numerical tests on a
host GPU does not establish native throughput, subgroup behavior or I/O speed.
The native name `PlayStation 5 GPU (RADV NAVI21)` is a driver identity string,
not evidence that the console is a desktop RX 6900 XT.

### 2.1 Deployed native identity

Source: console receipt (`results/console-2026-11-10/README.md`) and
saved health (`results/console-2026-11-10/validation-3-mtp/health.json`).

| Field | Value |
| --- | --- |
| Console | PS5, firmware `13.590.001` |
| Address recorded in receipt | `<ps5-ip>` |
| Title | `PPSA99584` |
| Runtime build | `69d243532438b826` |
| Linked SELF SHA-256 | `af1f6b57a06400a4f8ba168896817b3770ae696001b75b72c60e7a2643cb876e` |
| Decrypted ELF SHA-256 | `79b75d6c8c92a123c2f94da2533a249cc52b242413847ea7b8f1732cdf290054` |
| Model bytes | `68,026,093,024` |
| Shard 1 SHA-256 | `92cee27ae5bbadcd732416a0f7a7f0acc092399dbbe8f5a5efa707c2ec0a49d7` |
| Shard 2 SHA-256 | `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` |
| Effective settings | `/data/strata/engine.conf` |
| Preset | `reference` |
| Context capacity | `32,768` tokens |
| Prefill window | `32` tokens |
| Expert reader workers | `4`, from the title source |
| Reported direct pool | `12,280,922,112` bytes |
| Plan available bytes | `11,641,225,216` |
| Planned expert staging | `268,435,456` bytes, 128 slots |
| Persistent cache | 126 entries |
| Planned aggregate dense budget | `4,294,967,296` bytes |
| Actual reported dense allocation ledger | `3,152,848,640` bytes; not a count of fully resident matrices |
| Actual reported GPU allocations | `4,392,536,176` bytes in the quick receipts |

The loaded graph is `qwen4exp`: hidden **2560**, **4** HC streams, HC rank
**320**, **48** layers, **512** experts/layer, router top-k **10**, intermediate
**640**, **12 QSA** layers and **36 GDN** layers. QSA has **24** query heads,
**2** KV heads and head dimension **256**. Obtain the remaining PLE/GDN/indexer
dimensions from the loaded metadata. Do not use historical placeholder defaults
as a memory or kernel geometry specification.

### 2.2 Current native measurements: what they actually establish

The current quick validation is useful correctness evidence, not a 2K/1,000
speed qualification. Inspect the nested responses rather than inferring counts
from the requested output cap or a document's description.

| Request | Actual prompt/output | Prefill t/s | Decode t/s | Scope |
| --- | ---: | ---: | ---: | --- |
| Greedy first | 16 / 1 | 1.393 | no decode interval | One short answer |
| Greedy repeated | 16 / 1 | 1.374 | no decode interval | Deterministic IDs |
| MTP off | 19 / 33 | 1.427 | **0.635297** | Same prompt/answer as next row |
| MTP on | 19 / 33 | 1.302 | **0.343769** | Same output IDs; EOS before 48 cap |
| Prefix first | 69 / 8 | 1.694 | 0.633796 | Cache capture |
| Prefix repeated | 69 / 8 | 0 evaluated prompt tokens | 0.637867 | 69-token prefix reused |

Sources:
greedy (`results/console-2026-11-10/validation-3-mtp/greedy.json`),
MTP (`results/console-2026-11-10/validation-3-mtp/mtp.json`),
prefix (`results/console-2026-11-10/validation-3-mtp/prefix-cache.json`).

Two corrections to existing prose are important:

- The **123,871,757-byte** console prefix-cache hit is for the recorded
  **69-token** prompt. Some status paragraphs call this a 2K hit. Compact 2K
  snapshot sizing exists separately, but this particular receipt does not prove
  a 2K console cache hit.
- The MTP test requested at most **48 outputs**, but emitted **33**. Its
  `mtp_drafts` is 48, `draft_tokens` is 44 and `accepted_drafts` is 21. Report
  the named denominators. `21/48 = 43.8%` is not 48 generated outputs and not
  a directly comparable acceptance statistic to every Linux drafter counter.

For the saved MTP pair:

| Metric | Off | On |
| --- | ---: | ---: |
| Decode time | 50.370 s | 93.086 s |
| Request total | 65.238 s | 111.485 s |
| Trunk model logical read bytes | 41.484 GB | 83.294 GB |
| Separate draft logical read bytes | 0 | 4.989 GB |
| Dispatches | 110,582 | 152,218 |
| Submits / fence waits | 48,275 | 60,265 |
| Head evaluations | 34 | 41 |
| Replay tokens | 0 | 15 |
| Rollbacks | 0 | 10 |

MTP-on achieves **54.1% of the off decode rate**, taking **1.848 times** its
decode time. This is one short, ordered comparison, with possible storage
warmth differences. It supports keeping speculation opt-in until net speed is
measured. It does not establish a model-wide MTP acceptance or regression rate.

The off request reports `storage_ms = 184,606.9`, exceeding its 65.238 s wall
time. `CountingSource` sums durations across reader threads. Those durations
overlap, and some are inside `trunk_ms`. They cannot be added to trunk, GPU wait
or wall time as disjoint costs. Likewise request read bytes include prefill;
they are not pure decode bytes/output.

An older
1,000-output diagnostic (`results/review-repair-2026-11-09/sustained-1000.json`)
recorded **0.710573 decode t/s**, **2.133191 prefill t/s**, 2,811,920
dispatches, 1,366,730 submits/waits and 747,415,871,840 logical bytes.
It used only **13 prompt tokens**, an older build and forced continuation that
degenerated into repetition. Use it to understand the historical execution
scale, not as a current valid 2K workload or quality result.

At evidence collection, the qualification directory contained a prompt and an
empty `run.log`, with no completed result JSON. Do not invent its result.

### 2.3 Linux baseline: verify which result is being matched

Sources:
[IQ2 Tune1](../docs/background/QWEN38_IQ2_XS_TUNE1_2026-11-07.md),
IQ2 app 128K (`../ps5/QWEN38_IQ2_XS_APP128_2026-11-08.md`), and the raw receipts
named in `linux-digest.json`.

These were runs on the PS5 under **Linux/HIP gfx1013**, not desktop GPU numbers.
The preserved Tune5 engine SHA-256 is
`26ac3d4c57a5d877c2bd3a201c9468f9e735bb6b60e778c5f5a9739eef4ab572`.

| Linux result | Prompt/output | Decode t/s | Prefill t/s | Conditions |
| --- | ---: | ---: | ---: | --- |
| Old IQ2 baseline | 2,048 / 1,000 | 18.7 | 112.9 | Older configured engine |
| Tune5 full top10 | 2,048 / 1,000 | **18.2** | **211.3** | No tail/cap approximation; DFlash2 and K8V4 remain enabled |
| Cap16/tail6, 3 GiB base | 2,048 / 1,000 | 29.4 | 211.2 | Approximate route policy |
| Same, 4 GiB base | 2,048 / 1,000 | 35.3 | 211.6 | Larger expert cache |
| Plus 1 GiB hot and predictor 2 | 2,048 / 1,000 | 37.3 | 210.0 | More overlap |
| Tail5/cap20/rank fold | 2,048 / 1,000 | **40.0 / 39.8 / 39.9** | 205–210 | Three code runs, approximate policy |
| Same fast preset, prose | 2,048 / 1,000 | **28.4** | 205.0 | Different task, lower acceptance |
| Prefill-focused 3.25 GiB, LM16K/MMQ40 | 2K / 1,000 | 36.8 | 223.8 | Distinct configuration |
| Same prefill-focused preset | 8K / 32K | see source | 266.3 / 280.1 | Some long-prompt outputs ended before 1,000 |

The primary code fixture SHA-256 is
`bc25926ad0c52a9286acab7c336412332469aa81b4d3559ded955073e058b58f`.
The three fast receipts record **1,000 actual outputs**, zero cached prompt
tokens and thinking off. The first and third share an answer hash; the second
differs. Their similar speeds do not establish deterministic approximate
outputs. The first fast run records
687 accepted of 728 proposed drafts; the full-top10 run records 665/710.
These are different prompts from the short native MTP test.

The full-top10 receipt uses a 3 GiB base, 768 MiB hot extension, ahead=0 and
GPU expert-cache argument 2. The peak fast arm uses 4 GiB, 1024 MiB, ahead=2
and argument 16. The difference between 18.2 and 39.9 therefore combines cache,
scheduling and approximation changes; it is not an isolated routing A/B.

The later sampled/thinking 128K-capacity application tests are also relevant:

- Hot768, 8K prompt, 1,000 outputs: **36.70 overall**, **27.46 reasoning**,
  **40.01 code phase**, prefill **175.9** t/s.
- Hot768, 8K prompt, 2,295 outputs to EOS: **33.90 overall**, prefill
  **259.1** t/s, a valid complete game in the saved check.
- Short greedy application run: **37.60 overall**, not 40 overall.
- The peak 40-code preset could fail the 128K hot-extension admission.

Thus 40 t/s is a real saved result, but not a guarantee for every prompt,
sampling policy, model quant, thinking phase or context capacity. The immediate
native target is to reproduce a **named result and its quality mode**.
The user's earlier IQ3_S results must not be silently substituted for IQ2_XS.

### 2.4 Linux configuration that produced the fast result

The exact per-run configs are embedded in the raw receipts. A stable nearby
serving config is also preserved in
`t5-iq2-c3875-a2-h1024-mmq40-config.json`.

The main policies to reproduce are:

```text
model                       IQ2_XS, original two shards
expert source               q38-speed-assets/contiguous-pack
base expert resident cache  4.0 GiB for the peak arm; 3.875 GiB stable variant
decode hot extension        1024 MiB
GPU expert-cache argument   16 (NOT the total expert memory capacity)
KV                          k8v4
prefill argument            2048
compute chunk               1024
layer-major superchunk      8192; a separate prefill arm uses 16384
draft                       dflash2, block/spec width 4, confidence 0.7
draft fallback              none
CPU pool workers            6
aux CPU IDs                 14,15 in Linux only; do not copy native IDs blindly
short-read                  0
route tail rank             5, enabled with the overlap path
verify entry cap            20
entry-cap rank fold         1
demand replacement          cycle-frequency, request frequency reset
demand lookahead            bounded ahead=2, hot-ahead=1
demand source               direct, mapped ready blobs, protected lifetimes
prefill MMQ                 enabled; policy 8 in earlier peak, 40 in final variant
dense prefill               packed F16 and BF16 paths, FP32 accumulations
prefill workspace           released/reused for decode, bounded DFlash2 loan
```

Native cannot obtain these behaviors just by putting these environment strings
in `engine.conf`. Most of them have no native implementation or parser entry.
The native reader needs equivalent semantics, not Linux-specific API names.

## 3. What is already implemented

Do not spend another cycle implementing these as though they were absent.

| Capability | Current status | Remaining performance work |
| --- | --- | --- |
| Native title registration and real GPU use | Deployed and serving the model | Performance architecture |
| Two-shard bounded GGUF access | Implemented | Better hot-path data layout and source accounting |
| Full QSA/GDN/HC/MoE/PLE graph | Implemented | Efficient persistent GPU graph |
| Output head | Two segments kept resident | Faster kernels, batched verifier projection |
| Deferred head after prefill | Implemented | Preserve it in the new prefill path |
| Expert grouping inside a window | Implemented | Larger grouping windows and grouped GPU launches |
| Four-operation expert batches | Implemented | Batch several experts and remove per-expert host wait |
| GPU GDN recurrence | Implemented | Better projection fusion and prompt algorithm |
| GPU QSA/HC/PLE alternatives | Implemented and selectable | Console A/B; remove CPU intermediates and duplicate state |
| Layer-partitioned expert quotas | Implemented | Capacity/policy tuned to real demand; fairness alone is insufficient |
| Compact prefix checkpoints | Implemented | Shared memory admission; fresh prefill remains separate |
| MTP pack and drafter | Implemented; real pack loaded | Fix bridge provenance; establish net benefit |
| Greedy MTP verification | Same IDs on the saved short console pair | Longer/mixed-case correctness and speed |
| DFlash2 | Present in Linux, **absent natively** | Port model, hidden taps, kernels and verifier integration |
| SSE and UTF-8 buffering | Implemented | Match final metric fields to blocking output |
| Build/config reporting | Implemented | Complete manifest and effective-policy identity |
| 2K/1,000 qualification tool | Implemented | Completed console receipts, identical comparison fixtures |

The native MTP pack has **28 tensors**, **822,153,824 bytes**, payload SHA-256
`fd6fb51ffa2f236fde688b6d52ce3331e4ee3ad7916426ad4a75d271ccdbbbe2`.
Its tensor-source provenance is
`4ef372235caf4a756be32c0c62856c251d24df3d785a0c7a9e8c7181e27a6e8c`;
that provenance hash is not the payload checksum. It was built from revision
`de4b8e4d43b917e7706784d8bb445c9af86a3540`.

## 4. Source map: Linux behavior versus native behavior

Line numbers below describe the inspected snapshot. Use the evidence manifest
if another agent changes the tree. Some fastest Linux changes exist in the
saved PS5 patch stack rather than the root checkout.

| Area | Linux reference | Native implementation / gap |
| --- | --- | --- |
| Graph ownership and replay | `src/core/session.cpp`, graph capture/replay around 205–410 and mapped handoffs around 539–797 | [qwen4exp_session.cpp](src/qwen4exp_session.cpp), `evaluate_trunk` around 483; CPU residuals and serial layer loop |
| Layer compute | `src/core/layer.cpp`, quantized projection selection, fused routing/GDN/HC, QSA | [gdn_layer_compute.cpp](src/gdn_layer_compute.cpp), [qsa_layer_compute.cpp](src/qsa_layer_compute.cpp), [hc_compute.cpp](src/hc_compute.cpp) |
| Expert demand cache | archived tail-build/expert_source.cpp (`results/linux-parity-investigation-2026-11-10/linux-selected-source/tail-build/expert_source.cpp`), demand and ready-plan paths | [expert_stream.cpp](src/expert_stream.cpp), small fixed slots, per-layer quota LRU |
| Cache primitives | `q38_demand_slots.hpp`, PS5 demand patches | Native cache needs byte-aware capacity and reuse-aware replacement |
| Read lookahead | `q38-demand-ahead.patch`, request tickets and bounded predictions | No equivalent cross-layer predictive scheduling in native MoE |
| Expert GPU compute | `iq_kernels.cu`, `row_dot_multi`, specialized down rows and grouped execution | [expert_compute.cpp](src/expert_compute.cpp), four generic operations per expert; waits at return |
| MoE orchestration | Linux verify/expert source publish ready expert plans | [moe_compute.cpp](src/moe_compute.cpp), CPU route/group/gather/reduce and sorted serial job consumption |
| Dispatch lifetime | HIP streams/graphs/events | [vulkan_compute.cpp](src/vulkan_compute.cpp), `dispatch_batch` 351–505, `dispatch` 596–end, one command buffer/fence |
| Dense weight placement | `native_dense.cpp` and prefill dense patch | [dense_compute.cpp](src/dense_compute.cpp), full residency only when matrix fits its tile grant |
| Output projection | `native_head.cpp`, native quantized head kernels | Native full-vocabulary generic row shader, host logits |
| Prompt kernels | `src/prefill/prefill.cpp`, grouped products/layer-major state | Native shares small-window executor with decode |
| Prompt dense kernels | saved F16/BF16 patch (`results/linux-parity-investigation-2026-11-10/linux-selected-source/dense-build-bf16-1024/gemm.cu.patch`) | Generic eight-token row tile |
| Prompt MoE | `moe_mmq.cu`, `moe_fused_iq.cu` | No equivalent grouped quantized matrix engine |
| Decode attention | `qsa_decode_attn.cu`, split reductions and compressed KV | CPU reference attention by default; optional synchronous GPU helper |
| Prompt attention | `qsa_prompt_attn.cu` | Per-token state/attention inside a 32-token window |
| DFlash2 | `dflash2.hpp`, `dflash2.cpp` | Native `off`, `suffix`, `mtp` only |
| Approximate verification | saved ecap-rank kernel (`results/linux-parity-investigation-2026-11-10/linux-selected-source/ecap-rank-build/q38-iq3s-tune5-ecap-rank.hip`) | No equivalent entry cap/rank-preserving fold |
| Memory planner | Linux phase-specific staging, GTT/RAM admission | [memory_plan.cpp](src/memory_plan.cpp), coarse dense/staging presets and duplicated optional QSA KV |
| Configuration | Complete embedded Linux per-run config | [engine_thread.cpp](app/strata/engine_thread.cpp), native title settings expose a smaller set |

Do not rebuild the root checkout and assume it is the measured Linux binary.
The saved
combohc link command (`results/linux-parity-investigation-2026-11-10/linux-selected-source/combohc-build/commands.json`)
combines specific DFlash2-loan, dense-BF16 and MMQ-down libraries. Its
provenance (`results/linux-parity-investigation-2026-11-10/linux-selected-source/combohc-build/provenance.json`)
records the measured binary hash. Recover the corresponding patch chain when
porting semantics.

## 5. Quantitative design constraints

### 5.1 Token and bandwidth budgets

| Decode target | Available time per emitted token |
| ---: | ---: |
| 18.2 t/s | 54.95 ms |
| 20 t/s | 50 ms |
| 30 t/s | 33.33 ms |
| 40 t/s | 25 ms |

These are amortized budgets. A verified block can emit several tokens; its
cost must be divided by the **actual number emitted**, including rejection,
drafting and replay costs. Instantaneous burst delivery is not throughput.

The old native diagnostic read about **747 MB per emitted token**, including
its small prefill overhead. Sustaining 40 t/s with that same logical byte
volume would require approximately **29.9 GB/s** of logical source service.
This is arithmetic, not a measured SSD capability. In contrast, **80 MB/output
at 40 t/s requires 3.2 GB/s**, and 100 MB requires 4.0 GB/s.

Logical `read_exact` bytes may be served by a filesystem cache. Distinguish
them from physical device reads. Nevertheless, reducing unnecessary logical
reads and copies is essential even when those reads hit RAM.

The Linux handover records about 80.6 GB/1,000 outputs for one 35.3 t/s arm,
and 102 GB for a faster 37.3 t/s ahead=2 arm. **More reads can be faster when
overlap improves.** Optimize exposed read latency, not just the byte counter.

### 5.2 A fence count is not a GPU compute profile

The MTP-off quick request has 48,275 submits and waits. Its measured
`wait_ms` is only **9.46% of total request wall time**. Removing that recorded
wait alone cannot explain a roughly sixtyfold improvement. CPU orchestration,
blocking reads, shader execution, mapping and their dependencies need separate
measurements. Some GPU execution is itself included in fence time.

Conversely, the high number of host boundaries makes a 25 ms output budget
hard to reach even after reads become faster. Both scheduling and the larger
storage/cache costs must be addressed.

### 5.3 Memory is one physical budget

Native memory accounting reports one direct pool, plus CPU allocations that
must also be admitted correctly. Linux's VRAM/GTT terminology is not a second
set of physical chips. Never sum unified-memory aliases as extra capacity.

The current optional GPU QSA helper adds another complete FP32 KV copy while
retaining the CPU reference cache. At 32K, 12 layers, 2 KV heads and dimension
256, raw FP32 K+V is:

```text
12 * 32768 * 2(K,V) * 2(KV heads) * 256 * 4 = 1,610,612,736 bytes
```

The raw K8V4 payload at that geometry is about **301,989,888 bytes**, before
scales, rotations, pooled index data and alignment. That is a design sizing
comparison, not a complete native allocation estimate or a measured speedup.

Copying Linux's 4 GiB base + 1 GiB hot cache into the current native layout
without removing duplicated state and redundant workspaces can exceed the
usable pool. A larger cache must come from an explicit memory plan, with
measured native allocation headroom, not from deleting reserves arbitrarily.

### 5.4 Release optimization is already enabled

The local title build script explicitly configures `CMAKE_BUILD_TYPE=Release`.
The cached title engine's generated flags use **`-O3 -DNDEBUG`** for both native
libraries. The saved Linux link also uses `-O3 -DNDEBUG`. This does not prove
identical CPU instruction selection, but it rules out treating “switch the
native build from Debug to Release” as the missing fortyfold optimization.
Record compiler versions, CPU code-generation flags and shader optimization
settings in subsequent experiments.

## 6. Required implementation work

All proposed performance modes must be opt-in until native correctness and
performance evidence justify selecting them. Preserve the existing reference
executor for differential tests. Keep work in `ps5-native/`; do not modify the
Linux engine or its saved assets as part of this port.

### R01 — Make profiling explain the critical path

**Priority: first.** Without this, later choices will be guesses.

Add a profiling mode with a machine-readable receipt. Record independent
monotonic wall intervals and GPU timestamps, with phase boundaries for:

- startup/model admission, fresh prefill, cached-prefix restore and decode;
- embedding and PLE reads;
- each layer's HC-attention, QSA/GDN, HC-FFN, router, shared expert, routed
  experts and reduction;
- final HC and output head;
- draft proposal, verifier trunk, verifier heads, acceptance, state commit,
  rollback and replay;
- demand read queueing, service, completion-to-use and the host's exposed wait.

Use Vulkan timestamp queries when supported. Query timestamp-valid bits and
timestamp period; handle wrapping and unsupported queues explicitly. Read
queries after completion rather than inserting a fence after every operator.
Provide a bounded CPU-timer fallback with a clear label when GPU timestamps
are unavailable. Do not report CPU fence duration as pure shader duration.

Add counters for actual successful read calls/bytes, buffered/direct mode,
expert versus dense/head/embedding/PLE/draft sources, demand versus prediction,
cache avoided bytes, queue depth and read latency distributions. Record p50,
p95 and maximum exposed waits, plus per-thread CPU time where the OS exposes it.
If physical SSD counters are unavailable, record `unavailable`, not zero.

Publish real allocation and residency totals: fully resident dense bytes,
streamed dense bytes, cached expert payload/padding, in-flight payload,
authoritative state, duplicate mirrors, shared scratch, draft weights and
checkpoint/cache bytes. The current dense ledger includes tile storage and
must not be renamed to fully resident weights.

**Acceptance:** a short profile can explain the largest wall-time intervals
without summing overlapping worker durations. Profiling-off overhead is
negligible in a same-build A/B. A 2K/1,000 receipt includes separate prefill
and decode deltas for every count used as bytes/output or submits/output.

### R02 — Repair cache/read evidence before tuning cache policy

Static finding in [expert_stream.cpp](src/expert_stream.cpp), around 242–245:
miss counters, miss bytes and route trace are updated **before** slot admission
can fail. A later branch returns `false`. Retrying `try_submit()` can therefore
record requests that performed no read and repeat route entries.

An earlier independent host probe recorded **20 failed admissions, zero read
bytes, 20 misses and 20 route entries**:
`cache_backpressure.json`.
The source still has this update ordering at this investigation's snapshot.

Implement separate counters/events for:

```text
logical route entry
distinct expert required by this layer/window
cache lookup / ready hit / pending-load join
admission success / admission backpressure
read started / read completed / read failed
prediction hit / unused prediction / cancellation
```

Only an actual accepted miss should increment admitted-miss counts. Successful
read bytes must be counted from completed reads. Capture logical routes once
at routing, independently of retries and cache admission. Include request,
phase, token/window, layer, expert, routing rank, weight, event type and sequence
number, using a bounded binary trace if JSON is too expensive.

Route capture currently starts before prefill in
[strata_engine.cpp](src/strata_engine.cpp), around 81–82. The saved trace called
“decode routes” can therefore include prefill traffic. Make the phase explicit.

The existing replay repeats admission records using four-byte synthetic roles.
That measures an entry-policy simulation, not byte-capacity retention, true
model reads or speed. Do not interpret the identical 22,812 replay hits at
64/126 slots as proof of a production cache win. Retry duplicates are a
plausible contaminant, not yet a quantified explanation of that exact count.

**Acceptance:** backpressure produces zero completed-read bytes and no duplicate
logical routes. Replay consumes phase-labelled routes and real layer payload
sizes, and reports hits, avoided bytes and predicted service exposure separately.

### R03 — Inventory weights and plan full dense residency deliberately

Static finding in [dense_compute.cpp](src/dense_compute.cpp): a matrix is
resident only when **the whole matrix fits the granted tile**. Otherwise each
`project()` rereads every tile on every call. There is no retained partial-matrix
cache. Most title matrices are offered a **16 MiB** per-matrix budget.

The 4 GiB aggregate dense budget does not imply that every matrix is resident.
The remaining-matrix floor in `reserve_dense_resident()` also reserves
`pending * min_tile`, rather than each future matrix's actual size. This was a
constructor-survival fix, not an optimal placement policy.

At startup, enumerate every matrix before allocating it. Record tensor name,
type, source bytes, shape, use frequency, stride, conversion needs and candidate
residency cost. Separate output head, router/HC, shared experts, QSA/GDN dense,
PLE projections, embeddings/table rows and routed experts.

Choose fully resident matrices by actual size and expected repeated-read cost.
Avoid constructor-order allocation. Allocate segment-backed views when a
matrix exceeds one storage-buffer limit. Keep the two head segments resident;
do not reintroduce the old 337 MB/head-evaluation reread.

For matrices that genuinely cannot remain resident, define double-buffered
asynchronous tiles with byte-range lifetimes. Optionally retain a useful
partial prefix, but count its actual benefit rather than naming every tile a
resident matrix. A dense read must not block a reader mutex needed by experts.

**Acceptance:** produce `dense_inventory.json` and a planned/actual placement
receipt. After warm startup, the fully resident tensors produce zero weight
source reads during decode. Streamed tensors have exact per-phase byte totals.
The constructor still rejects a plan that cannot fit every necessary buffer.

### R04 — Replace the small staging cache with a real expert memory tier

Separate **persistent expert residency** from **temporary in-flight staging**.
The current 128 largest-size slot design couples them. The layer-partitioned
policy gives only about 2–3 entries/layer at 126 entries over 48 layers, while a
single token selects 10 experts/layer. It cannot retain a representative
multi-token working set at that capacity.

Implement a byte-budgeted arena with stable GPU-readable views. A useful cache
key includes model/pack identity, layer, expert and layout/version. Store real
payload lengths; allocate size classes or best-fit extents so every expert does
not pay the largest layer's size. Track alignment and guard padding separately.

Start with bounded capacity sweeps, for example 256 MiB, 512 MiB, 1, 2, 3 and
4 GiB **when admitted**. These are experiment points, not a claim that all fit.
Compare at equal payload budgets. Measure real native remaining memory before
attempting a Linux-size decode extension.

Port the useful Linux replacement semantics:

- Protect every expert referenced by an admitted verifier/prefill window.
- Prefer entries with useful recurrence across layer cycles over blind global
  LRU. Evaluate cycle-frequency and a per-layer floor with a shared adaptive
  remainder against the current strict partition.
- Reset or decay request-specific frequency deliberately; model/prompt changes
  must not retain stale popularity indefinitely.
- Reuse an existing pending load rather than read the same expert twice.
- Distinguish ready, loading, referenced and evictable entries.

GPU users need a completion token, not just a C++ lease that ends when commands
are submitted. A slot becomes evictable only after **all** submitted readers
finish. A cancelled read may free its slot only after the OS read no longer
touches it. A stale prediction completion must not overwrite a newer owner.

**Acceptance:** adversarial ownership tests cover eviction, load failure,
cancellation, duplicate demand and GPU completion. Real-route replay and native
A/B show avoided bytes/exposed-wait changes. Fairness and throughput are
reported separately; preserving one entry/layer is not itself a speed result.

### R05 — Pack expert roles together and overlap SSD reads with useful work

The current native reader performs three role reads per admitted expert from
the original GGUF role-major tensors. Linux's fast source uses the contiguous
expert pack: gate/up/down payloads for an expert are described as one blob.

Implement an optional derived pack, leaving the GGUF shards unchanged. Its
manifest must bind original shard hashes, geometry, per-role quant types,
offsets, payload sizes, packing alignment and version. A derived pack can store
aligned expert blobs with a local role-offset table. Repack bytes without
requantization for the first version.

Use the Linux pack as an input only after verifying its exact layout. A 35.45 GB
contiguous expert pack is recorded in the Linux handover; that does not make it
interchangeable with a native GGUF offset table. Converted/transposed formats
need matching kernels and explicit provenance.

Provide bounded asynchronous read queues through a supported native mechanism:
worker `pread` is acceptable initially; native AIO may be used after its real
semantics are verified. Linux `io_uring` and Linux `O_DIRECT` assumptions are
not portable instructions for PS5 OS.

Benchmark role-separated versus contiguous reads at actual expert sizes and
record throughput/latency for a small queue-depth/worker sweep. Check the
filesystem serving the model and actual device identity. `/data` is a path,
not proof of which SSD supplies the payload.

Admit all distinct demands for a layer/window, issue misses early, execute
ready cached experts and shared work while cold experts load, and consume
completed cold groups without waiting for an arbitrary expert-ID order. The
current sorted-job future consumption can expose the slowest early job while
later jobs are already ready. Preserve routing-rank reduction order through
separate output slots when required for numerical comparisons.

Add bounded ahead=0/1/2 experiments after demand reads are reliable. Predictions
are hints: they may alter I/O timing/cache admission but never the selected
expert IDs or weights in the full-route mode. Carry a request epoch/ticket,
cancel/drain on transitions and reserve demand capacity so prediction cannot
starve an actual route.

**Acceptance:** a timeline shows GPU work during outstanding SSD service, no
read-buffer recycling while a GPU user is active, and measured exposed-wait
reduction. Unused predictive bytes and priority inversions are visible.

### R06 — Introduce asynchronous GPU execution and device buffer views

Current `VulkanCompute` owns one command buffer and fence, resets pools and
waits inside every `dispatch()` / `dispatch_batch()`. `DenseCompute::evaluate`
returns a host pointer. This API makes CPU-visible completion part of every
projection contract.

Add an opt-in executor with two distinct operations:

```cpp
// Illustrative interfaces, not an existing API.
DeviceView record_projection(CommandBatch&, WeightView, DeviceView input,
                             MatrixShape, ScratchArena&);
Completion submit(CommandBatch&, DependencyList);
HostView readback(DeviceView, Completion);  // only at a real CPU boundary
```

Represent views with buffer, offset, length, shape/stride, access state and
owner. Record dependent projection/elementwise/attention/reduction operations
without returning their data to the CPU. Submit at actual boundaries: CPU
routing if still used, newly ready expert groups, final sampling or state
transfer. Batch several experts rather than only four operations for one.

Use a ring of command buffers/descriptors/fences. Timeline semaphores are
optional after capability verification; a fence ring is a valid fallback.
Never reset a descriptor/command pool still referenced by submitted work.
Retain weight and scratch ownership until completion. Bound the ring to avoid
unlimited in-flight memory.

Specify host-write visibility, shader-read/write dependencies and host-read
invalidation for noncoherent mappings. Track dirty ranges and ownership;
repeatedly flushing whole resident buffers is unnecessary. Do not flush stale
CPU mirrors over GPU-produced data. Unified memory does not remove these
ordering requirements.

Reuse descriptors and command templates for stable shapes where possible.
Vulkan has no requirement to reproduce CUDA graph APIs verbatim; equivalent
bounded recorded work and synchronization is sufficient.

**Acceptance:** a profile shows a substantial measured reduction in
submits/host waits per evaluated token while preserving results. Test
noncoherent memory, partial failure, cancellation, slot reuse and rollback.
Do not remove waits until every buffer's lifetime has a completion owner.

### R07 — Keep the residual graph and MoE aggregation on the GPU

Move the authoritative `[token, stream, hidden]` residual into a GPU view.
Implement GPU HC normalization, down/up projections, low-rank activation,
stream combine, injection and residual write as one recorded chain.
The existing GPU HC helper still executes its low-rank activation on the CPU;
enabling `gpu_hc` alone does not create that chain.

Likewise keep router logits/top-k output, expert input gathering, per-expert
activation, routed weighting, rank-ordered summation and shared-expert gating
on the device. Small routing results can cross to CPU for I/O scheduling, but
not full activation tensors after every expert.

Retain independent contribution slots when accumulating out of completion
order. The final reduction must follow the intended order or have an explicit
numerical-tolerance policy. Dispatch a grouped MoE worklist containing expert
view, token row list, routing weights and destination slots.

Move PLE recurrence and its projections into the same chain. Hash/table row
selection may remain a small CPU task initially; overlap row reads with
preceding device work and deduplicate repeated table rows. Bound the PLE row
cache separately and include it in the memory plan.

Use the current `qsa-attention`, `qsa`, `all` presets first as **diagnostic
A/B options**, not as proof of a fast whole graph. More small synchronous
GPU launches may lose to a CPU stage for short windows.

**Acceptance:** host-visible activation transfers occur at documented
boundaries, not every layer/expert. Differential tests cover all HC streams,
PLE history and shared-expert scale. A real native profile verifies the gain.

### R08 — Port optimized quantized decode kernels, especially the head

The existing `quant_rows.comp` is a useful numerical fallback. It performs
byte extraction/dequantization per element and a 64-lane shared-memory
reduction per row. `quant_rows_tiled.comp` reuses a decoded weight across eight
tokens, but remains a row kernel rather than a grouped matrix engine.

Create shape/type-specialized kernels for the **actual tensor inventory**.
The model mixes formats: its label IQ2_XS does not mean every tensor is GGUF
type 17. The Linux handover identifies expert gate/up types 16/22/29 and down
type 42; verify the installed metadata rather than applying one decoder to all.
The native head is IQ4_XS and needs its own measured path.

Port the contracts of Linux `row_dot`, `row_dot_multi`, native head and
expert down specializations:

- Load packed quant blocks/vector words, reuse scales and codebook values.
- Quantize a common activation once where that kernel family requires Q8
  activations; share the result across consumers using the same input.
- Process multiple rows or experts per workgroup with coalesced accesses.
- Reuse each weight block across verifier columns where profitable.
- Fuse gate/up projection or their load schedule; feed SiLU-product directly
  to down projection without host inspection.
- Use subgroup reductions after querying supported subgroup behavior; retain
  a correct fallback. Do not assume CUDA warp32 from `local_size_x=64`.
- Evaluate packed FP16 arithmetic with FP32 accumulation for appropriate dense
  paths. Query integer dot-product/FP16 capabilities before selecting them.

The current device constructor supplies queue information but no optional
feature-enable chain. Querying support alone will not enable optional shader
features. Add explicit supported-and-enabled feature reporting and enable only
the features a selected kernel needs, with validated fallback pipelines.

PS5's RDNA2-class GPU does not acquire RDNA3 WMMA or NVIDIA tensor cores from
a shader flag. A portable SIMT/packed-half/int-dot strategy is needed where
the driver does not expose newer matrix operations. Inspect compiled shader
statistics/disassembly if available to detect scalarization, register spills
and excess barriers.

Make output-head evaluation a first-class microbenchmark: identical resident
337 MB head, same input vectors, full-vocabulary logits. Measure single-row
and verifier-row batches. Preserve all vocabulary rows, normalization and
sampling behavior. A smaller draft vocabulary is allowed for a drafter, not
as an undisclosed replacement for the target head.

The observed 178.5 ms/head evaluation cannot fit a 25 ms/output budget at one
head per token. Reduce its measured latency and/or amortize work across
verifier rows. It is not valid to assign it a guessed 1–2 ms target and declare
the rest solved.

**Acceptance:** every supported format/stride/shape has comparison vectors
against independent dequantization and the reference shader. Measure error,
argmax changes and native time. A Q8-activation fast path changes rounding and
needs numerical qualification; it is not automatically byte-identical.

### R09 — Make QSA state authoritative on device and add compressed KV

Keep CPU reference QSA for tests. The optimized path should own KV and index
state once, on the device, rather than retain a full CPU cache plus a GPU copy.
Use small mirrors only for necessary routing/control metadata.

Port, in order:

1. Norm/RoPE, index query/key preparation and pooled-block update.
2. Block scoring, deterministic tie handling and selected-cell expansion.
3. Decode attention with bounded split reductions and stable online softmax.
4. Batched prompt attention with causal positions and selection semantics.
5. Linux-compatible K8V4 representation, scales/rotation and decode/prompt
   consumers, behind an explicit KV-format choice.

The current CPU `attention_cpu()` loops heads, selected cells and dimensions,
using double accumulators and scalar exponential work. Increasing SSD speed
cannot remove that cost at long active contexts. Conversely, fixing QSA alone
cannot remove the short-prompt head/cache deficit.

Rollback must truncate logical KV/index history without copying the full
context. Rebuild affected incomplete pooled blocks and preserve absolute RoPE
positions. Full checkpoint restore must repopulate every authoritative state
component. Existing restore fixes are important regression cases.

K8V4 changes numerical precision. Compare its logits/outputs against the chosen
Linux K8V4 baseline, while preserving native FP32 as the higher-precision
reference. Do not describe K8V4 as exact FP32 equivalence.

**Acceptance:** parity at block boundaries, partial final blocks, 2K/8K and a
prompt that fits within 32K with generation headroom. No 128K prefill. Memory
receipts show the full mirror eliminated in the optimized mode.

### R10 — Optimize GDN for both single tokens and long prompts

GDN recurrence already runs on GPU. The missing work is not “add a GPU GDN.”
Current GDN still evaluates QKV, z, alpha and beta separately, marshals some
gates through CPU memory and uses the small-window recurrence executor.

Fuse compatible input projections or record them together; share activation
quantization and normalization work. Move alpha/beta preparation and output
norm/gating into device operations. Keep convolution history and recurrent
matrices authoritative on the GPU.

For prompt processing, port the relevant Linux GDN prompt/chunk algorithm and
its state handoff. A serial recurrence can remain as a validation fallback;
large prompt matrices and bounded chunk recurrence should have an explicit
schedule. Do not naïvely execute independent chunks in parallel when later
chunks depend on earlier recurrent state.

**Acceptance:** compare final recurrent/convolution states and subsequent
decode logits after different chunk sizes. Include rejected-draft rollback and
accepted-prefix replay. Measure projection, recurrence and normalization
times independently on the console.

### R11 — Build a separate large-batch prefill executor

Raising `config.max_tokens` from 32 is insufficient. The 32-token bound is
enforced throughout dense, MoE, expert, HC, GDN, QSA and Vulkan validation.
Scratch sizes and shader limits assume it. Change the architecture, then
extend validated capacities deliberately.

Add `PrefillExecutor` or an equivalent explicit path. Use separate controls:

```text
context capacity          total admitted sequence length
prefill superchunk        how many prompt rows remain at one layer
compute tile              rows processed by a dense/GDN/QSA kernel
expert staging depth      number/bytes of expert blobs in flight
decode/verify window      target rows evaluated for speculative generation
```

Suggested initial compute sweep: 128/256/512/1024 tokens after memory
admission; superchunks 2K/8K and, if admitted, 16K. These values are based on
Linux mechanisms, not a promise that the same optimum applies natively.

Layer-major scheduling should keep a superchunk's residuals on the device,
run one layer over it, then advance to the next layer. Group every token's
top10 routes by expert and read each required blob once for the group. Apply
expert products over its full member-row list before eviction. This amortizes
the same expert weights over far more rows than a 32-token slice.

Implement grouped quantized matrix multiplication for gate/up/down, with a
bounded tiled SIMT/packed arithmetic implementation suited to the actual GPU.
Port the Linux MMQ layout and accumulation contracts, not its CUDA launch
syntax. Dense prefill needs tiled GEMM with activation/weight reuse; eight
independent row accumulators are only an initial building block.

Overlap read stages and compute stages using protected double/ring buffers.
Handle a larger-than-tile expert group by subdividing its member rows while
keeping weights resident. Keep output ordering by original token and routing
rank. Do not compute the target head at every prompt position: retain the
current last-position-only behavior for ordinary prefill.

Memory admission should select the largest supported schedule that fits, log
the selected path and state the reason for any fallback. Linux already shows
how a larger decode cache/ahead reserve can reject layer-major prefill and
reduce 32K throughput from roughly 265 to 179 t/s. A fallback must be visible.

**Acceptance:** compare small-window versus new-prefill final states/logits and
continuations. Benchmark fresh 2K/8K and at most a fitting 32K-capacity case.
Record unique experts/read bytes per layer, group-size distribution, compute
utilization, fallback reasons and final head count.

### R12 — Port DFlash2 rather than treating MTP as its replacement

Linux's DFlash2 is a **five-layer block drafter** with hidden 2560. It consumes
the mean across four HC streams after target layers **5,15,25,35,45**, then
drafts a masked block. Its model, context ring, candidate selector and draft
head are different from the native single MTP block.

Implement a separate `DFlash2Drafter` with explicit model-format/version checks.
Reuse or convert the selected Linux Q4_0/selected-head pack with byte-accurate
layout validation. Do not load a `.pack` by guessing its tensor offsets from
the native MTP GGUF. Bind draft pack, target model, tokenizer and draft-vocab
map hashes in a manifest.

Expose target hidden taps without CPU round trips: collect the required layer
outputs during prefill/verification into a bounded device buffer, with the
same stream mean, layer numbering and accepted-position policy as Linux.
Verify layer numbering against the actual collection site before porting it.

Implement the draft context projection, per-layer K/V ring, mask/anchor input,
norm/convolution/attention/MLP stages, draft-head subset, top candidates and
rank-256 bilinear candidate selection. The existing Linux header/source define
these contracts; MTP acceptance is not a substitute for those computations.

Start with greedy verification: full-route target top10, no approximate cap or
tail. Batch target rows and head evaluations so a draft block reuses weights.
Maintain explicit committed-prefix, draft-prefix and target-window ownership.
On rejection, preserve exactly the accepted prefix and restore all remaining
state. Reuse existing accounting tests for committed versus evaluated tokens.

Measure width/confidence options against `off`. Report proposed, verified,
accepted, rejected, replayed and **emitted** tokens, draft latency, target
latency and I/O. A high acceptance fraction can still lose if the draft model
is too expensive or its state is rebuilt redundantly.

Sampled/thinking Linux application parity is a separate gate. Current native
speculation is restricted to temperature zero and no stop strings. Do not
enable greedy acceptance at temperature 0.6 and claim the target distribution
is preserved. Implement and test the appropriate sampled acceptance/correction
policy, or label an experimental speed projection explicitly as Linux does.

**Acceptance:** same greedy target IDs on held-out prompts with approximation
off; useful accepted tokens per unit wall time; no context-ring corruption on
rollback/reset/cache reuse. Net speedup must be shown over the same build with
speculation off using 1,000 actual outputs.

### R13 — Correct and profile the existing MTP path

Do not remove working MTP or rebuild the already available pack needlessly.
Keep it as an independent candidate, with its own timing and memory policy.

An independent host integration probe found a remaining accepted-bridge issue:
after a draft batch is accepted and `mtp_resync` runs, the MTP cell at
`draft_base - 1` can remain speculative. Current code syncs starting at
`draft_base` without first confirming that bridge from the stored target row.

Evidence:
current (`results/completion-audit4-2026-11-10/mtp-bridge-current.json`),
audit-only corrected variant (`results/completion-audit4-2026-11-10/mtp-bridge-corrected.json`).
Three tiny-fixture requests accepted 45 drafts; 12 resyncs left 12 unconfirmed
bridges. An audit-only `commit(draft_base-1, drafts[0])` before sync removed
those unconfirmed cells without changing target IDs/acceptance in that probe.
This is not a measured real-model speed improvement.

Implement bridge confirmation at the correct retained target row, with bounds
and provenance checks. Do not copy the one-line audit experiment without
checking cell lifetime under partial acceptance, EOS and prefix reuse. Test
the integration through the actual engine, not a private copied drafter.

Then profile why the real MTP test reads 4.989 GB from its own pack and doubles
target logical reads. Inventory resident versus streamed draft matrices,
prompt warm rows, repeated resync work and head calls. Consider resident draft
dense weights and block head evaluation only if they leave enough expert
cache and yield a measured gain. Turn MTP off automatically only through a
visible policy, not a hidden behavior change.

**Acceptance:** confirmed bridge invariants, identical full-route greedy IDs,
and net measured speed. A correctness pass with 43.8% raw proposal acceptance
does not satisfy the speed gate.

### R14 — Reproduce Linux's approximate route policy as a distinct mode

This requirement is needed to reproduce the **39.9 t/s preset**, not to reach
full-route functional parity. Keep it off by default and name it in health,
logs, responses, benchmark labels and the UI.

Port **the exact selected policy** rather than “top-k 5”:

- Tail skip acts on distinct missed experts whose ranks meet the chosen rule
  across the verify window. The Linux demand-overlap patch has a specific
  skip/zero-output path. Cache-resident handling and the cold-only option
  differ; do not substitute one silently.
- Verify cap20 is an **entry cap**, not a cap on unique expert IDs, bytes or
  top-k per token. Anchor top10 entries remain; high-weight later entries are
  retained up to the cap; other entries are redirected with zero weight.
- Rank-preserving fold is necessary because redirected zero-weight IDs can
  still affect the distinct-expert best-rank calculation used by tail skip.
  A zero contribution does not make its routing metadata irrelevant.
- The retained entries, ties, duplicates, padding and sum behavior must follow
  the archived kernel and its contract tests.

The archived cap code marks the first K entries as anchor, chooses up to
`cap-K` later entries by weight, then redirects dropped entries. Preserve the
tie order and capacity constraints. Its maximum window is bounded; do not
extend it to large prefill windows without a separate design.

Do not call this mode lossless just because anchor top10 is retained. Later
positions see approximate computation; the saved Linux reports explicitly
decline an exact-output claim. Do not compare its throughput against native
full top10 and call the whole delta a Vulkan regression.

**Acceptance:** GPU/reference contract tests, exact off-mode behavior, visible
quality label and a held-out quality report. Reproduce the original Linux
code fixture and add prose, arithmetic/JSON, tool calls and thinking tasks.
The existing 3/4 quality screen and arithmetic failure are limits to carry
forward, not evidence that all useful workloads are safe from regression.

### R15 — Make memory admission phase-aware and based on live ownership

Use one allocation ledger over the physical pool and CPU memory constraints.
Count aliases once. Track host allocations and Vulkan requirement/alignment
sizes, not just requested payload bytes. Bound metadata, descriptor/ring
storage, stacks, reader buffers, snapshots, conversion scratch and UI/server
memory as well as model data.

Plan separately for startup conversion, prefill, decode and speculation.
Transitions must drain users before reusing buffers. Release large prefill
scratch before admitting a decode hot extension; loan a workspace to a drafter
only while the previous owner is idle and reclaim it through an explicit
completion dependency.

Treat checkpoint/prefix-cache memory as live memory. Compact snapshots already
avoid full-context copies for short prompts, but the 512 MiB cache cap is a
limit, not a reservation guaranteed by the trunk plan. Concurrent prefix
capture, rollback and draft state must fit the same physical budget.

Eliminate duplicated CPU/GPU KV in the optimized path before promising Linux
cache sizes. Reuse compatible activation/scratch arenas across layers instead
of allocating every temporary at every layer's maximum. Keep long-lived
recurrent states separate from ephemeral scratch so reuse cannot corrupt them.

Expose planned, actual, peak and remaining bytes, with category definitions.
Do not sum `dense_resident_bytes` and `head_bytes` blindly: the current dense
allocation ledger is used by head `DenseCompute` too, while the plan reports
head as its own category. Resolve any conservative double charging explicitly.

**Acceptance:** all supported presets admit within the actual native pool,
allocation-failure rollback restores prior limits, and repeated short/8K
requests show no leak or increasingly slow memory pressure. A refused large
preset reports the failing category and the smaller admitted alternative.

### R16 — Use CPU capacity for useful overlap, not an utilization target

More total CPU utilization is not a speed goal. A serial inference thread
waiting on storage/GPU can leave most cores idle while still being the
critical path. More reader threads can also compete for memory bandwidth or
increase SSD tail latency.

Measure per-thread running time and runnable/waiting states. Identify which
native CPUs are actually available before applying affinity. Linux CPU IDs
14/15 and its six-worker policy are reference choices, not portable native
affinities.

Use CPU workers for bounded reads, packing, request preparation, predictive
route hints and PLE/embedding row selection. Keep frequently repeated dense
math and full QSA attention on the GPU when measurements support it. Benchmark
2/4/6/8 readers where available, together with queue-depth changes; do not
change both and attribute all gain to core count.

Hybrid CPU/GPU expert compute is a later optional branch. Implement it only
if a profile shows a useful CPU compute opportunity and GPU work can overlap
it without delaying the reduction. Linux includes CPU expert kernels and
fallbacks, but its fast mapped demand path is not proof that running half the
native experts on CPU will help.

**Acceptance:** a worker/affinity table with throughput, exposed waits, CPU
time and memory pressure. Select based on speed and stability, not highest
aggregate CPU percentage.

### R17 — Expose the controls needed for reproducible native experiments

Extend native settings and health for the implemented options, including:

```text
execution_mode             reference / device_graph
kv_format                  fp32 / supported compressed choice
dense_residency_policy     explicit inventory-based policy
expert_cache_mib           persistent payload budget
expert_staging_mib         in-flight staging budget
expert_cache_policy        global / partition / cycle-frequency candidate
io_workers / io_depth      bounded independent controls
demand_ahead               0 / supported bounded depth
prefill_compute_tokens     admitted compute tile
prefill_superchunk_tokens  admitted layer-major chunk
draft_kind                 off / suffix / mtp / dflash2 when implemented
draft_width / confidence   effective values
route_tail_rank            0 off; explicit approximate value
verify_entry_cap           0 off; explicit approximate value
verify_rank_fold           explicit boolean
profile                    off / bounded detail level
```

These are proposed names, not currently accepted `engine.conf` keys. Prefer
simple native controls over importing dozens of unrelated environment flags.
Reject or clearly report unrecognized/unsupported values; publish requested
versus admitted settings and fallback reasons. Request-level overrides must
not change process-wide memory ownership unsafely.

Include source/build manifest, toolchain, shader hashes, driver build,
effective config hash, model/pack hashes, context capacity and quality mode in
every benchmark receipt. The build identifier must cover generated shaders,
app configuration headers and build options, not just selected `.cpp` files.

Match SSE final metrics with blocking response metrics. Report overall,
reasoning and code-phase rates only when token phase accounting exists and
is clear. API/UI streaming flags must describe actual behavior.

**Acceptance:** another agent can rebuild a named preset from a manifest and
verify effective settings from `/health` without relying on stale prose.

### R18 — Defer dual-SSD work until single-device behavior is understood

The user's original order remains useful: get a fast working native engine
first, then test internal SSD plus M.2. Two SSDs cannot fix a 179 ms head or
CPU-resident graph. They may help only the remaining exposed storage path.

After R01–R05 show the need, verify both file paths belong to distinct physical
devices, measure each alone, then concurrent service with the same trace.
Do not assume bandwidth adds; controller/OS paths may contend.

Use ordinary files and derived expert packs/replicas. Preserve original model
files and existing applications. Sharding may place layers/experts across
devices; replication may balance outstanding reads. The scheduler must retain
the same model/role mapping and bounded queue ownership. Record placement and
hashes in the run manifest.

**Acceptance:** simultaneous physical-source activity and lower exposed wait
under the same logical route stream. A synthetic combined read result alone
does not establish inference speedup.

## 7. Proposed optimized execution flow

This is an implementation sketch, not current behavior. A single-queue
implementation can be correct initially; multiple queues are useful only when
the driver/hardware overlap is measured.

```text
request admission
  -> choose exact/full-route or explicitly approximate policy
  -> admit phase memory, choose prefill schedule
  -> prepare embedding/PLE row reads
  -> GPU layer-major prefill, grouped experts, causal QSA/GDN state
  -> collect accepted target hidden taps if DFlash2 is enabled
  -> last-position target head only
  -> release/loan prefill scratch after completion

decode / verify block
  -> propose block if a drafter is enabled and profitable
  -> target GPU HC + QSA/GDN + router
  -> transfer small expert demand metadata if CPU I/O scheduler needs it
  -> cache hits start GPU expert work
  -> cold reads complete into protected mapped slots
  -> ready groups join GPU expert work without waiting for sorted IDs
  -> device weighted MoE reduction + residual update
  -> advance remaining layers; collect target taps
  -> batched target head / sampling
  -> verify, commit accepted prefix, truncate rejected state
  -> release expert references only after device completion
  -> emit text with real timestamps and complete counters
```

Avoid global device-idle calls in the steady-state loop. Avoid CPU reads of
device arrays solely for finite-value assertions in production hot paths;
retain validation kernels/checks in diagnostic mode. Never remove checks that
enforce shape, bounds or ownership merely to hide a slow operation.

## 8. Implementation order and concrete deliverables

Implement in reviewable stages. Do not combine all changes before measuring;
otherwise an apparent win cannot be attributed and a regression is hard to
isolate.

| Stage | Work | Required deliverable / exit gate |
| --- | --- | --- |
| A | R01/R02 and evidence corrections | Native phase profile, honest route/read counters, exact fixture/config identity |
| B | R03/R04/R05, full-route mode | Dense inventory, admitted cache sweep, contiguous source and overlap timeline |
| C | R06/R07/R08 | Asynchronous device views, grouped MoE, fast head/expert kernels, numerical receipts |
| D | R09/R10/R15 | Authoritative device state, compressed-KV candidate, GDN path and live memory ledger |
| E | R11 | Large-batch layer-major prefill, visible fallback, 2K/8K/fitting-32K timings |
| F | R12/R13 | Independently measured DFlash2 and MTP; correct state ownership and useful net speculation |
| G | R14 | Linux-compatible approximate preset, off-mode parity and held-out quality report |
| H | R16/R17 and combined qualification | Worker/settings sweep, frozen candidate, three 1,000-output results and soak |
| Later | R18 | Dual-SSD inference comparison only if exposed storage still dominates |

Stages can overlap in local implementation, but console experiments must be
serialized and owned by one agent. Do not replace the running title under
another qualification. Preserve the current title/config as a rollback point.

The nearest useful performance milestones are:

1. Explain and remove the dominant native waste at full routing, with
   speculation off for the first comparison.
2. Reproduce the saved Linux **full-top10** configuration as closely as possible
   (including DFlash2/K8V4), targeting its **18.2 decode / 211.3 prefill**
   fixture result. This is a reference goal, not a guaranteed native rate.
3. Reproduce the explicitly approximate code preset around **40 t/s** with its
   quality label and matching fixture. Reproduce prose separately around its
   saved **28.4**, rather than declaring 40 universal.
4. Validate sampled/thinking application behavior and long active contexts
   independently. A 40 t/s greedy code fixture does not finish that work.

The user's earlier **30 decode / 350 prefill** target is not demonstrated by
this native build. The matched IQ2 Linux prefill evidence here reaches about
211 at 2K and 280 at 32K in a different preset. Treat 350 as an additional
optimization goal, not an already-proved consequence of Linux parity.

## 9. Test and benchmark protocol

### 9.1 Correctness gates before long runs

Use the current maintained native host suites and the specific regression
cases affected by each change. Host ASan/UBSan and cross-build are useful
before a console deployment; they are not console throughput measurements.

Add focused tests where the new architecture introduces real risk:

- asynchronous buffers survive until completion and cannot be evicted early;
- failed reads, duplicate loads, backpressure and cancellation preserve counts;
- device residuals cover every HC stream and arbitrary supported token rows;
- quant formats, fused-role strides, odd output tails and codebooks agree with
  independent references;
- QSA causal/index/block behavior and GDN/PLE recurrent state agree after
  prefill, decode, partial rejection, full rejection, full acceptance and reset;
- MTP accepted bridges are confirmed at the correct target positions;
- DFlash2 taps/rings and target verification preserve the committed prefix;
- approximation-off leaves target routing unchanged;
- cache/state restore followed by another request behaves like a fresh run.

Do not accept “finite logits” or plausible text as numerical verification.
For optimizations preserving arithmetic order, require matching results where
possible. For changed precision/order, publish maximum error, relative error,
argmax divergence, prompt-level token divergence and held-out quality effects.

### 9.2 Short diagnostic screens

After the existing console job finishes and the console is assigned to this
work, use bounded short profiles to identify regressions before expensive
qualifications. A small synthetic resident-kernel run is useful for kernel
tuning, but must not be reported as model t/s.

Screen one factor at a time: expert capacity, reader depth, ready-group
consumption, GPU stage preset, head kernel, device graph, prefill tile and
drafter policy. Keep raw receipts even when slower. A useful combined preset
must be retested: individual wins do not multiply automatically.

### 9.3 Primary decode qualification

For each finalist:

1. Use the **same complete serialized input/token IDs**, chat template and
   thinking policy as the Linux fixture. Check special tokens too. A text
   hash is insufficient when templates differ.
2. Use **2,048 actual prompt tokens** and **1,000 actual emitted tokens**.
   Set a sufficient context capacity for prompt plus generation.
3. Use a fresh sequence with prefix reuse disabled. Record whether the expert
   cache/filesystem state is cold or warm. Reusing learned expert residency is
   a separate condition from reusing prompt computation.
4. Run at least **three** comparable repeats. Keep sampling seed and all
   effective policies, including route approximation, fixed.
5. Record TTFT, fresh prefill rate, decode wall, whole request wall, emitted
   token times, first/last token definitions and prompt/output counts.
6. Record bytes, reads, submits, CPU time and memory **as per-phase deltas**.
   Keep final IDs/text, answer hash, stop reason and any forced-EOS behavior.
7. Report each run, mean/median and worst rolling window. Mark an early EOS or
   truncated failed run as incomplete for the 1,000-token speed gate.

The existing native rate excludes the first emitted token, using `(N-1)`
intervals. Linux's saved `predicted_n/predicted_ms` convention is not necessarily
identical. Report both engine rate and a normalized rate from raw emission
times; document denominator differences. At 1,000 tokens this is small, but
on the 8/33-token quick probes it matters more.

Forced 1,000 outputs provide a timing fixture. They do not prove answer quality
when EOS would have occurred earlier. Keep a separate natural-EOS quality run.

The current `qualify_native.py` checks a **minimum** prompt length, not exact
2,048 equality, and does not expose every future route/draft control. Extend
the harness for exact-count/matched-policy qualification rather than assuming
its current defaults reproduce Linux.

### 9.4 Prefill and context scaling

Measure **fresh**, uncached prefill at 2K and 8K; then a fitting long-prompt
case within the user's **32K maximum test scope**. A 32K input plus 1,000
outputs does not fit a 32K sequence capacity. Either reserve output headroom
by using a shorter input or explicitly admit a larger capacity while keeping
the actual input at or below 32K. State the choice.

Do not prefill to 128K. Capacity admission can be tested without filling that
capacity, but it must be labelled as capacity only. Avoid an accidental 128K
run through a harness default.

Record selected superchunk/tile, grouped-expert counts, prefill staging bytes,
cache changes and fallback reasons. Run decode after each prefill to verify
the phase transition and shared scratch release. Then run another short
request to detect leaked memory or stale state.

### 9.5 Required comparison matrix

| Mode | Routes | KV | Drafter | Purpose |
| --- | --- | --- | --- | --- |
| Current native reference | Full top10 | FP32 | Off | Same-day native baseline |
| Native execution optimizations | Full top10 | FP32 | Off | Isolate execution changes |
| Native compressed state | Full top10 | K8V4 candidate | Off | Isolate memory/precision trade |
| Native full-route DFlash2 | Full top10 | Matched Linux choice | DFlash2 | Compare with saved Linux 18.2 fixture |
| Native MTP candidate | Full top10 | Declared | MTP | Independent net-benefit check |
| Native fast policy | Tail5/cap20/rank fold | Matched Linux choice | DFlash2 | Compare with saved Linux 39.9 code result |
| Sampled/thinking application | Explicit policy | Declared | Correct/labelled sampled policy | Real user-facing quality and phase speeds |

Keep CPU/GPU clocks, thermal state, filesystem/device placement, driver build
and background workload in the receipt where observable. An unobserved field
must say so; never invent equal clocks to make the comparison look controlled.

## 10. Definition of done

The implementation is not complete merely because the title launches, a host
suite passes, an MTP pack loads, an API streams, or a short answer looks right.

For the performance-parity task, require all of the following:

- A reproducible native build/config/pack manifest tied to the deployed title.
- Correct full graph and state-transition evidence after every major port.
- A truthful memory/residency report and explained phase profile.
- Separate full-route and approximate policies with visible quality labels.
- Three matched 2K/1,000 results for the selected decode target, including
  rolling stability and no hidden prompt reuse.
- Fresh prefill results with the selected decode cache still admitted, plus
  successful transition to decode and the next request.
- Held-out code/prose/JSON/tool/thinking quality checks appropriate to the
  selected precision/route policy.
- Explicit remaining gaps if a driver/kernel/storage limit prevents parity.

**Comparable speed is the engineering acceptance goal. It is not proven in
advance by having the same GPU or using Vulkan.** The current source leaves
substantial, identifiable optimization work, and the measurements above show
why another round of API/cache-correctness fixes alone cannot make a 1 t/s
implementation behave like the tuned Linux engine.

## 11. Handover to the implementing agent

Start with this file, the new evidence directory, the current console receipts
and the actual current source. Older status files contain stale “not deployed”
and “MTP unmeasured” paragraphs below newer completion sections. Prefer a
timestamped raw receipt and current source over an old checklist label.

The first concrete output should be a native profile and corrected route/read
accounting, followed by a dense inventory and admitted expert-memory plan.
Prioritize the measured head/kernel cost and repeated weight-read path along
with GPU scheduling. Preserve all working correctness fixes while replacing
their reference execution contracts with an asynchronous fast path.

Do not stop at marking requirements implemented. Close each with the source
change, its test, the deployed build identity and its native before/after
receipt. If a change is only built/tested on the host, say so. Keep failed
experiments and rejected configurations in the handover.
