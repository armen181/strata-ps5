# Missing Strata functionality in the native PS5 port

Implementation specification for the coding agent. Prepared **9 November 2026**
from `<original-checkout>`. Scope: the native PS5 OS application and its
Vulkan inference engine in `ps5-native/`.

Read [instraction.md](instraction.md) for the original review and saved failure
reproductions. This document extends that review into an implementation plan.
The working tree is being changed by another agent. Several original defects
already have repairs in source. **Source present does not mean built, deployed,
numerically validated or benchmarked.** Reconcile this inventory with the latest
files and receipts before changing anything.

Unprefixed native source paths refer to `ps5-native/`. Linux reference paths
explicitly listed under section 16 refer to the workspace root.

## 1. Objective and constraints

Build a correct, reproducible native Strata engine with the execution features
needed to make a fair performance comparison with the Linux/HIP engine. The
user's targets are sustained **30 generated tokens/s and 350 prompt tokens/s**;
20/250 are intermediate milestones. These are requirements to investigate and
measure, not predictions that this driver/model combination can meet them.

Use the existing **ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO IQ2_XS** model:

- Architecture `qwen4exp`; 48 layers, 36 GDN and 12 QSA.
- Vocabulary 248,320; original routing selects 10 of 512 experts per layer.
- Two GGUF shards total **68,026,093,024 bytes**.
- The last reviewed native title used `/data/strata/models/qwen38-iq2-xs/`.
- The original downloaded copy is under
  `/mnt/ext1/strata-native/models/qwen38-iq2-xs/`.
- The filename is a pack label. Expert gate/up formats are IQ2_XXS, IQ2_S and
  IQ1_M; down experts use Q2_0. The output head uses IQ4_XS. Do not optimize
  only literal GGML IQ2_XS/type 17 and assume that covers this pack.

Keep all changes under `ps5-native/`. Read root engine files as references;
another agent owns Linux/root modifications. Preserve existing model files and
the working application. Do not change firmware, storage layout or boot setup.
**Never overwrite `PPSA99000`, which belongs to ProsperoStore.** Strata's working
title identity is `PPSA99584`. Keep API access without a token as requested.

This document's preparation requires no console changes. The implementing
agent must establish console ownership before its next deployment or benchmark;
do not interrupt another agent's active request. Build and check changes on
the host before using the console. Ordinary implementation choices do not need
another permission round when they fall within the user's existing scope.

Do not run a 128K prefill. Use short correctness probes first, then 2K–32K
prompt workloads and **1,000 actual output tokens** for performance qualification.
For a 32,768-token total capacity, leave room for the requested outputs.

## 2. Define the Linux comparison correctly

The saved Linux records distinguish several workloads and execution policies:

| Recorded Linux/HIP IQ2_XS workload | Decode | Prefill | Interpretation |
| --- | ---: | ---: | --- |
| 2K code, Tune5 full top-10 control, 1,000 outputs | 18.2 t/s | 211.3 t/s | Starting control for original routing |
| 2K code, tuned configuration, 1,000 outputs | about 39.7–40 t/s | about 204–217 t/s | Includes lossy routing and speculative work |
| Separate prefill preset, 32K prompt | 30.9 t/s | 280.1 t/s | 605 outputs/EOS; not a 1,000-output qualification |
| App workload, 128K allocated capacity, 8K prompt, 2,295 outputs | 33.90 t/s overall | 259.1 t/s | Thinking/sampling; a different test shape |

Sources: IQ2 handover (`../ps5/QWEN38_IQ2_XS_HANDOVER_2026-11-07.md`),
[tuning journal](../docs/background/QWEN38_IQ2_XS_TUNE1_2026-11-07.md), and
app workload validation (`../ps5/QWEN38_IQ2_XS_APP128_2026-11-08.md`).
These are saved prior measurements; they were not rerun while preparing this
specification. Preserve their caveats and quality limitations.

The tuned Linux tail/cap routing is **lossy**. Speculative decoding can preserve
the chosen target distribution when verification is implemented correctly, but
it cannot make an approximate target equivalent to original full top-10 math.
Do not describe the 40 t/s row as an equivalent full-model backend comparison.

Implement and report separate policies:

1. **Original routing, reference precision:** all required layers, original
   top-10, current validated FP32 state. This establishes correctness.
2. **Original routing with execution optimizations:** caching, batching,
   scheduling and verified speculation. State any precision changes separately.
3. **Optional approximate policy:** tail skipping/caps or other math changes,
   only after original routing is correct. Report accuracy and speed separately.

Match model hashes, prompt/token IDs, sampling, state precision, context
allocation, draft assets and routing policy when comparing backends. Do not
infer a Linux-versus-native speed ratio from unmatched configurations.

## 3. Inventory at preparation time

The following was observed in source. This is **static inspection**, not a new
test pass or proof that the running title contains the changes.

| Component | Present now | Remaining work |
| --- | --- | --- |
| Chat renderer | `src/chat.cpp`, thinking suffix and reasoning controls | Broader exact template/history parity; feature boundaries |
| Tokenizer | Unicode ranges and revised branch-order splitting | Rebuild/recheck saved failures; pin Unicode oracle/version |
| Sampler | Retained top-k mass before top-p | Regression assertions, request-local RNG and policy parity |
| Trunk/head separation | `evaluate_trunk`, `evaluate_last_logits` | State/logit validity and failure guarantees |
| Layer-major windows | Session propagates 1..32 to sublayers | Real sequential equivalence and boundary tests; tuning |
| Split output head | Two `DenseCompute` segments | Ensure actual residency; global memory admission |
| Timing | Request phase fields and `VulkanStats` | Per-layer/tensor attribution, tails, complete failure paths |
| HTTP | Concurrent handlers, option parsing/rejection, disconnect polling | Owned worker lifetimes, explicit queue, SSE and stop support |
| Build wrapper | `app/strata/build_engine.sh` | Clean build verification, complete dependency/source manifest |
| Dense weights | Small local buffers resident | Global placement, shared storage and predictable allocations |
| Routed experts | Bounded staging with I/O workers | Persistent cache, miss coalescing and lifetime tracking |
| Vulkan operators | Quant rows, GDN, norms and elementwise | Multi-operation command batches and GPU tensor chaining |
| QSA | GPU projections, CPU state/selection/attention | GPU attention/state; optional bounded compressed KV |
| PLE | Bounded table gather, CPU state | Small row cache, profiling and GPU-side state where useful |
| Speculation | Not integrated into this native session | Complete state checkpoint/restore and verified proposals |

Do not redo existing source work blindly. For each item, record one of:
`absent`, `implemented`, `host-validated`, `native-validated`, `benchmarked`.
Attach a receipt to every status above `implemented`.

## 4. Dependency order and completion gates

| Gate | Deliverable | May proceed when |
| --- | --- | --- |
| G0 | Reproducible current build, corrected baseline | Source identity and correctness checks are recorded |
| G1 | Actionable profiler and sequence-state rules | Each phase and major cost has counters; failures cannot reuse corrupt state |
| G2 | Global memory plan and real dense/head residency | Allocations fit measured title budget; resident tensors have zero steady-state reads |
| G3 | Persistent expert cache and bounded I/O scheduler | Cache/no-cache parity and deterministic replay pass |
| G4 | Batched GPU commands and GPU tensor views | Dependencies, ownership and failure tests pass |
| G5 | Validated prefill windows and batched matrix kernels | Sequential equivalence and useful measured speedup |
| G6 | GPU QSA and other measured CPU bottlenecks | CPU/GPU reference comparison passes at history boundaries |
| G7 | Correct state rollback and optional speculation | Rejected drafts cannot change committed state/output |
| G8 | Fair sustained qualification and handover | Same-workload records include 1,000 real outputs and stability evidence |

Service responsiveness and documentation can progress alongside these gates.
Do not implement speculation on top of unresolved recurrent-state corruption.
Do not tune driver environment variables before measuring application costs.

## 5. G0: finish build and correctness verification

### 5.1 Build ownership and manifest

Use `app/strata/build_engine.sh` as the engine entry point. Keep `build.sh`
explicitly identified as the UI preview path. Preserve the kit/RADV link recipe,
runtime modules, GL/EGL split and bounded-reader ABI that already work.

Extend the manifest to include:

- All native engine source/header hashes, shaders, generated Unicode tables,
  generated shader/reader headers, build scripts and CMake configuration.
- Kit archive/hash/revision, all applied workspace patches, Vulkan headers,
  Mesa/RADV and PS5_Vulkan revisions and archive hashes.
- Payload SDK revision and relevant tool/platform-library hashes, OpenGL SDK
  manifest, compiler versions, target flags, link recipe and linked modules.
- Model identity and context/execution policy in the runtime receipt. Keep
  model identity separate from the application build identity.
- eboot and runtime module hashes, build directory, build label and timestamp.

The wrapper currently hashes a subset of app files and engine archives; that
does not identify every source input. A dependency override must either match
the declared pin or create a clearly distinct manifest. Never label a changed
driver archive as the old pinned build.

Build once in a fresh local cache with no `/tmp/opencode` dependency. Rebuild
after a shader and an engine source edit in a disposable copy and verify that
the expected artifacts change. Do not mutate live sources merely to test
incremental rebuilding. A build command must not deploy automatically.

### 5.2 Correct the session equivalence test

`tests/test_session.cpp` now constructs a sequential session, but the inspected
test does not compare against `sequential.logits()`. It compares the original
four-token/window-4 result against other window capacities, all using the same
four-token input. That misses the primary reference and does not exercise
actual windows of 8, 16 or 32 tokens. Its error text overstates the comparison.

Implement this test properly:

1. Use varied, nondegenerate fixture tensors and routes, not only constant
   projections that hide ordering/transposition errors.
2. Feed a sequence longer than the largest window, such as 73 tokens.
3. Produce a window-1 reference and copy its expected logits before any buffer
   can be overwritten. Compare each candidate against that reference.
4. Exercise sizes 1/4/8/16/32 and irregular partitions such as 3/7/1/19/rest.
5. Compare final logits, selected intermediate positions and recurrent state.
   Include QSA block completion, partial blocks, sparse top-k thresholds, PLE
   history/EOS and GDN convolution wrap boundaries.
6. Check one-shot prefill versus trunk-only chunks plus one final head. Assert
   head-evaluation counts, actual windows processed and final position.
7. Use tolerances justified by the arithmetic path. Record max absolute/scaled
   errors and route/top-k differences; do not loosen a tolerance to hide bugs.

A separate independent full-graph reference is still needed. Sequential and
batched paths can share the same wrong operator. Preserve the existing CPU
layer references and add a tiny independent graph oracle plus a bounded
real-model fixed-ID comparison against a compatible implementation.

### 5.3 Recheck repaired text behavior

Rebuild before reusing the original review probes; their old executables link
the old implementation. Preserve original evidence files as historical records.
Write new receipts in a new dated/result directory rather than overwriting them.

Acceptance includes exact token IDs for the original 175-case corpus, expanded
multiline code/Unicode cases, and exact template rendering for the supported
text subset. Test assistant history with existing `<think>` sections and the
stored template's treatment of them. Pin the Unicode category version and
generated-table recipe to the tokenizer oracle; `\s` must match the same regex
semantics as well as `L`, `M` and `N` categories.

Check top-k-then-top-p against a small independent distribution. Handle greedy
ties deterministically. Give each request its own RNG when seeded; preserve
distinct valid seed values rather than accidentally mapping multiple seeds to
one state. Define behavior for an unseeded request following a seeded one.
Do not silently advertise unsupported tool calls, multimodal content or APIs.

## 6. G1: define sequence state and failures before optimizing

Add an explicit session state contract. Suggested names are illustrative;
equivalent interfaces are acceptable:

```cpp
struct SequenceStatus {
    uint64_t epoch;
    uint32_t position;       // number of committed, evaluated input tokens
    bool valid;
    bool last_hidden_valid;
    bool logits_valid;
};

void reset_sequence();
void advance_trunk(TokenSpan, OutputSelection);
LogitsView project_selected_positions();
SequenceStatus sequence_status() const;
```

`OutputSelection` must distinguish no logits, last position, and selected/all
verification positions. A later speculative verifier needs more than the last
row. Do not force ordinary prefill to calculate every vocabulary row merely
because a verification API exists.

Required behavior:

- Validate token IDs, shapes, context, configuration and cumulative position
  before changing state. Keep window capacity separate from max output tokens.
- A successful trunk call advances all layers by the same number of tokens.
  New trunk work invalidates older logits; `logits()` must not expose stale
  data as the next-token distribution.
- Any partial-layer failure marks the whole sequence invalid. Require reset or
  a verified checkpoint restore before reuse. Subsequence state cannot be
  repaired by resetting only the layer that threw.
- `evaluate_last_logits()` requires a valid final hidden position. A failure
  while projecting immutable head weights need not imply recurrent corruption,
  but must invalidate the incomplete logits and handle GPU/device failure.
- Cancellation stops at a safe boundary. Document whether partial request state
  is discarded; ordinary uncached requests should reset before the next one.
- Device loss/timeout poisons all affected in-flight resources. Do not release
  mapped memory merely because an exception escaped while GPU access continues.
- `reset()` restores logical counters/history and invalidates old views. Shared
  immutable weight caches remain usable when their device/model identity does.

Tests: injected read failure, failed output projection, cancellation between
windows, failure at several layer positions, reset/retry, and stale-logit use.
Use failure injection on host fixtures, never deliberate console GPU faults.

## 7. G1: make profiling explain wall time

Existing `VulkanStats` and aggregate model-read bytes are useful beginnings.
Extend them instead of adding another unrelated timing system.

### 7.1 Common request record

Assign a request ID and record monotonic timestamps for accepted, enqueued,
generation-start, encode-start/end, prefill-start/end, first output, each later
output, EOS/stop/cancel, final serialization and response completion.

Record prompt token count, actual outputs, evaluated target tokens, head rows,
head invocations, draft tokens and accepted drafts separately. Avoid describing
draft or rejected tokens as generated output. On every exit path, including
prefill cancellation and validation failure, produce a complete terminal event.

Use `(N-1)/(tN-t1)` for isolated decode when N>1. Represent undefined rates
for zero/one output explicitly. Also report end-to-end output rate, with that
different denominator labeled. Measure actual emitted-token interval p50/p95/p99
and minimum/median throughput over fixed output windows.

### 7.2 Operator and storage attribution

For each tensor/layer/operator category collect:

- Count, token/window shape, quant type and bytes of inputs/outputs.
- Requested read bytes, completed logical bytes, read calls and read duration.
- Demand versus prediction reads; queue wait and readiness delay.
- Cache hit/miss/eviction/coalesced-miss counts and bytes.
- Command-recording, submission and fence-wait CPU durations.
- GPU timestamp duration when supported and calibrated; otherwise label it
  unavailable. CPU fence-wait duration is not the same as GPU execution time.
- Host activation copies, flushes and invalidates, with bytes and time.
- CPU HC, QSA selection/attention, PLE, router and sampler durations.
- Allocation counts/high-water bytes, staging pins and descriptor pressure.

Worker times overlap compute, so their sum can exceed request wall time. Show
exclusive wall-time intervals or a timeline when attributing the critical path.
Do not call logical `pread` bytes physical SSD traffic without a measured device
counter. Keep existing source/layout verification outside the steady-state read
counter, or label load-time work separately.

Use summary mode by default and bounded trace mode for diagnostics. No per-row
`printf`, file open/close or JSON allocation inside a hot shader-dispatch loop.
Measure profiler overhead with identical workloads before trusting tiny gains.

### 7.3 CPU utilization

Report process/thread CPU time and elapsed wall time. Express how many fully
busy cores that represents, then optionally divide by available cores. A single
busy core on a many-thread CPU can appear as a low overall percentage. Separate
I/O wait, idle worker time, CPU computation and GPU waits before adding threads.
Pin or reprioritize threads only after measured contention, preserving UI work.

**Acceptance:** one short native request yields a report that identifies the
largest measured costs and shows whether dense reads, expert reads, GPU compute,
submissions or CPU QSA dominate. No throughput target is a substitute for this.

## 8. G2: one global memory planner

Create a planner before constructing hundreds of independent `DenseCompute`
instances. Each object currently decides residency from the same local budget;
increasing that budget globally can multiply allocations unexpectedly.

### 8.1 Capacity discovery and accounting

Query real device/storage-buffer limits and native allocation availability.
Use one physical-memory accounting model: CPU-visible mapped GPU buffers are
not an additional independent VRAM bank. Count separate CPU copies when they
really allocate separate memory. Keep a configurable reserve for the UI,
RADV/runtime and transient allocations.

Budget these categories explicitly:

```text
runtime + UI reserve
model metadata + constants + tokenizer
GDN state + convolution history
QSA KV + pooled/index state + sparse attention scratch
PLE history + sparse-row cache
activation arenas + head/logit scratch
resident dense/head weights
persistent expert weights
I/O staging + command/descriptor resources
checkpoint/draft state, only when enabled
allocator alignment/fragmentation allowance
```

FP32 QSA K/V alone for this geometry is:

```text
12 layers * context * 2 (K and V) * 2 KV heads * 256 dimensions * 4 bytes
32,768 context: 1,610,612,736 bytes = 1.5 GiB
131,072 context: 6,442,450,944 bytes = 6 GiB
```

Those figures exclude all QSA index/scratch and other model state. This is why
raising a context field cannot be treated as free. Qualify up to 32K now;
128K admission can be planned without performing a 128K prefill.

Plan allocations and fail before model construction when impossible. Show a
category breakdown and the limiting budget. Do not bypass guards to complete
a test. Distinguish logical configured context from actual prompt length.

### 8.2 Real output-head residency

The head is **337,715,200 bytes**. The new session splits it into two segments
and comments that they stay resident. However, the inspected code passes the
same `config.matrix_budget` into both. Its default is 8 MiB; a roughly 169 MB
segment will still stream under that budget. At inspection the title sets
`max_tokens=32` but does not override this matrix budget.

Splitting the head solves per-buffer sizing; it does not by itself make the
head resident. The implementation must:

1. Allocate a dedicated total head reservation from the global plan.
2. Split into whole-row immutable segments within actual device limits.
3. Construct resident segment storage independent of a generic tile budget.
4. Load each segment once and expose residency/bytes in startup diagnostics.
5. Keep a bounded streaming fallback when global admission refuses residency.
6. Verify every vocabulary row is projected exactly once and assembled in order.

**Acceptance:** after startup, repeated head evaluations perform zero model
reads in resident mode; resident and tiled modes produce matching logits.
Also test small fixtures, odd row counts and rows crossing segment boundaries.
Do not accept a comment, split count or buffer size as evidence of residency.

### 8.3 Dense weights and allocation reuse

Choose resident dense tensors by measured repeated-read/dispatch cost per byte
and reuse, not only by a global size threshold. Retain larger immutable tensors
as multiple resident segments where appropriate. Share quant grids per device
and use shape/lifetime-aware scratch arenas. Reuse Vulkan memory allocations
with valid alignment and binding offsets; avoid one native allocation per tiny
projection when a bounded arena is practical.

The planner must trade dense residency against expert-cache capacity and context
state. Record the selected plan, bytes and expected fallback paths. Compare
several plans with the same prompt/routing; do not maximize cache size blindly.

## 9. G3: persistent expert cache

Extend the current `ExpertStream`/`ExpertLease` design or introduce a shared
weight-storage layer. Current staging slots recycle memory after use and reread
gate/up/down on a later request; that is not persistent expert caching.

### 9.1 Identity, entry and ownership

Use a key containing model/layout identity, layer, expert, encoding variant and
device identity when device storage is involved. Model identity must survive
path changes but detect different shards/quantizations. A per-model cache can
hold this identity once rather than repeating a long hash in every key.

An entry owns all three roles with checked aligned offsets, readiness state,
byte size, reference/pin count, error status and replacement metadata. Suggested
state flow:

```text
absent -> reserved/reading -> ready -> pinned for GPU work -> ready
                           -> failed -> released/retryable
ready with zero pins -> evicted
```

Coalesce concurrent misses for the same key into one read and shared completion.
Never publish a partly filled entry as ready. Failed jobs release reservations
and notify every waiter. Stop/shutdown wakes blocked clients and joins readers.

The present `ExpertCompute::evaluate` validates that a lease points into its
fixed staging slot. Refactor that assumption to accept a checked immutable
weight view plus lifetime owner; otherwise a cache implementation may still
copy every hit back into the staging buffer. Avoid that hidden extra copy.

GPU pins begin before command submission and end only after its completion,
even if the CPU-side lease goes out of scope. An in-flight entry cannot be
evicted or overwritten. Sequence reset does not invalidate immutable weights;
model/device replacement does.

### 9.2 Replacement and demand priority

Start with a deterministic bounded LRU or segmented-LRU cache, using true byte
sizes. Add hot/pinned sets only after route traces show their value. Count
capacity and reserved/in-flight bytes, not just completed entries. Provide
transient uncached staging when admission is unavailable so the scheduler cannot
deadlock waiting for entries pinned by its own batch.

Demand reads always take precedence over speculative prefetch. Evict only
unreferenced entries. If all candidates are pinned, apply backpressure; do not
exceed the memory plan. Document whether failed/cancelled reads are cached.
Preserve original router selections and expert-weight accumulation order.

### 9.3 Required tests and counters

- Two requests for one key perform one read; different layers/quantizations do
  not alias. Distinct models with the same pathname do not reuse old weights.
- Repeated hits perform zero additional source reads and no weight upload when
  mapped resident buffers permit direct use.
- Tiny capacity, all-pinned capacity, read errors, cancellation and shutdown
  finish without leaked reservations, stale futures or blocked worker slots.
- Cached/no-cache mode produces the same routed outputs and logits.
- A deterministic trace replay checks eviction choices, byte accounting,
  coalescing and ownership without a full model benchmark.

Record requested/read/cache-hit bytes and exposed demand latency. Claim a
speedup only when native same-workload wall time improves, not solely hit rate.

## 10. G3: bounded I/O scheduling and predictive prefetch

Reuse `ReadSource` and the existing overlap between initial expert reads and
shared-expert compute. The goal is to extend overlap, not describe it as absent.

Use bounded queues by priority, explicit admission bytes and cancellation tokens.
Keep demand, prefill reuse and optional prediction work distinguishable. Preserve
file-span checks and complete-read semantics for short reads/interruption.

For a prefill window, group selected tokens by expert and read each unique
expert once. For decode, start with same-layer demand prefetch. A later-layer
predictor may use previous route histories or measured correlations, but actual
router outputs always determine computation. An incorrect prediction only wastes
bounded I/O/cache space; it must never select or skip an expert.

Try a small worker/depth matrix, for example workers 1/2/4/8 and bounded slot
depths compatible with the plan. Record demand wait, read latency, useful/wasted
prefetch bytes, cache pollution and compute overlap. These are experiment
values, not recommended defaults. Avoid reading many megabytes ahead merely
because aggregate CPU utilization is low.

Consider scheduling ready experts before slower outstanding reads to reduce
head-of-line waiting, while storing contributions by original routing rank and
reducing in the reference order. Do not accidentally make ready order become
floating-point accumulation order.

Native file I/O already overlaps GPU work on the CPU; the current driver does
not need independent GPU transfer queues for that overlap. Direct I/O support,
alignment and benefit must be checked on the actual native filesystem. Keep a
buffered fallback; do not copy Linux `O_DIRECT` assumptions into this title.

## 11. G4: command batching with explicit resource lifetimes

The current `VulkanCompute::dispatch()` records one operator, submits it and
waits. Four routed-expert dispatches times 10 experts times 48 layers means
1,920 submit/wait pairs per model token before other operators in that path.
This is a static count; the profiler must quantify its native cost.

### 11.1 Introduce a device tensor/view API

Current executors return host `const float*` and copy between mapped buffers.
Keep that synchronous API as a reference/debug adapter, but introduce device
views for chaining:

```cpp
struct DeviceView {
    SharedBuffer owner;
    size_t offset_bytes, size_bytes;
    Shape shape;
    ScalarType type;
};

Batch begin_batch();
void record(Batch&, Operator, Bindings, Params);
Completion submit(Batch&&);
void wait(Completion&);
HostReadView readback(DeviceView, Completion&);
```

These are proposed interfaces, not names already available in the project.
Every view needs checked ranges, shape/stride and a lifetime owner. Scratch
reuse must follow completion rather than the caller's stack scope.

### 11.2 Preserve Vulkan correctness

- Each recorded operation retains its correct descriptor bindings until GPU
  execution finishes. Do not update one shared descriptor set repeatedly and
  expect earlier recorded dispatches to retain old contents.
- Record compute write/read and write/write barriers for real dependencies.
  Flush host writes and invalidate host reads on noncoherent memory with valid
  aligned ranges. A fence replaces neither memory dependency nor visibility.
- Keep command/descriptor pools and streamed tiles alive while in flight.
  Recycle only after the corresponding completion signal.
- Query limits and supported features. Start with ordinary command buffers and
  fences; require timeline semaphores or subgroup controls only if available.
- Treat timeout/device failure consistently with session invalidation. Do not
  reuse a failed command buffer or weight slot speculatively.
- Keep all device recording/submission ownership on the engine thread unless
  an explicit synchronization design is implemented. Concurrent HTTP handlers
  must not call Vulkan concurrently through this object.

### 11.3 First batches to implement

1. One expert: gate and up projections → activation → down projection in one
   recorded batch, with waits only when the host actually consumes the output.
2. Several selected experts with distinct bindings/output slices → deterministic
   weighted combination; share inputs and avoid round-trip host copies.
3. A GDN projection/recurrence/output chain and adjacent norm/HC operators when
   their GPU equivalents exist.
4. Streamed dense tiles with two or more bounded staging regions only if that
   overlaps reads with compute without overwriting in-flight weights.

Measure submitted batches, dispatches, waits and copies separately. Dispatch
count may stay the same while submits/waits fall. Do not claim that removing
fences alone implements asynchronous execution.

**Acceptance:** reference/batched parity, lifetime/aliasing tests, legal fallback
on minimal supported device features, and a substantial observed reduction in
submit/wait overhead without native hangs or resource growth.

### 11.4 Reuse validated execution plans

The Linux engine's graph/launch optimizations are another feature to reproduce
in behavior, rather than trying to call HIP graph APIs from native PS5. After
command batching works, cache reusable pipeline/descriptor layouts, scratch
assignments and command sequences for common shapes.

A plan key must include device/model epoch, operator and quant formats, window
shape, buffer-layout identity and relevant execution policy. Changing head
segments, precision or memory placement invalidates affected plans. A decode
window and a multi-position verification window are different plans.

Use stable buffer bindings and bounded parameter buffers when they permit legal
command-buffer replay. Parameters read by in-flight work need their own owned
slots; changing a host parameter array cannot alter an earlier batch. Ordinary
recorded push constants are captured in the command stream and do not change
because their original CPU struct changed. Do not rewrite descriptors used by
pending work to substitute another expert.

Dynamic routes may initially require rerecording a small expert batch while
reusing the surrounding plan. Only introduce shader indirection or indirect
dispatch for route tables when it improves the measured path and preserves
checked buffer limits. Keep an uncached recording fallback and compare its
output, CPU recording time, submissions and memory with cached plans.

## 12. G5: complete and tune real prefill batching

The session now gathers windows and processes layers across them. Preserve that
work and verify it using section 5.2. Do not replace it with token-major loops
to simplify a new cache implementation.

Required execution order for a window:

```text
gather embeddings for positions p..p+W-1
initialize each token's HC residual streams
for each layer:
    PLE if present, with chronological token/hash/convolution state
    HC attention read/mix
    GDN or QSA, respecting chronological/causal dependencies
    HC attention write
    HC FFN read/mix
    router -> group window members by expert
    shared expert + routed expert groups -> deterministic combine
    HC FFN write
project only the requested final/verification positions
```

Recurrent state advances chronologically **within each layer**. Layer-major
execution across a causal window is valid only when the sublayer never uses a
future token's state. QSA sparse selection cannot inspect pooled future blocks;
PLE missing predecessors/EOS rules must match sequential execution exactly.

Retain windows 1/4/8/16/32 initially. Pick sizes by measured throughput and memory
at 2K/8K/32K, not by assuming 32 always wins. With 512 experts, a larger window
can select many unique experts and expand scratch/I/O. Report unique experts,
members per expert, read bytes per prompt token and dispatch costs.

If windows larger than 32 are useful, implement a separate outer prefill grouping
window and bounded inner kernel tiles. Update all geometry guards, scratch
accounting, recurrence and failure tests before lifting limits. Do not just
change `count<=32` checks or copy Linux's 768-token value into this backend.

### 12.1 Add weight-reusing batched matrix kernels

`shaders/quant_rows.comp` currently reduces one output row for one token per
workgroup. Launching more token groups is batching work, but it does not provide
a matrix kernel that deliberately reuses decoded weight blocks across tokens.

Implement a second path for multi-token dense/expert work:

- Tile output rows, input blocks and token columns; reuse unpacked/scaled
  quantized weights across multiple token columns where profitable.
- Specialize the actual pack formats IQ2_XXS/IQ2_S/IQ1_M/Q2_0 and the frequently
  used dense/head formats. Preserve block scales, signs, codebook lookup and
  GSQ-RCO interpretation; do not reinterpret packed bytes as another format.
- Handle tails, row stride, tile offset and odd token/member counts explicitly.
  Do not read past the last packed block or rely on an unallocated padded row.
- Keep the existing row kernel for decode/small groups and as a parity oracle.
  Dispatch policy is per format/shape/device and must come from measurements.
- Query and test subgroup properties. Do not assume every wave is 32 or 64
  lanes, or require cooperative matrices/integer-dot extensions absent on the
  inspected native stack. Use shared-memory reductions when appropriate.
- Start with validated FP32 accumulation. FP16 arithmetic/activation variants
  need their own error and quality qualification, plus explicit policy labels.

Benchmark real tensor shapes/member counts and complete prefill. A fast isolated
kernel may lose to packing, cache pressure or increased memory in the full model.

## 13. G6: GPU QSA selection, attention and cache state

The current QSA layer computes projections on GPU but calls CPU `QsaState::step`
for normalization, RoPE, pooled index state, selection, attention and gating.
Keep this implementation as the reference while porting measured bottlenecks.

### 13.1 Stage the port in independently checked steps

1. GPU normalization and RoPE with exact head/dimension/position conventions.
2. Append K/V and raw index keys at the correct absolute/cache positions.
3. Update completed pooled-key blocks and handle the partial current block
   according to the existing model definition.
4. Calculate index query/block scores and expand/select the permitted cells.
5. Stable sparse selection with the reference tie-break and history limit.
6. Causal attention over selected cells, stable softmax, correct query-to-KV
   head mapping, value reduction and sigmoid gating.
7. Chain directly into the output projection through device views.

Keep separate append and attend semantics if that prevents future-token leakage
in a batched window. The model's index scores, block size and sparse budget are
not generic dense-attention settings. Do not replace the sparse algorithm with
a convenient approximation without explicitly making a separate policy.

### 13.2 Cache representation and precision

First use FP32 state equivalent to the CPU path. Store K/V and pooled/index data
in bounded GPU-accessible allocations; avoid copying the whole cache to CPU on
each token. For diagnostics, read selected bounded views only.

Then evaluate FP16, INT8 or the existing Linux K8V4 scheme as **separate modes**
if memory/cache traffic is limiting. Port exact scale, rounding, rotation and
dequantization conventions from the validated Linux implementation. K8V4 is
not simply truncating half of a float array. Include scale tables, packing
scratch and conversion kernels in the memory plan.

Configuration and model identity must prevent combining checkpoints/prefix
caches with another KV representation. Compare logit errors and real quality,
not only reconstructed K/V relative error. Do not call a compressed-state run
reference precision. Do not assume support for BF16 KV if no such implementation
exists in either backend.

### 13.3 Acceptance

Compare CPU/GPU outputs and cache state across single-token and chunked runs at
short histories, block transitions, the sparse-selection threshold, 2K, 8K and
bounded longer histories. Compare selected indices exactly before changing
precision; specify justified output/state tolerances. Exercise reset, prefix
restore and context limits. Profile full requests to confirm that removing CPU
work and mapped round trips improves the target workload.

## 14. G6: HC, PLE and remaining CPU work

Use measured attribution to choose which operations move next. Do not move a
cheap CPU operation simply because it is on CPU.

### HC and shared/routed combination

Implement GPU normalization, mixer/gate calculation, residual injection/write,
shared expert activation/gate and weighted expert reduction where their current
CPU copies interrupt GPU chains. Preserve tensor layout and stream ordering;
multiple HC streams are not multiple independent requests. Keep final head HC
semantics identical to the reference graph.

### PLE

Keep hash-history rules, multipliers, offsets and EOS **248044** distinct from
generation EOS **248046**. PLE table access must stay sparse and bounded; do
not allocate its full embedding table.

Add a small global-budgeted immutable row cache keyed by table identity and row
when traces show repeated rows. Coalesce duplicates within/between gathers,
track raw versus decoded-cache bytes, and choose representation by measurement.
Move projected PLE normalization, gate and convolution to GPU when that removes
a measured round trip. Include token hash history and convolution cursors in
state snapshots.

### CPU/GPU cooperation

Use CPU capacity for asynchronous reads, lightweight routing/sampling and
preparation that overlaps GPU work. Consider independent CPU vectorized kernels
only after comparing complete critical paths; splitting one matrix across CPU
and GPU adds synchronization and reduction costs. Avoid making both compete for
the same shared-memory bandwidth without measurements. Keep hot CPU loops free
of per-token allocation and excessive thread creation.

## 15. G7: state checkpoints and rollback

This is required before speculative verification or reusable prompt states.
`reset()` and a final-position counter are insufficient.

A checkpoint must identify model, sequence epoch, execution/precision policy,
absolute position and all mutable state required to reproduce the next logits:

- Every GDN recurrent matrix and convolution history/cursor.
- QSA logical cell count, affected K/V extent, pooled keys, unfinished block
  data and position base. Preserve overwritten ring cells if paging/rings exist.
- PLE n-gram predecessor history, EOS boundaries and projected convolution state.
- Any carried hidden representation needed by the drafter, last hidden/logit
  validity, and position-dependent router/state policy if present.
- RNG state when the committed sampling algorithm requires it. Keep draft RNG
  distinct from the target sampler's state; speculative work must not consume
  ordinary target draws accidentally.

Shared immutable weights/cache replacement metadata need not be rolled back for
mathematical correctness. Mutable sequence activations do. A checkpoint's
storage is admitted by the memory planner and owned until completion.

Implement a simple correct prototype first: checkpoint before a verification
window, restore on rejection, replay only the accepted prefix. This may be slow,
but establishes semantics. Later expose per-prefix recurrent snapshots or
optimized prefix restore without replay if measurements justify it. Truncating
only QSA length cannot undo GDN/PLE updates from rejected tokens.

Tests must verify `checkpoint -> advance X -> restore -> advance Y` matches a
fresh reference that saw only the committed prefix plus Y. Exercise rejection
at every candidate index, EOS inside history, partial QSA blocks, repeated
restore, errors and cancellation. A pending GPU write must finish or be isolated
before the checkpoint is considered usable.

## 16. G7: optional MTP/DFlash/speculative decoding

The native session does not currently integrate the Linux speculative path.
Implement this only after G0–G6 and rollback are sound. It is an optional
execution mode, not a prerequisite for ordinary correct generation.

### 16.1 Determine what drafter is actually available

Inventory existing model metadata/tensors and downloaded auxiliary assets.
Distinguish an embedded model-specific MTP block, a separate compatible MTP
pack, DFlash2 and a suffix/repetition proposer. They are different algorithms.
Do not call ordinary top-k generation "MTP" or assume the IQ2_XS pack contains
the needed draft block because another family does.

Useful read-only references in the workspace:

- `include/strata/core/dflash2.hpp`, `src/core/dflash2.cpp`.
- `include/strata/core/spec_prob.hpp`, `spec_proposal.hpp`, `coupled_draft.hpp`.
- `include/strata/spec/draft_source.hpp`, `suffix_drafter.hpp`.
- `src/kernels/cuda/dflash2.cu` and the parity programs under `src/core/`.

Use these as design/semantic references. CUDA/HIP kernels and stream assumptions
need a native Vulkan implementation; copying them into a PS5 title does not
create compatibility. `src/qwen35/q36_engine.cu` belongs to another model path;
its embedded-MTP layout must not be assumed to describe qwen4exp.

Record draft model identity, tokenizer compatibility, hidden-state inputs,
position semantics, memory requirement and proposal distribution. Start with
draft lengths 1/2/4 and an explicit off mode. Do not reserve draft memory by
stealing unaccounted context or staging capacity.

### 16.2 Greedy verification first

For a deterministic greedy target, verify each draft token against the target's
next-token argmax, in order. Accept only the matching prefix. On the first
mismatch, choose the actual target token and restore/rebuild target state for
the committed prefix. When all drafts match, optionally emit a target bonus
token from the next correct target distribution.

Define the pending-token convention explicitly: is the last emitted token
already incorporated into GDN/QSA/PLE state, or waiting to be evaluated? The
verifier, rollback and next iteration must use the same convention.

Verification needs target logits for the relevant positions, not only the last
row of `evaluate_last_logits()`. Extend output selection and project those
positions in batches. Preserve causal alignment: the distribution after token
i predicts token i+1. A one-row shift can produce plausible but invalid results.

Acceptance: token-ID equality to non-speculative greedy generation over fixed
inputs, rejection at every offset, all-accepted windows, zero accepted, EOS,
max-output boundaries and prompt/context limits. Count only committed outputs.

### 16.3 Sampled verification

Do not use greedy equality to claim equivalent temperature/top-k/top-p sampling.
For a proposer with known distribution q and target distribution p, implement
the mathematically correct acceptance/rejection procedure, including filtered
and normalized distributions under the declared sampling policy:

```text
accept proposed token x with probability min(1, p(x) / q(x))
on rejection, sample the normalized positive residual max(p - q, 0)
```

Validate numerical edge cases, tiny mass, support, q(x), rejection normalizer,
history-dependent penalties and RNG ownership against an independent host
reference. A different exact verifier may be used with an explained proof and
tests. Do not substitute the target distribution directly at rejection while
still claiming the general residual algorithm.

All-accepted windows need the correct target bonus distribution. Stops/EOS and
output limits can cut an accepted window; truncate state to exactly the committed
positions. Never emit rejected tokens through SSE or count them in usage.

### 16.4 Adaptive admission and useful metrics

Measure draft time, verify time, restore/replay time, output-head work, accepted
prefix length, target evaluations per emitted token and read bytes per emitted
token. Acceptance percentage alone can hide a slower draft engine.

Enable speculation only when its measured cost is better for the workload and
memory permits it. Fall back cleanly to ordinary decoding near context/output
limits or after poor acceptance. Verify that cache/admission changes do not
silently change original routing. Report throughput with speculation on/off on
identical workloads and state precision.

## 17. Optional approximate routing must stay separate

After original routing and verified speculation are correct, investigate the
Linux tail/cap candidates as explicitly named experimental policies if useful.
Document exactly which experts/weights are omitted or renormalized and whether
the approximation applies to drafting, target verification or both.

Cache misses, I/O delay or memory pressure must never silently activate expert
skipping. A failed read is a failed request or an exact fallback, not permission
to output fewer experts' contributions. Record original/evaluated expert counts
and omitted probability mass per layer/window when an approximate policy is on.

Use held-out code, prose, arithmetic/structured output and tool/chat checks.
The saved Linux 3/4 quality screen is not proof of general equivalence. Keep
original routing as the correctness control and do not headline an approximate
result as a backend-only speed gain.

## 18. Service, streaming and request ownership

The latest HTTP source moves handlers to detached threads and caps active
connections. This can keep health responsive, but it is not a complete owned
generation queue. `stop()` joins the accept thread while detached handlers
capture `this`; their lifetime and access to the engine require explicit repair.
This is a static lifecycle finding, not a newly reproduced console crash.

### 18.1 Own all workers and requests

Create one generation worker owning the session/device and a bounded request
queue with owned cancellation state. Use a bounded HTTP worker pool or owned
connection threads. Health/status should avoid the generation mutex. Reserve
capacity for lightweight status so queued generations cannot consume every
connection slot and starve health.

Shutdown sequence: stop admission, signal cancellation, close/wake listeners and
queued I/O, finish safe in-flight boundaries, join owned workers, then destroy
the engine and device. No handler may access a destroyed `HttpServer`, callback,
socket owner or session. Avoid indefinite mutex wait for a cancelled queued
request; remove/skip it before model work.

Use per-request progress state. A queued second request must not reset the
dashboard counters of the currently generating first request. Merge snapshots
for the UI with an active request ID, queue length and completed totals.

### 18.2 Add incremental token events

Extend the current count-only callback to provide committed token ID, timestamp,
and incremental bytes, with separate events for phase and completion. Byte BPE
tokens can split a UTF-8 codepoint. Buffer incomplete sequences and ensure each
SSE event is valid encoded JSON; do not lose or duplicate bytes at boundaries.

Support OpenAI chat SSE with `text/event-stream`, stable request IDs,
`chat.completion.chunk` records, final finish reason and `[DONE]`. Define usage
events when requested. Until this works, keep the current explicit rejection
of `stream:true` rather than returning normal JSON silently.

If reasoning is exposed separately, preserve the model's think delimiters in
the internal event stream and classify them deliberately. Blindly decoding
with all special tokens removed can mix reasoning text into final content.
State the supported response schema rather than inventing compatibility.

### 18.3 Stop strings and cancellation

Implement stop strings incrementally across token boundaries and ensure stop
bytes are withheld according to the documented API contract. Token IDs, model
state and visible output counts need explicit definitions when a stop cuts
inside a decoded token. EOS remains a separate model stop event.

Do not treat read-side half-close alone as proof that the client cannot receive
a response; validate the native socket behavior. Combine actual disconnect/
write failure and explicit cancellation with an owned request token. Define
backpressure for slow streaming clients without blocking all health requests.

Acceptance: responsive health under active/queued generation, queue saturation,
cancel while queued/prefilling/decoding, multibyte token splits, stop across
tokens, speculative rejection, disconnect, and shutdown with active handlers.

## 19. Telemetry and UI integration

Use the engine's authoritative timestamps and phase events. The UI should render
snapshots and never perform model I/O, tokenization or blocking engine calls.
Keep last completed request metrics distinct from active progress and totals.

The current live prefill timer still uses progress callbacks and a `done==1`
condition. A window-32 callback can first report 32, so phase start cannot be
inferred that way. Send explicit prefill-start/end events. Use measured elapsed
time for rolling bins; expose the rolling graph as activity, not the sustained
decode benchmark. Correct the old `clients` heuristic or rename it.

Report actual negotiated Vulkan/device capabilities rather than a hardcoded
`Vulkan 1.3` display when the application requests a lower API or lacks relevant
features. Maintain allocator high-water/current bytes separately from a native
largest-free-range estimate. Storage should identify the model's actual source
filesystem and the title quota where relevant.

Keep request finish/error/cancel visible and consistent with HTTP results. A
failed candidate must not leave the screen showing a stale ready state/rate.
Do not use a smooth animation or 60 fps UI log as inference-speed evidence.

## 20. Prefix reuse, larger context and two SSDs are later phases

### Prefix reuse

Once checkpoint semantics work, optionally reuse verified common token prefixes.
Match exact rendered token IDs plus model, state precision, context/RoPE and
execution policy. Restore all recurrent history, not just QSA KV. Detect edited
history and truncate at a valid checkpoint. Put reuse off for fresh-prompt
benchmarks or label reused-token counts and processed-token timing separately.

### Larger context

Keep context configuration explicit and globally admitted. A 128K capacity plan
must include KV/index/checkpoint growth; do not claim 128K works because a
32K prompt succeeded. Do not perform 128K prefill during this phase. If capacity
is later validated using short prompts, label that as allocation/admission only.

### Two SSDs

First finish single-source correctness, caching and profiling. Preserve the
existing reader abstraction so later storage placement can route expert blobs
to internal/M.2 copies using a validated manifest. Do not sum advertised SSD
bandwidth or assume two paths are distinct physical devices visible in a title.
The native sandbox visibility issue must be resolved with a reproducible
launch-time arrangement before a two-source experiment.

Later replay identical real expert traces on each source and both together;
check device identity, checksums, cache state, queue depth and contention. This
must be an explicit experiment, not a prerequisite to the fixes above. Do not
repartition, move/delete the only model copy or start another 68 GB download.

## 21. Configuration contract

Consolidate knobs into a validated runtime execution plan rather than adding
untracked environment variables throughout hot code. Suggested fields follow;
they are **proposed**, not currently supported launch flags:

```json
{
  "schema": "strata-native-execution-v1",
  "backend": "vulkan",
  "context_tokens": 32768,
  "prefill_window_tokens": 8,
  "routing": "original-top10",
  "state_precision": "fp32-reference",
  "memory_budget": "auto-measured",
  "dense_placement": "planned",
  "head_storage": "resident-if-admitted",
  "expert_cache": "bounded-auto",
  "io_workers": 2,
  "prediction": "off",
  "command_mode": "batched-if-validated",
  "speculation": {"kind": "off", "max_draft_tokens": 0},
  "profile": "summary",
  "prefix_reuse": false
}
```

This is a conservative example plan shape, not a measured fastest preset.
Resolve automatic budgets at startup and record the concrete values. Separate
operator window capacity from request max-new-tokens. Reject incompatible
options before loading/forward work, such as an unsupported precision/drafter
combination or a context that cannot fit. Keep validated reference fallbacks.

Record every experimental policy in both server diagnostics and benchmark
receipts. Avoid a nominal `exact` flag that masks compressed state, approximate
routing or draft-only changes to target semantics.

## 22. Qualification protocol

### 22.1 Small probes before long timing

Use tiny fixtures and short native prompts to validate builds, read counters,
head selection and phase timing. Do not spend hours on a 1,000-token run while
the implementation still has a known severe bottleneck. Such probes are valid
diagnostics and must not be called final sustained-throughput results.

### 22.2 Primary and context tests

When ready, use a fixed input-ID evaluator with 2,048 prompt tokens and 1,000
actual committed output tokens. Also run normal chat with real EOS/stop behavior.
If the timing harness suppresses EOS or uses predetermined input tokens, declare
that behavior and distinguish it from ordinary sampled generation. Forced-token
execution can change expert routes relative to a generated chat workload.

Repeat at 8K and up to 32K prompt workloads when practical. For example, 31,000
prompt + 1,000 outputs fits a 32,768 total capacity under the pending-token
convention; an exactly 32,768-token prompt plus output does not. Record actual
token counts, never only approximate text lengths. No 128K prefill.

For final primary-workload qualification retain at least three comparable runs
and show complete-run/window stability. Do not stop after one unusually fast
code segment or a high speculative-acceptance streak.

### 22.3 Baseline/candidate isolation

Use same-day baseline/candidate builds and identical model/prompt policies.
Control warmup, weight/expert cache initial state, prefix reuse, context
allocation, UI load and profiler mode. Run one candidate change at a time to
attribute gains, then combine validated winners and retest the combination.
Two isolated gains do not automatically add when they compete for memory.

Do not reboot, evict system caches or interrupt another agent simply to force
a cold result. Define repeatable application-level cache conditions and label
uncontrolled OS cache state. Preserve both successful and failed results.

### 22.4 Required receipt

Each result includes:

- Build/dependency manifest and eboot hash; console/driver identity.
- Model/shard/layout/draft hashes and resolved execution plan.
- Prompt text/template hash and exact input token-ID hash; output IDs/count.
- Sampling/seed, routing, precision, context capacity, actual history and reuse.
- Prefill rate/time, TTFT, isolated decode and end-to-end times.
- Interval tails and output-window rates; actual stop reason and completion.
- Read/cache/prediction counters; GPU submit/wait/copy counts and durations.
- Memory current/high-water/reserve, rejected admissions, errors and native logs.
- Independent correctness/quality checks and their limitations.

Report failed and not-run checks separately. No claim of Linux parity until
matched policies/workloads are measured. No promise of 30/350 from a kernel
microbenchmark or a source-level operation count.

## 23. Concrete implementation batches for the next agent

### Batch A: secure the current baseline

Finish clean engine build/manifest verification, correct the session equivalence
test, rerun text/sampler regressions and add session validity/position rules.
Fix owned HTTP worker shutdown and active-request telemetry. Capture a short
native profile after coordinating the console. Update current docs to reflect
the actual deployed build.

### Batch B: eliminate repeated weight traffic

Implement the global memory planner, real head residency, shared immutable
quant grids, planned dense residency and persistent expert cache. Add read/cache
attribution and deterministic trace replay. Measure no-cache versus cache under
the same original-routing workload.

### Batch C: remove per-operator synchronization

Add device tensor views, command-batch ownership, immutable descriptors and
proper completion-based pins. Batch one expert first, then expert groups and
GDN chains. Keep synchronous references. Measure waits/copies and native wall
time after each stage.

### Batch D: improve prompt processing and long-history compute

Validate/tune 1..32 prefill windows, add format/shape-specific batched matrix
kernels, and port measured QSA/HC/PLE CPU bottlenecks. Introduce compressed KV
only as a separately validated mode when memory or traffic justifies it.

### Batch E: add verified speculation

Implement state snapshots/rollback, selected-position output heads and a known
compatible proposer. Prove greedy equality first, then sampled-distribution
correctness if sampled speculation is offered. Measure complete draft/verify/
restore cost and dynamically disable unhelpful speculation. Keep original
routing distinct from optional lossy policies.

### Batch F: qualify and hand over

Run the sustained protocol, compare fairly with saved/new Linux controls, and
write the selected config plus rollback instructions and unresolved bottlenecks.
Only then consider prefix reuse, 128K admission or two-SSD experiments.

## 24. Definition of done

The work is complete only when the agent can hand over:

1. A clean reproducible native build command and complete build manifest.
2. Passing meaningful graph/state/text tests with a stated independent oracle.
3. Correct original-routing generation, responsive service and owned shutdown.
4. Measured residency, cache behavior, batching and memory admission.
5. Honest sustained prefill/decode results from 1,000 actual outputs, plus
   complete comparison settings and quality limits.
6. `CURRENT_STATE.md`, `track.md`, `docs/ENGINE_GAPS.md` and app README with a
   clear current summary and dated historical sections that do not contradict it.
7. A record of what remains unimplemented, unvalidated or below target, with
   the measured bottleneck and next bounded experiment.

Keep performance targets visible, but never substitute shortened output runs,
changed expert math or misleading timing for achieving them.
