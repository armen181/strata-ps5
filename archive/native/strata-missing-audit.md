# Native PS5 Strata: completion audit and remaining fixes

Audited **9 November 2026, 09:44–09:52 UTC**. This audits the current native
**ISTA-DASLab Qwen3.8 Flash Next GSQ-RCO IQ2_XS** port against
[strata-missing.md](strata-missing.md) and [instraction.md](instraction.md).

**The port has made useful progress, but most of the larger performance changes
are still missing. It is a working inference baseline with some execution
optimizations, not a completed optimized backend.** New source files named
“cache”, “memory plan” or “server” do not by themselves satisfy their gates.

The newest performance response located in the saved evidence is about
**0.739 decode t/s and 2.034 prefill t/s**, for only **13 prompt tokens and
5 output tokens**. That response predates the newest cache/planner changes.
There is no sustained result for those changes in the inspected receipts.
The 20/30 decode and 250/350 prefill t/s goals remain unqualified.

## 1. What this audit actually checked

- Took a 135-file source snapshot, including native C++, headers, shaders,
  tests, CMake and app build sources.
- Built a fresh host Release configuration with Vulkan operators enabled.
- Ran all **25/25 existing CTest suites successfully**, in **22.22 seconds**.
  The Vulkan test device was **Intel Arc Graphics (MTL)** on the host.
- Ran additional host-only cache, generation-worker and HTTP probes.
- Compiled the native memory-discovery branch with simulated failed system
  queries; this was a host simulation, not a console measurement.
- Compared all 135 source hashes after building and probing. None changed.
- Read existing native launch and performance receipts. Did not restart,
  upload to, contact, or benchmark the console during this audit.

Evidence: `audit-summary.json`,
full test log (`results/completion-audit-2026-11-09/LastTest.log`),
source manifest (`results/completion-audit-2026-11-09/source-state-start.json`).
The immutable inspected copies are under
`results/completion-audit-2026-11-09/source/`.

Passing host tests establishes the tested host behavior. It does not establish
that the new source is in the running PS5 title, or that native numerical
parity and performance qualification have passed.

## 2. Completion matrix

“Present” means found in source; validation and deployment have separate limits.

| Gate / component | Current state | What remains |
| --- | --- | --- |
| G0: reproducible build | Build wrapper, dependency pins, engine archive hashes and eboot hash are present. Fresh host build passed here. | Include engine/header/shader source hashes and build options in the native manifest; identify the exact running build. Native clean rebuild was not repeated here. |
| G0: text behavior | Chat, tokenizer and sampler repairs have existing tests and earlier real-tokenizer parity receipts. | Broader template/history coverage and independent real-model graph/logit comparison. Existing text tests are not a full-model oracle. |
| G0/G5: session equivalence | Previous self-comparison bug is fixed. Independent window-1 results are copied. Test now uses 73 tokens, windows 1/4/8/16/32, prefix boundaries and irregular chunks. Passed here. | Use less symmetric fixtures; compare recurrent state and important intermediate values, not just final logits. |
| G1: sequence failures | Trunk failures invalidate the session; reset is required. Stale logits are rejected. | Explicit committed position, complete state contract, injected partial-failure tests and verification-position logits. |
| G1: profiler | Request timings, dispatch counts, logical read bytes and aggregate host upload/submit/wait/download times exist. | Phase/operator attribution, actual GPU timestamps, I/O overlap, per-thread CPU use, allocation high-water and request-scoped cache deltas. Queue timing is now incorrect for the worker queue. |
| G2: output head | Two bounded segments use a separate 256 MiB budget each. This corrects the former small-budget head streaming path in source. | Prove zero steady-state head reads on the exact deployed build and show actual resident bytes. |
| G2: shared quant grid | One immutable 32 KiB quant grid is shared per Vulkan executor. | Retain parity tests; account for it in memory reporting. This is useful resource reuse, not GPU command batching. |
| G2: global memory | New `memory_plan.cpp` estimates categories and selects budgets. | It does not enforce a global allocation budget, uses guessed fallback capacity, ignores window size in its estimates, and does not control dense placement. See findings below. |
| G3: expert cache | Persistent entries, leases, counters and an eviction path exist. Basic tests pass. | Fix concurrent reservation, duplicate-miss handling, orphaned slots and replacement with transient slots; add deterministic trace and cache/no-cache parity. |
| G3: I/O pipeline | Persistent bounded slots/workers, direct-to-mapped staging and some read/compute overlap are present. MoE groups tokens by expert. | In-flight coalescing, demand-priority predictive prefetch, useful byte/latency/overlap telemetry and measured cache policy. |
| G4: command batching | **Not implemented.** | Each dispatch records, submits and waits individually. No batch lifetime/descriptor ownership API. |
| G4: device tensor views | **Not implemented.** | Dense/expert interfaces still exchange host pointers and copy through mapped buffers and CPU result arrays. |
| G5: layer-major prompt windows | Present up to 32 tokens, with one output-head evaluation per prompt. | Native correctness/performance checks for the newest configuration, boundary/state coverage and broader window tuning. |
| G5: batched matrix kernels | A token dimension exists in the current row-dot kernel. | Weight-reusing tiled GEMM and fused/grouped expert kernels are absent. More tokens per dispatch is not the complete kernel work requested. |
| G6: QSA GPU execution | Q/K/V and output projections use GPU dense executors. | Normalization/RoPE, pooled-index state, scoring, selection and attention are still CPU work in `qsa_state.cpp`. No GPU QSA shaders exist. |
| G6: HC/PLE | GPU projections exist; PLE now has a bounded immutable row cache enabled by the session. | HC normalization/gates/combine and PLE state/hash/gather remain largely on CPU. PLE cache has no replacement after filling or useful hit/byte telemetry. |
| G7: rollback | **Not implemented.** | Coherent checkpoints/restoration for GDN, QSA, PLE, positions, residuals and logits. |
| G7: MTP/DFlash | **Not implemented in this native path.** | Valid drafter/assets, position logits, rollback, verification and acceptance metrics. Linux support is not evidence of native support. |
| Service ownership | Eight owned connection workers plus one owned generation worker are present. | Bounded generation admission, usable cancellation handles, accurate queue timing, saturation health behavior and tested shutdown. |
| Incremental output | Progress callbacks and UI counters exist. | Token text events, UTF-8/stop buffering and actual SSE streaming. `stream:true` still returns 400. |
| G8: qualification | Earlier short native diagnostics exist. | 2K–32K prompt cases with 1,000 actual outputs, repeats, baseline/candidate isolation, raw IDs and full receipts. No 128K prefill is required. |

## 3. New reproduced defects

These were reproduced against the audited source on the host. The probes live
in the evidence directory, outside production source and the regular suite.

### A. Concurrent expert loads exceed the configured cache allowance

Source: `src/expert_stream.cpp`, `try_submit()` and worker completion.

`job.cache` is decided from the number of **completed** cache entries. Pending
cache admissions are not reserved. With two slots, two workers and
`cache_slots=1`, two distinct blocked reads both reserve a cacheable job. Once
released, the cache reports **2 entries**, exceeding the configured **1**.

This does not exceed the total staging-slot allocation. It breaks the intended
division between persistent cache and transient slots, so the staging bound
does not make the cache policy correct.

Fix: account for reserved/loading entries under the cache lock. Admission,
completion, failure and shutdown must transfer or release exactly one
reservation. Check the invariant over queued, loading, ready and pinned entries.

### B. Duplicate in-flight misses do two reads and can lose a slot

Source: the same cache admission/completion path.

Two simultaneous requests for the same uncached expert are admitted into
different slots. They perform **6 role reads rather than 3**. Both slots are
marked cached, but the map contains just the last published slot for that key.
The overwritten slot becomes unreachable through the map.

The probe then releases both leases, loads/pins another expert, and attempts a
third expert. Admission fails even though the original two-slot configuration
should have one usable slot left. The unreachable cached slot cannot be found
by the map-based eviction scan.

Current MoE grouping normally submits one job per expert within a layer
window. This limits exposure on the present single-sequence caller; it does
not make the stream's public concurrency behavior safe for future prefetch.

Fix: publish a loading entry at first admission and coalesce followers onto
that entry. Use explicit entry state and pin/refcounts, or reject a duplicate
without allocating another slot. Failure must notify all followers and leave
no unreachable slot. Keep a debug invariant tying every cached slot to one map
entry and every map entry to its owned slot.

### C. A partial cache can keep its first entries permanently

Configuration: two total slots, one cache slot, one worker. Trace:
`expert 0, expert 1, expert 1, expert 1`, with each lease released before the
next admission.

Observed: **12 role reads, 0 hits, 0 evictions**.

The implementation always prefers a free uncached/transient slot. Once the
cache is full, a miss using that transient slot is not retained. The first
cached expert stays forever on this trace, so repeated expert 1 never hits.
The session currently chooses `cache_slots = total_slots - 2`, making the
distinction relevant. Actual native eviction frequency still needs a trace;
this probe does not claim the running title has zero cache hits.

Fix: separate staging-slot availability from retention/replacement policy.
Permit a completed demanded miss to replace an unpinned cache entry even when
a transient slot was used to load it. Measure replacement with both
`cache_slots == slots` and `cache_slots < slots`.

Raw records: `audit-probes.jsonl`.

### D. Native memory-query failures fabricate available capacity

Source: `src/memory_plan.cpp`, `discover()`.

Two host simulations compiled the `__PROSPERO__` branch:

| Simulated system query | Result from planner |
| --- | --- |
| Total and available queries fail | Reports 16 GiB total / 15 GiB available and admits the plan |
| Total reports 12 GiB; available query fails | Reports 9 GiB available and admits the plan |

These are fabricated capacities. There was no console memory-query failure
measurement in this audit.

Fix: fail with an actionable error when native discovery is unknown, or require
an explicit, recorded fallback override. Preserve query return codes and
largest-free-range information. Keep the synthetic 16/15 GiB capacity confined
to clearly marked host tests.

Evidence: `memory-query-probe.jsonl`.

### E. Health stalls when all eight connection workers wait for generation

Source: `src/http_server.cpp`, connection pool and blocking generation call.

The existing test holds **one** 450 ms stub generation and checks health below
250 ms. It passes. Eight simultaneous chat requests occupy all eight connection
workers, each waiting for the serialized generation worker. A subsequent
health request then waits for a connection worker.

Reproduced health time: **400.921 ms** with the same **450 ms** stub. The
health response reported six jobs still queued. Native generation is much
longer than the stub, but that longer delay was not measured here.

Fix: do not occupy every HTTP parsing/response worker with a synchronous wait
for generation. Use asynchronous job completion, or separate generation
connections from a reserved lightweight control/health path. Add a saturation
test and a slow-request/shutdown test.

Evidence: `health-saturation.json`.

### F. Generation shutdown drains queued work; cancellation API is unusable

Source: `src/strata_server.cpp` and its header.

The probe submitted 12 jobs behind a deliberately held stub handler. There
were 11 queued jobs when `stop()` began. Stop waited for the handler, then the
worker called the handler for **all 12 jobs** before returning.

The direct `GenerationServer` contract needs a defined shutdown policy. HTTP
does supply a `should_stop` callback that sees server shutdown, so a cooperative
real engine can return early. The stub reproduction does not prove that all
real queued requests perform full generation during HTTP shutdown.

There are additional source-confirmed problems:

- The header says “bounded FIFO”; `enqueue()` has no queue bound. The current
  HTTP worker pool indirectly limits its submissions, but the server class
  itself has no admission limit or queued-byte limit.
- `enqueue()` blocks until completion and only then returns its cancellation
  token. A caller cannot use that token to cancel the queued/running job.
- `cancel()` merely wraps the existing callback in another callback returning
  the same value. It never requests cancellation.
- `queue_s` starts inside `StrataEngine::generate()`, after the worker has
  dequeued the job. It measures the old mutex wait and omits actual FIFO wait.

Fix: return an owned job handle immediately, with a future/result, shared atomic
cancellation state and enqueue timestamp. Enforce count/byte limits. Reject
pending jobs on stop, request cancellation of active work, and wake waiters.
Record `dequeued - enqueued` as queue time. Test exceptions, disconnect before
dequeue, cancellation during prefill, and repeated stop/destruction.

## 4. Other incomplete implementations found by reading source

These are static findings unless an explicit reproduction is linked above.

### Memory plan does not yet control allocations

`Qwen4ExpSession` calls `make_memory_plan(32768, max_tokens_)` before loading
the model. The plan estimates 12 QSA layers, 36 GDN layers and a fixed head size.
It chooses per-matrix tile limits, state limits and staging slots.

It does not own an allocator, assign all resident tensors, or enforce
`dense_resident_bytes`. `DenseCompute` still independently makes each matrix
resident when it fits that matrix's 8/16 MiB threshold. Its input, output and
CPU result arrays are independently retained by every executor. The fixed
128 MiB activation estimate does not use `prefill_window` beyond validating
that it is nonzero. Pooled QSA/index/scratch state, PLE row caches, duplicate
host/GPU arrays and Vulkan allocation rounding require explicit accounting.

Each `make_buffer()` still uses a separate Vulkan allocation. There is no
central accounting of allocation size/high-water or cross-layer scratch reuse.

The standalone planner accepts a 128K estimate but still gives every QSA layer
a 256 MiB limit. K/V alone at 128K needs 512 MiB per QSA layer, before scratch.
The actual loader currently leaves `QsaConfig::context` at 32K; 128K admission
in the planner test is not a working 128K execution path. Do not run a 128K
prefill to investigate this mismatch.

Implement planning from loaded geometry and tensor inventory, then enforce
reservations for all CPU and GPU allocations that share physical memory. Apply
the selected placement to executors; do not report an unused dense allowance
as actual residency. Track planned, allocated, resident and high-water bytes
separately. Add injectable constrained-capacity tests.

### Stops, request counters and token events remain partial

`StrataEngine` now accepts stop strings, but only matches a stop at the **end**
of the complete decoded text. A stop `END` inside a new token decoding to
`ENDmore` is missed. It also decodes the whole accumulated output after each
token when stops are enabled, creating quadratic work.

Use incremental decoded bytes with a bounded withheld suffix. Stop at the
earliest complete occurrence, including one spanning tokens or occurring
inside a token. Add overlapping-stop and partial UTF-8 cases before SSE.

Cache hit/miss/eviction counters in `GenerateResult` are lifetime totals, unlike
the request-delta GPU/read counters. Snapshot them at request start. Early
prefill cancellation returns before the common final accounting, losing phase
and read statistics. Finalize metrics through one exit path.

`on_token(uint32_t)` reports a count, not token ID/text bytes. It supports the
dashboard but does not implement streaming. Authentication remains absent as
requested by the user; adding an API key is not part of these repairs.

### Correctness coverage is better but remains limited

The 73-token test is a genuine repair of the old reference comparison. It
crosses multiple prompt windows and several recurrent boundaries. Keep it.

However, many fixture matrices and router logits are constant, so routing and
activations can be unusually symmetric. The reference and candidate also use
the same graph implementation. Add deterministic varied matrices and route
changes; compare GDN convolution/recurrent state, QSA selected IDs/KV/pools,
and PLE token/conv history after split boundaries. Add an independent reference
for a small complete graph and selected real-model logits.

Do not count coherent text or individual quantized-row checks as proof of
complete real-model numerical parity.

## 5. Why the remaining speed work is substantial

### The GPU still synchronizes after every operator

`src/vulkan_compute.cpp:340–363` records one `CmdDispatch`, submits it and calls
`WaitForFences` immediately. `ExpertCompute::evaluate()` uses four synchronous
dispatches per expert: gate, up, activation and down. Dense results are copied
back into CPU arrays before the next layer component consumes them.

The GPU batch/view APIs requested in sections 11–12 of the specification do
not exist yet. Removing the wait alone would break buffer and descriptor
lifetimes. The current executor reuses one command buffer and descriptor set.

Implement device views, retained descriptors, explicit read/write dependencies
and completion-owned leases first. An expert gate/up/activation/down chain is
a bounded initial batch. GDN and dense chains follow. Recycle staging only
after GPU completion. Keep the synchronous path for comparison and failure
tests. Verify noncoherent flush/invalidate ranges and shared CPU/GPU access.

### Prompt windows do not implement weight-reusing tiled GEMM

`shaders/quant_rows.comp` gives each workgroup a row/token pair and reduces a
dot product. Each token's workgroup separately loads/dequantizes the row.
There is no token tile sharing dequantized weights in shared memory/registers.

Windowing and expert grouping already avoid some repeated disk reads and
dispatch overhead, so they deserve credit. Efficient prefill still requires
new kernels. Start with measured dominant quant types from this exact pack,
then add bounded token/row/column tiles with a reference fallback. Record
kernel time, bandwidth, occupancy and end-to-end prefill time.

### QSA attention, HC and PLE still interrupt GPU execution

`QsaState::step()` does normalization/RoPE, pooled-key updates, scoring,
selection and attention on CPU, including FP64 reductions. At longer history
it loops over much more context. HC read/write and PLE state also contain CPU
loops between GPU projections. No GPU QSA implementation is present.

Port QSA in independently compared stages, using the existing CPU reference:
norm/RoPE and append; pooling; scoring; deterministic selection; gathered
attention; output gate. Verify incomplete blocks, ties, reset and history
boundaries. Follow measured HC/PLE costs afterward. Merely increasing CPU
thread counts cannot remove the current GPU/host synchronization pattern.

## 6. What the saved native evidence proves

The evidence directory preserves both inspected short responses:

| Saved response | Prompt / output | Prefill | Decode | Logical reads | Dispatches |
| --- | --- | --- | --- | --- | --- |
| `final-shot.json` | 13 / 5 | 1.533 t/s | 0.417 t/s | 11.787 GB | 21,430 |
| `final-shot2.json` | 13 / 5 | 2.034 t/s | 0.739 t/s | 6.230 GB | 20,945 |

These were produced by the previous agent, not rerun here. They indicate
useful improvement on those short diagnostics. They cannot establish a stable
1,000-output rate or the speed of later code. The later response's fence wait
is 1.918 seconds across the request; it includes GPU execution as well as
synchronization, so it is not all removable overhead.

The newer `batchA`, `batchB`, `batchB2`, `batchC` and `cache128` launch receipts
all explicitly say **`title_execution_confirmed: false`**. Their `status: ok`
means the launch call was accepted under the launcher's check. The receipts
alone do not prove model loading, generation, a new speed, or which eboot is
actually serving. Positive launch return values are not classified as failures
by this audit.

The native build manifest currently records eboot
`87e7523da45fd6d913194dc5c64f2a6438a4bde93f3e379c8cd0d17b031d5a63`
and 50,398,853 bytes. It hashes engine archives and app sources, but not all
engine/header/shader sources. Retain that manifest as historical evidence;
do not identify the running build from it alone. Add a build/config identifier
to `/health` and every performance response, then correlate launch, model-load
log and response with the same identifier.

Linux's fastest saved results used different execution/routing/speculation
policies. Follow the comparison rules in `strata-missing.md` before presenting
a native/Linux speed ratio. This audit does not establish a Vulkan speed ceiling.

## 7. Concrete order for the next coding agent

1. **Fix cache admission and memory accounting.** Add the reproduced cases to
   the maintained suite. Enforce global allocations from actual model geometry.
   Verify resident head and selected dense tensors issue no steady-state reads.
2. **Repair request ownership and measurement.** Bound generation admission,
   return a usable cancellation handle, measure real queue wait, fix request
   cache deltas and stop matching, and keep health responsive under saturation.
3. **Implement GPU batches and tensor views.** Start with one expert chain;
   preserve descriptor/buffer/lease lifetimes and exact math. Show dispatch,
   submit, wait and end-to-end changes on the same small workload.
4. **Implement tiled prefill kernels.** Reuse dequantized weights across prompt
   tokens, preserve expert grouping, and compare windows on varied fixtures.
5. **Port QSA and measured CPU boundaries.** Use the existing independent CPU
   component references and history-boundary checks.
6. **Only then add checkpoints and MTP/DFlash.** Verify rejection/rollback and
   count accepted committed tokens. Report original and approximate routing
   separately. No native speculation speedup can be claimed today.
7. **Qualify the exact native build.** Begin with small probes. Once useful,
   run 2K prompts / 1,000 actual outputs, then selected cases up to 32K. Reserve
   completion headroom within the admitted context; a full 32K prompt plus
   1,000 outputs does not fit the current 32K session. Keep
   EOS-shortened runs separate; record model/build/config hashes, IDs, context,
   precision, head/cache/read/dispatch counters, TTFT and sustained rates.
   Repeat comparable baseline/candidate runs. Do not prefill to 128K.

Keep implementation in `ps5-native/`. Preserve the Linux agent's work and the
running console session. Do not overwrite ProsperoStore (`PPSA99000`). The
requested two-SSD and larger-context experiments remain later phases.

## 8. Reproduce this host audit

Run from `<original-checkout>`; these commands do not contact the console.
The build directory already exists from this audit.

```sh
cmake -S ps5-native -B ps5-native/build-completion-audit-2026-11-09 \
  -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPS5_NATIVE_VULKAN_OPERATORS=ON \
  -DVulkan_INCLUDE_DIR="$PWD/ps5-native/build-deps/Vulkan-Headers/include" \
  -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build ps5-native/build-completion-audit-2026-11-09 -j 4
ctest --test-dir ps5-native/build-completion-audit-2026-11-09 --output-on-failure -j 2
```

To reproduce the captured-source cache/queue probes, compile their source
against the audit's archives before rebuilding them from changed live source:

```sh
c++ -std=c++17 -O2 \
  -Ips5-native/results/completion-audit-2026-11-09/source/include \
  -Iinclude -Ips5-native/build-deps/Vulkan-Headers/include \
  ps5-native/results/completion-audit-2026-11-09/audit_probes.cpp \
  ps5-native/build-completion-audit-2026-11-09/libps5_native_vulkan.a \
  ps5-native/build-completion-audit-2026-11-09/libps5_native_storage.a \
  -pthread -o /tmp/strata-native-audit-probes
timeout 15s /tmp/strata-native-audit-probes
python3 ps5-native/results/completion-audit-2026-11-09/health_saturation.py
```

The native-memory simulation compiles directly from the saved source:

```sh
c++ -std=c++17 -O2 -D__PROSPERO__ \
  -Ips5-native/results/completion-audit-2026-11-09/source/include \
  ps5-native/results/completion-audit-2026-11-09/memory_query_probe.cpp \
  ps5-native/results/completion-audit-2026-11-09/source/src/memory_plan.cpp \
  -o /tmp/strata-native-memory-query-probe
/tmp/strata-native-memory-query-probe
```

The memory probe supplies fake system-query functions and must never be linked
into the app. Original evidence files remain unchanged after a later fix; give
new validation receipts their own directory.
