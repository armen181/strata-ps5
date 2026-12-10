# Native PS5 Strata: audit implementation progress

9 November 2026, after [strata-missing-audit.md](strata-missing-audit.md).
This file records what was changed, what was measured, and what is still open.
The audit itself is not edited.

## Validation used here

```sh
cmake -S ps5-native -B ps5-native/build-audit-fixes-2026-11-09 \
  -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPS5_NATIVE_VULKAN_OPERATORS=ON \
  -DVulkan_INCLUDE_DIR="$PWD/ps5-native/build-deps/Vulkan-Headers/include" \
  -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build ps5-native/build-audit-fixes-2026-11-09 -j 4
ctest --test-dir ps5-native/build-audit-fixes-2026-11-09 --output-on-failure -j 2
```

**30/30 host CTest suites pass.** Wall time varies with host load. The Vulkan
operator suite also passes under ASan/UBSan: 535 operator cases / 5,185,620
scalar comparisons, worst scaled error 2.38418579e-6 against tolerance 2e-5.
The complete-fixture session test, including checkpoint/restore, also passes
under ASan/UBSan. The Vulkan test device is the
host Intel Arc MTL. No console was contacted, restarted or benchmarked, and no
native numerical or performance claim is made here.

The older `build-completion-audit-2026-11-09` directory was stale: its objects
predated the 12-worker HTTP source. That is why `http-server` failed when run
from it during this work, and why the audit's 25-suite result and the live
source are not the same build. Rebuild before comparing.

## Audit step 1: cache admission and memory accounting

### Expert cache

The current source already had in-flight reservations, duplicate-miss
rejection and LRU replacement (audit findings A–C). This pass added the missing
maintained invariant:

- `ExpertStream::validate()` checks that every cached slot maps to exactly one
  cache key, every key owns one slot, no two keys own one slot, and
  `entries + reservations <= cache_slots`.
- The cache tests call it after mixed hit/miss/eviction traces.
- The reproducible `group parallel` hang was a test race, not a cache bug:
  the test asserted `peak >= 2` before both workers had entered, then an early
  throw skipped `resume()` and `shutdown()` correctly waited forever for a
  held reader. The test now waits for two entries and releases held readers
  with an RAII guard.

### Memory plan

The planner is now derived from loaded geometry instead of fixed 12/36 layers:

- `MemoryPlanGeometry` carries layer counts, context, prefill window, hidden
  width, streams, vocabulary, real head bytes and the per-layer QSA footprint.
- QSA state bytes come from the same `qsa_state_buffer_bytes()` function used
  by `QsaState`, so the plan and the constructor cannot drift.
- The activation estimate now includes the prefill window; a window of 32 is
  no longer planned as if it were a single token.
- The plan separates `cpu_reserved_bytes` (runtime reserve, QSA/GDN/PLE state,
  activations, metadata and a 256 MiB untracked-CPU allowance) from the GPU
  side (head, dense residency, staging) and exposes `gpu_limit_bytes`.
- `MemoryPlan` reports the context/window/layer split it actually used.

### Allocation accounting and enforcement

- `VulkanCompute` now tracks exact Vulkan allocation requests:
  `allocations`, `allocated_bytes`, `peak_allocated_bytes`, `rejected_bytes`
  and the active `limit_bytes`.
- `set_allocation_limit()` installs a hard cap; `make_buffer()` rejects an
  allocation that would exceed it. Existing allocations count.
- A planned `Qwen4ExpSession` sets the cap from the plan **before** the first
  executor allocates, and restores the previous cap on destruction.
- The session also reports its persistent CPU reservation and the executor's
  allocation statistics.
- The complete-fixture session test now repeats the final head projection and
  asserts that a resident head performs no additional model reads.

Limits of this step, stated plainly:

- The GPU cap is a hard bound on tracked Vulkan buffers. Dense weights now use
  an aggregate ledger too: `DenseCompute` reserves its weight buffer before
  allocating, reduces its row tile when the shared budget runs out, and
  releases on destruction. The head is constructed before the layer
  projections so it keeps priority and stays resident.
- The aggregate dense ledger covers dense **weight** buffers. Per-executor
  input/output buffers and CPU result arrays are still separate allocations;
  they are covered by the GPU allocation cap and the plan's activation /
  untracked-CPU estimates, not by the dense residency ledger.
- Per-layer CPU vectors inside `HcCompute`, `MoeCompute` and `PleTable` are not
  individually reserved. The QSA state and session arrays are counted; the
  remaining small vectors are covered only by the activation/metadata estimate.
- The plan is validated on host fixtures and a tiny complete model, not on the
  PS5 with the 68 GB pack.

## Audit step 2: request ownership and measurement

`GenerationServer` now behaves as an owned job queue:

- `submit()` returns a `GenerationJob` handle immediately, before the worker
  dequeues it. `GenerationJob::wait()` is the only blocking call.
- `cancel()` works for both a queued and an active job. A queued job is removed
  and completed with `GenerationCancelled`; an active job sets the shared
  cancellation flag that the engine polls through `should_stop`.
- Admission is bounded by both pending count and pending bytes. The default is
  eight pending jobs and 4 MiB of request payload.
- Queue time is measured from admission to dequeue. `StrataEngine` only adds
  its own short mutex wait; the old path measured the mutex wait and omitted
  FIFO wait.
- `stop()` rejects queued work, requests cancellation of active work, wakes
  waiters and joins. Repeated `stop()` is harmless. Submit after stop is
  rejected.
- HTTP now uses `submit()` + `run()`, so the handle exists before execution.
  A cancelled request returns a structured 503 with type `cancelled`.

New maintained tests: `tests/test_generation_server.cpp` covers handle
identity, FIFO queue time, queued cancellation, active cancellation,
count/byte bounds, shutdown of queued work, an active job surviving shutdown,
repeated stop and submit-after-stop. `tests/test_http_shutdown.cpp` starts a
real HTTP request against a slow handler, calls `stop()` and checks that
shutdown requests cancellation and returns in under one second instead of
waiting for the whole generation.

## Health, build identity and telemetry

- Health stays responsive under the maintained saturation test (eight 450 ms
  chats, then `/health`, asserted under 250 ms). The pool is twelve connection
  workers and the generation queue is bounded, so rejected submissions return
  promptly instead of occupying every worker.
- `HttpServer::stop()` now cancels generation **before** joining connection
  workers. Previously a worker blocked in `run()` could make shutdown wait for
  the entire active generation. The new `http-shutdown` test verifies the
  cancel request and a sub-second stop.
- `HttpServer` accepts a build identifier. `/health` and every chat response
  now carry `build`.
- `app/strata/engine_thread.cpp` uses `STRATA_NATIVE_BUILD_ID` when available.
  `app/strata/build_engine.sh` generates `strata_build_id.h` from the two engine
  archives and the app/runtime sources that are compiled into the title.
- Chat responses also carry `planned_bytes`, `cpu_reserved_bytes`,
  `gpu_allocated_bytes`, `gpu_peak_allocated_bytes` and
  `gpu_allocation_limit`.

## GPU batching and tiling (partial audit steps 3–4)

- `dispatch_batch` now supports the GDN stages (`gdn_conv`, `gdn_prepare`,
  `gdn_step`, `gdn_norm`) as well as the expert chain and the quant/elementwise
  operators. Validation matches the synchronous path.
- `GdnCompute::evaluate()` records its four dependent stages into one command
  buffer with barriers, then submits and waits once instead of four times.
  A host assertion in `gdn_pipeline_cases.hpp` checks the submit count is one.
- `quant_rows_tiled` now reuses one dequantized weight across **8** prompt
  tokens instead of 4. The dispatch grid uses `(tokens + 7) / 8`. The Vulkan
  operator test compares the tiled kernel against the row kernel for 1, 4, 5
  and 8 tokens, including partial tiles.
- Quantized row kernels now accept an output view (`out_rows` stride plus
  `out_row_offset`). A tiled dense projection writes each tile directly into
  its slice of one full `[token][row]` mapped buffer. There is no per-tile CPU
  gather and no duplicate CPU result array for tiled or resident matrices.
- `OperatorParams` grew from 36 to 44 bytes; every shader's push-constant block
  was updated and the Vulkan test covers a noncompact output view.
- `DenseCompute::evaluate_buffer()` consumes another executor's mapped output
  without a host copy. GDN now passes its qkv and z projection buffers straight
  into the recurrent stage.
- The MoE shared expert keeps gate/up on device: one elementwise
  `SiLU(gate) * up` dispatch writes the activation buffer, and the down
  projection consumes it directly. The CPU activation array and two host loops
  are gone.
- This changes submission/copy counts and host-kernel work only. No native
  timing was taken, so no PS5 speedup is claimed.

## Checkpoints and rollback (partial audit step 6)

Prefix replay is gone. `Qwen4ExpSession::checkpoint()` now serializes:

- committed token IDs, position, last window size, epoch and validity flags;
- the last residual window and, when valid, the logits;
- per-layer GDN convolution history and recurrent matrix;
- per-layer QSA KV cells, pooled index cells, incomplete raw block, first-key
  placeholder, cell count, base position and validity;
- per-layer PLE hash history and PLE convolution history/cursor/size.

Each component blob is versioned and records its geometry; restore rejects a
mismatched shape. `restore()` copies state directly and performs **no model
reads**. The session test checks `model_read_bytes()` is unchanged across a
restore, and also checks a checkpoint taken after the head projection restores
valid logits without another head evaluation.

Cost: a checkpoint stores a full copy of all sequence state. At 32K context the
QSA part alone is roughly 1.6 GiB across 12 layers, so checkpoints are bounded
by RAM and are not yet paged or compressed. One checkpoint is the intended use,
not a large history of them.

MTP/DFlash drafting, verification and acceptance metrics are still absent.
A full snapshot is not a per-draft-token rollback mechanism; speculation will
need a lightweight undo log for KV/PLE/GDN writes, not a 1.6 GiB copy.

## GPU QSA norm/RoPE, block scoring and attention (opt-in)

- `QsaState` is now split into `prepare()` (norm/RoPE, cache append, pooling,
  scoring, selection) and `attention_cpu()`. The split keeps the CPU reference
  identical.
- Added `qsa_attention.comp`: one workgroup per query head, shared-memory
  stable softmax over the selected cells, GQA key-head mapping, interleaved
  `[cell][keys | values]` KV, and gated output.
- Added `QsaAttentionGpu`, which owns the device KV cache, selected-ID buffer,
  query/gate staging and output buffer.
- Added `qsa_scores.comp`: one workgroup per pooled block, ReLU-summed dot
  products across index heads, the `1e9` incomplete-block bias, and a device
  block-score buffer. `QsaScoresGpu` appends pooled rows incrementally and
  copies only the normalized index query, first-key placeholder and final
  scores.
- `QsaState::prepare` is split into `prepare_cache()` / `select_cpu()` /
  `select_from_scores()`, so CPU selection can consume device block scores.
- Added `qsa_norm_rope.comp` and `QsaNormGpu`: per-head RMS normalization and
  partial NeoX RoPE on device for query, key and index query. The QSA layer
  copies the small normalized tensors back so CPU selection/attention remain
  available and the accessors stay coherent.
- `QsaLayerCompute` can enable GPU norm/RoPE, attention and block scoring
  independently through `Config::gpu_qsa_norm`, `gpu_qsa_attention` and
  `gpu_qsa_scores` (all default off). The CPU path remains the unchanged
  reference.
- The plan charges both the device KV duplicate and pooled/score buffers when
  enabled. At the real 32K geometry the KV duplicate is about 1.6 GiB across 12
  QSA layers because the CPU cache is still retained.
- Parity tests cover resident/tiled projections × CPU/GPU attention × CPU/GPU
  block scoring, plus the complete tiny session against the CPU reference.
- Added `qsa_pool.comp` and `QsaPoolGpu`: mean over a completed raw block, RMS
  normalization, gamma and partial NeoX RoPE at the pooled position. One
  dispatch runs per completed block; the CPU path remains the default.
- Added `qsa_select.comp` and `QsaRankGpu`: a batched bitonic sort over block
  scores (score descending, index ascending), with the CPU block-based
  selection as fallback and default. The pass is opt-in through
  `Config::gpu_qsa_select` and requires GPU scoring. CPU selection still
  exploits
  block-constant scores: it partially sorts pooled blocks and expands their
  cells, touching roughly `block`× fewer elements than the former per-cell
  sort. The NumPy oracle still matches selected IDs.
- Norm/RoPE, pooling, scoring, selection and attention all have GPU stages.

## GPU HC boundaries and PLE state (opt-in)

- HC: `hc_norm.comp`, `hc_combine.comp`, `hc_write.comp` and `HcGpu`. Down and
  inject projections consume device buffers; combine and write run on GPU.
  The low-rank divide/SiLU stays on CPU. Enabled by `Config::gpu_hc`.
- PLE: `ple_state.comp` reproduces the full recurrence (key/query RMS, gated
  value, RMS normalize, dilated ring convolution, SiLU, history update) with
  one workgroup per stream. `PleStateGpu` owns the device history and uses the
  same versioned snapshot layout as CPU `PleState`, so rollback can move
  between CPU and GPU paths. Enabled by `Config::gpu_ple`.
- Both are default off and CPU remains the reference. `MemoryPlan` charges
  `hc_gpu_bytes` and `ple_gpu_bytes`.
- Independent tester validated both changes: source/math parity, default-off,
  full suite, ASan, memory charges, snapshot cross-mode, and no native claim.

## Verified speculative suffix decoding (opt-in)

- The pack has **no MTP/draft tensors**: a bounded parse of the real GGUF
  header found 1,223 tensors and none matching `mtp`, `nextn`, `draft`, `spec`
  or `eh_proj`. MTP/DFlash cannot be enabled for this model without a separate
  compatible drafter asset. The implemented drafter is a bounded suffix
  proposer, and it is labelled as such.
- `propose_suffix()` finds the most recent earlier occurrence of a suffix in
  the committed sequence and proposes the following tokens. Search is bounded
  to 4,096 tokens and suffix lengths 2–8.
- `verify_greedy_drafts()` accepts a draft only while its ID equals the target
  argmax at that position. Speculation is enabled only for temperature 0 and
  no stop strings; HTTP rejects other combinations.
- A draft window is evaluated in one trunk pass. Accepted drafts are committed;
  on a mismatch the session restores a bounded window undo and replays only the
  accepted prefix. QSA uses a small undo (cells/base/raw block/spare); GDN uses
  its per-layer snapshot (roughly 113 MiB at the real geometry) and PLE is
  small. The window restore performs no model reads.
- The engine records speculation steps, proposed/accepted/rejected drafts,
  rollbacks, replayed tokens, draft time and verification time in
  `GenerateResult` and the HTTP `strata.speculation` object.
- End-to-end host test: five repeated-token prompts, plain greedy versus
  speculative greedy, **identical token IDs**, 52/52 drafts accepted on the
  tiny fixture. The tiny model follows repeated prompts, so it does not
  produce a natural rejection. The rejection/rollback state path is covered by
  the session window test and the verifier unit test instead.

## Qualification tooling (run still pending)

- Chat responses now include `strata.token_ids`, the raw committed IDs. This
  makes EOS/stop/`ignore_eos` receipts auditable without re-tokenizing text.
- `tools/qualify_native.py` sends repeated greedy requests with
  `ignore_eos:true`, records build/model, prompt and completion counts, raw
  IDs and their hash, stop reason, wall time, cache/read/dispatch counters,
  memory figures and a response hash, then writes one receipt JSON.
- `--runs`, `--label`, `--expect-build`, `--expect-min-prompt-tokens`,
  `--allow-short` and `--output` are supported. The tool only talks to a server
  the user already started.
- A host test runs the tool against the HTTP stub and validates the receipt
  schema and raw IDs.
- **No native qualification run has been performed.** The tool prepares the
  receipt; it does not replace the 2K/1,000-output run on the console.

## Still open after this pass

3. Chaining dispatches by device buffer without a host round-trip. GDN and the
   MoE shared expert now do this, but QSA/HC still read mapped results on CPU
   between stages and `dispatch_batch` still waits once per batch.
4. Further prefill tile tuning beyond the 8-token kernel, chosen by measured
   native kernel time/bandwidth rather than by host timing.
5. All QSA stages, HC boundaries and PLE state have opt-in GPU paths and are
   parity-tested. A measured native comparison of CPU vs GPU paths has not been
   taken.
6. MTP/DFlash: no compatible drafter tensor or asset exists in this pack. The
   verified suffix-drafter path is implemented instead.
7. Run the native qualification itself: 2K prompts with 1,000 actual outputs,
   then selected cases up to 32K. The receipt tool is ready, but no console run
   or result exists. No 128K prefill.

The running console title was not rebuilt, deployed or restarted.

## After the second audit

[strata-missing-audit-2-fixes.md](strata-missing-audit-2-fixes.md) records the
next pass: the three reproduced defects (partial draft rejection, GPU QSA full
restore, constructor cleanup), batch-validator parity, non-overlapping timing
counters, explicit GPU presets and their reporting, layer-partitioned expert
caching with route capture, earliest-across-strings stop matching, SSE
streaming, opt-in exact prefix reuse, context/geometry-driven memory planning and
a dense-construction floor. Host suite: **33/33 pass in Release and under
ASan/UBSan**; the audit's three probes report `defect_observed:false`.
