# Native PS5 Strata: second completion audit

9 November 2026. Reviewed source captured at **15:54 UTC**, with checks through
**16:01 UTC**. This updates [the first audit](strata-missing-audit.md) after the
implementation recorded in [strata-missing-progress.md](strata-missing-progress.md).
Target remains **Qwen3.8 Flash Next GSQ-RCO IQ2_XS** on native PS5 OS.

**There has been substantial implementation progress. The old statement that
GPU QSA, tiled prefill, checkpoints and usable generation cancellation are
absent is now outdated.** These paths exist and pass their maintained host
tests. However, the new GPU paths are disabled in the native app configuration,
three additional correctness/recovery problems were reproduced, and the latest
source has no native speed qualification.

This was a host-only review. Production source, the Linux engine and the PS5
session were left untouched. Files added by this review are the report and its
evidence under `results/completion-audit2-2026-11-09/`.

## 1. Independent validation

- Captured **184** native source, header, shader, tool, test and app files.
  **54** files from the first source manifest have changed since that review.
- Performed a fresh Release/Vulkan build in
  `build-completion-audit2-2026-11-09`; did not reuse the other agent's objects.
- **30/30 maintained CTest suites passed**, in **66.09 seconds**.
- Vulkan device: **Intel Arc Graphics (MTL)** on the host. Operator test:
  **535 cases / 5,185,621 comparisons**, worst scaled error
  `2.38418579e-6`, tolerance `2e-5`.
- Reran the original health saturation and failed native memory-query probes.
  Both earlier defects are fixed on these checks.
- Added host-only probes for speculative partial rejection, GPU QSA restore,
  constructor failure and cyclic cache policy.
- All captured production source hashes stayed unchanged during verification.

Evidence: summary (`results/completion-audit2-2026-11-09/audit-summary.json`),
CTest log (`results/completion-audit2-2026-11-09/ctest.log`),
full test output (`results/completion-audit2-2026-11-09/LastTest.log`),
source hashes (`results/completion-audit2-2026-11-09/source-state-start.json`).
Inspected source copies are retained under that directory's `source/`.

## 2. What is implemented now

| Area | Verified current implementation | Remaining limit |
| --- | --- | --- |
| Expert-cache correctness | Loading entries, cache reservations, duplicate-miss rejection, LRU replacement and slot/map invariants; maintained tests pass. | Duplicates retry rather than sharing a lease. Cache usefulness on layer-ordered decode remains unresolved. |
| Native capacity discovery | Failed native memory queries now reject admission. Host synthetic capacity is explicitly marked. | Actual title capacity/fragmentation and loaded-model allocation high-water need native validation. |
| Allocation enforcement | Hard cap on tracked Vulkan allocations; aggregate dense-weight ledger; head allocated first. | CPU allocations and snapshots remain partly estimated. Construction failure does not restore limits. |
| Request ownership | Immediate job handle, bounded count/bytes, queued/running cancellation, FIFO queue timing and shutdown cancellation. New maintained tests pass. | Further slow-client/shutdown stress remains useful; this is not token streaming. |
| Health under generation | Twelve HTTP workers with at most eight admitted generations. Original eight-chat probe now answers health in **8.089 ms**, versus **400.921 ms** previously. | This proves the tested generation saturation case, not every network saturation pattern. |
| Request counters | Cache counters are now request deltas; cancellation uses common GPU/read accounting; raw output IDs and build identifier are exposed. | CPU/operator/storage phase attribution and actual GPU timestamps are still missing; batch timing has an overlap defect. |
| Expert/GDN batching | Four expert stages share one batch. Four GDN stages share one batch. Descriptors are distinct inside the batch. | Each batch still submits and waits synchronously. The whole layer does not stay in one GPU execution chain. |
| Prefill kernel | `quant_rows_tiled` reuses a dequantized weight across eight tokens; partial tiles have host parity checks. | Native tile selection, bandwidth/occupancy measurements and speed comparison are absent. |
| Dense output views | Full mapped output buffer with output stride/row offset; per-tile CPU gather and duplicate CPU result array removed. | Per-executor buffers remain; reusable cross-layer scratch and general views are incomplete. |
| Device chaining | GDN qkv/z buffers and MoE shared-expert activation/down projection avoid former CPU copies. | HC/QSA/PLE still contain CPU reads, copies and waits between device stages. |
| GPU QSA stages | Optional norm/RoPE, pooling, scoring, block ranking and attention implementations exist. Component combinations pass host parity tests. | Defaults are off. CPU KV/state remain mirrored. Full snapshot restoration does not restore GPU caches. |
| GPU HC/PLE | Optional HC normalization/combine/write and PLE recurrence exist and pass maintained host tests. | Defaults are off. HC low-rank SiLU and PLE hashing/table gathering remain CPU boundaries. |
| Sequence state | Explicit position/validity, position logits, versioned full checkpoints and bounded window undo exist. Restore does not reread model weights. | GPU QSA full-restore coherence is defective; complete checkpoint memory is large and not fully enforced by admission. |
| Suffix speculation | Bounded suffix proposer, greedy verification, undo and metrics exist; normal host fixture IDs match. | Partial rejection loses accepted output tokens. This is not MTP/DFlash and is not safe to count as complete yet. |
| Qualification tool | Records build, counts, raw IDs, timings, counters and receipt hashes. Host stub test passes. | No 2K-prompt/1,000-output result for the new native source. Model/prompt/config identity still needs strengthening. |

The previous 25-suite audit matched its saved source snapshot. Later source
updates made that old build directory stale. Keep both audit receipts as
historical records; use this fresh 30-suite build for the current source.

## 3. Reproduced: partial draft rejection loses accepted output tokens

Source: `src/strata_engine.cpp:193–203`.

The mismatch branch restores the window and evaluates the accepted draft
prefix again, advancing the target state. It never calls `record()` for those
accepted tokens. They are absent from `result.ids`, completion counts, progress
callbacks and output, although subsequent inference conditions on them.

The maintained engine test only needs an overall speculative step and equal
IDs. The progress document explicitly says its fixture produced all-accepted
drafts. Verifier and session rollback unit checks separately do not cover this
integration error.

The new probe runs the real engine/verifier with one fault-injected proposal:
the first draft ID is the correct greedy continuation and the second is wrong.
The proposer alone is substituted in an audit object; no production file is
edited.

| Observation | Result |
| --- | ---: |
| Prompt IDs | 4 |
| Reported output IDs | 6 |
| Accepted / rejected draft IDs | 1 / 1 |
| Replayed accepted IDs | 1 |
| Plain final evaluated position | 9 |
| Candidate final evaluated position | **10** |

The tiny fixture repeats the same greedy ID, so both returned ID lists happen
to look identical. The extra hidden committed position exposes the error that
an equal-ID assertion alone misses.

Fix before enabling suffix speculation:

1. Record every accepted prefix token exactly once after restoring/replaying.
2. Check session committed IDs against prompt IDs plus evaluated output IDs,
   including cases where the final sampled output is intentionally unevaluated.
3. Add forced rejection at index 0, partial acceptance, full acceptance, EOS,
   cancellation and output/context boundaries to the end-to-end engine test.
4. Cap draft evaluation by actual remaining context. The ordinary admission
   check reserves `prompt + max_tokens - 1` evaluated positions, while an
   all-accepted final draft may evaluate the last emitted token too.

Evidence: `partial-rejection.json`,
probe source (`results/completion-audit2-2026-11-09/partial_rejection_probe.cpp`).

## 4. Reproduced: a full QSA checkpoint restores only CPU caches

Source: `include/ps5_native/qsa_layer_compute.hpp:28` delegates `restore()` only
to `QsaState::restore()`. The GPU attention KV buffer and GPU pooled-score cache
are not restored or rebuilt.

After evaluating prefix A and saving its snapshot, the probe resets the layer
and evaluates a different prefix B. Restoring A replaces the CPU arrays but
leaves B's keys/values in the GPU cache. The next GPU attention result uses the
wrong history.

Synthetic F32 QSA component result:

- Ordinary CPU/GPU control maximum absolute difference: `1.86264515e-8`.
- After reset, different prefix and full restore: **`0.128221303`**.
- Prefix length: 12 tokens. No real model or console was involved.

Fix:

1. Define which state is authoritative for each enabled GPU stage.
2. Restore/repopulate active GPU KV and completed pooled rows from the saved
   state, or snapshot those buffers directly.
3. Invalidate any derived stage state after restore.
4. Add cross-reset, different-prefix and cross-instance full-restore tests for
   GPU attention and GPU scoring combinations.
5. Keep full snapshot restore distinct from append-only window rollback. The
   latter can truncate newly appended cells without overwriting the old prefix;
   that does not prove a full checkpoint restores device history.

Evidence: `qsa-restore.json`,
probe source (`results/completion-audit2-2026-11-09/qsa_restore_probe.cpp`).

## 5. Reproduced: failed construction leaves changed GPU limits

Source: `src/qwen4exp_session.cpp:217–222` and destructor at `:323`.

The constructor changes the shared executor's allocation and dense limits.
Only the session destructor restores them, but a failed constructor never
calls that destructor.

The probe starts with a **512 MiB GPU limit / 32 MiB dense limit**, requests a
planned session, then injects an invalid expert-worker count that fails after
the limits are changed. After the exception:

- GPU limit is **13,843,726,556 bytes**, instead of 536,870,912.
- Dense limit is **4 GiB**, instead of 32 MiB.

Fix with an exception-safe scope guard covering all constructor work after
changing the executor policy. Release it only once ownership transfers to the
fully constructed session. Test both successful destruction and failure after
some head/other allocations. Check tracked live bytes and dense reservations
as well as policy limits.

Evidence: `allocation-failure.json`,
probe source (`results/completion-audit2-2026-11-09/allocation_failure_probe.cpp`).

## 6. Performance work still missing or incomplete

### The native app does not select the new GPU paths

`Qwen4ExpSession::Config` defaults all five `gpu_qsa_*` flags, `gpu_hc` and
`gpu_ple` to false. `app/strata/engine_thread.cpp:119–124` sets the window,
expert workers and memory planning, but none of those flags.

A rebuild using the current app source still chooses CPU QSA/HC/PLE unless an
explicit native configuration mechanism is added. This is a deployment/config
gap, not evidence that the shader work is absent. Preserve the reference
defaults and add an explicit opt-in preset with the effective flags in health,
logs and benchmark receipts.

Do not enable every GPU stage and assume it is faster. The current paths still
return to mapped CPU data between stages, mirror state and issue synchronous
dispatches. GPU ranking uses many bitonic passes; at long context its dispatch
cost needs comparison with CPU selection. Choose stages from native A/B data.

### A correct global LRU can still be useless for layer-ordered decode

The native planned configuration still uses at most **128 staging slots and
126 persistent cache slots**. Full top-10 execution across 48 layers requests
480 layer/expert keys per decode step. A single global LRU can replace early
layers before those same experts are needed on the next token.

The new policy replay uses eight fixed keys in layer order, six cache slots,
three identical laps. Invariants pass, but the result is **0 hits / 24 misses /
18 evictions**. This is expected cyclic LRU behavior, not a reappearance of
the old reservation/map defects.

The saved native 1,000-output diagnostic also reported **0 cache hits**. That
does not prove the newest source will always have zero hits, but it makes
layer-aware retention and cache capacity a required measurement.

Next: capture actual per-layer routes and reuse distances; replay per-layer
quotas, frequency-based retention and demand bypass; assign a useful expert
cache from real remaining memory. Separate storage staging slots from a larger
persistent cache. Record hit bytes and avoided read time, not just entry count.

Evidence: `cyclic-cache.json`.

### The profiler still cannot explain most wall time

The new batch path increments `download_s` from `wait_start`
(`src/vulkan_compute.cpp:464`), so its download figure includes time already
counted in `wait_s`. Use a separate post-wait timestamp. Do not sum these
overlapping counters to explain wall time.

Still needed: CPU time by phase/thread, per-operator GPU timestamps, I/O wait
and overlap, cache hit bytes, and actual allocation high-water. Logical model
read bytes are not physical SSD traffic. The saved long diagnostic's large
unattributed time makes this necessary before selecting the next speed change.

### Batch validation is weaker than synchronous validation

Static finding: `dispatch_batch()` validates quant output/input sizes but does
not apply the synchronous path's `quant_row_bytes()`, packed-weight extent,
format, stride and codebook validation. An invalid packed buffer can reach the
shader. No malformed GPU request was executed during this audit.

Factor shared operator validation out of both paths and check the full batch
before recording/submitting. Add rejection tests for truncated packed weights,
unsupported types, invalid strides/offsets and too-small codebooks.

### Memory planning is stronger, but not an exact global placement plan

The Vulkan cap and dense ledger are real improvements. Remaining gaps:

- Runtime context is still fixed at 32K; not every geometry field is carried
  into all GPU-state estimates.
- CPU vectors, PLE row-cache container overhead, and full/draft snapshots are
  not all individually reserved. A full QSA snapshot is approximately 1.6 GiB
  at 32K; a bounded speculation window still copies large GDN state.
- Dense constructors consume the aggregate allowance in construction order.
  Reducing one tile when the allowance is nearly exhausted does not reserve
  even a minimum tile for later matrices; a later constructor can still fail.
- Shared scratch/suballocation and measured placement policy remain open.

Keep planned, live tracked GPU, estimated CPU, checkpoint and peak bytes
distinct. Exercise constrained-capacity construction and recovery.

### MTP/DFlash and service features

MTP/DFlash is still absent. The implementation report found no embedded draft
tensors; suffix proposals are a separate method. A compatible external drafter
would require acquisition, integration and target verification. This audit did
not independently rescan the 68 GB pack or search/download drafter assets.

SSE/token-text streaming and exact prefix reuse remain unimplemented. Stop
matching now finds occurrences inside emitted token text, but its loop chooses
the first configured matching string rather than the earliest occurrence among
all strings. Add overlapping/multiple-stop and split UTF-8 cases. These service
items should not be presented as the main decode-speed work.

## 7. Native speed evidence and what is still unproven

A sustained native diagnostic now exists in the earlier repair evidence:

| Saved diagnostic | Value |
| --- | ---: |
| Prompt tokens | 13 |
| Actual output tokens | 1,000 |
| Decode | **0.710573 t/s** |
| Prefill | **2.133191 t/s** |
| Total | 1,412.0 seconds |
| Dispatches / submits | 2,811,920 / 1,366,730 |
| Logical model reads | 747.4 GB |
| Cache hits / evictions | 0 / 481,730 |

Source: saved native response (`results/completion-audit2-2026-11-09/prior-native-sustained-1000.json`).
This was produced by the earlier agent, predates the newest GPU/ledger work,
and suppresses EOS. It is a useful sustained diagnostic, **not ordinary chat
quality evidence, not a 2K-prompt qualification, and not the new source's speed**.

The saved native manifest identifies eboot
`3d25c26016d2e41028cbde95d10c803dea8b903e81b65ae354f4d73bdafe42e4`,
50,443,077 bytes. No rebuild/deployment or native request was performed here.
Source presence does not establish that the running title contains it.

After fixes and explicit opt-in configuration, qualify the rebuilt native title
with matched build/model/config identity, **2K prompt / 1,000 actual outputs**,
then selected cases up to 32K with completion headroom. Repeat baseline and
candidate runs. Keep forced-EOS diagnostics separate. No 128K prefill is needed.

The qualification tool is useful scaffolding. It still defaults to no minimum
prompt length, forces EOS suppression, records a model name rather than a model
hash, and cannot select the new GPU flags through the current API. A receipt
alone therefore does not establish comparable workloads or an optimized preset.

## 8. Next repair order

1. Fix partial rejection/output accounting, GPU QSA full restore and constructor
   cleanup; add the missing integration/failure cases to maintained tests.
2. Fix the batch validator and overlapping timing counter. Add attribution that
   can distinguish CPU, storage, driver and GPU costs.
3. Add explicit native GPU presets and report their effective configuration.
   Rebuild and correlate the runtime build ID with the tested artifacts.
4. Replay native expert routes and choose retention/capacity that preserves
   useful entries across tokens; avoid cyclic global-LRU thrashing.
5. Measure CPU/GPU stage combinations and further device chaining/tile tuning.
   Keep only changes that improve the same native workload with parity intact.
6. Produce the 2K/1,000-output qualification and context/stability evidence.
   Report 20/30 decode and 250/350 prefill targets as unachieved until measured.

The next work is a smaller, concrete set of correctness repairs plus native
integration and profiling. It is no longer accurate to describe all GPU and
rollback functionality as missing; it is also premature to label the whole
optimization checklist complete.
