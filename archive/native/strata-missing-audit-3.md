# Native PS5 Strata: third completion audit

10 November 2026. Target: ISTA-DASLab Qwen3.8 Flash Next GSQ-RCO **IQ2_XS**
on native PS5 OS. This reviews the implementation following
[the second audit](strata-missing-audit-2.md) and
[its fix record](strata-missing-audit-2-fixes.md).

**There is substantial progress, and the three previous reproduced bugs are
fixed on fresh host checks. The implementation is still incomplete: this
review reproduced four new defects and a prefix-cache configuration that
cannot admit a checkpoint at the native context size. Native performance
qualification is still missing.**

This was a host-only review. No console was contacted, restarted, uploaded to
or benchmarked. Production source and the Linux engine were not changed.
Audit copies, fixtures and diagnostics are under
`results/completion-audit3-2026-11-10/`.

## 1. Independent verification

- Captured **199** native source/header/shader/test/tool/app files. Of the
  previous audit's files, **43 changed**, with **15 new files** in this capture.
  All captured production hashes stayed unchanged during verification.
- Fresh Release/Vulkan build: `build-completion-audit3-2026-11-10`.
- **34/34 maintained CTest suites passed in 93.12 seconds.** This review did
  not rerun sanitizers; the other agent's sanitizer results are separate evidence.
- Host device: **Intel Arc Graphics (MTL)**. Vulkan operator result:
  **591 cases / 5,185,717 scalar comparisons**, worst scaled error
  `2.38418579e-6`, tolerance `2e-5`. This is host parity evidence.
- Fresh PS5 cross-build of **both engine static libraries passed** in
  `build-completion-audit3-native-2026-11-10`. This does not verify the final
  linked title or its execution on PS5.
- Recompiled and reran the previous three defect probes against the fresh
  libraries. All report `defect_observed:false`.
- Added targeted host probes for the new MTP, streaming and cache findings.
  All four defects below were reproduced despite the maintained suite passing.

Evidence: audit summary (`results/completion-audit3-2026-11-10/audit-summary.json`),
CTest (`results/completion-audit3-2026-11-10/ctest.log`),
full test output (`results/completion-audit3-2026-11-10/LastTest.log`),
native cross-build (`results/completion-audit3-2026-11-10/native-build.log`),
initial source hashes (`results/completion-audit3-2026-11-10/source-state-start.json`),
final source comparison (`results/completion-audit3-2026-11-10/source-state-end.json`).

## 2. What is now implemented or fixed

| Area | Current evidence | Remaining work |
| --- | --- | --- |
| Partial speculative rejection | Fresh probe: prompt 4, output 6, evaluated output 5, position **9**, accepted/replayed **1/1**, IDs equal. | Native validation after deployment. |
| Full GPU QSA restore | Restored maximum absolute error **1.86264515e-8**, equal to the control. | Console GPU parity. |
| Constructor cleanup | Failed construction preserves GPU **512 MiB** and dense **32 MiB** limits. | No reproduced remaining defect on this check. |
| Batch validation/timing | Shared quant validator is used by batch and single dispatch; download timing begins after the fence wait. | GPU timestamps and clearer phase attribution. |
| GPU QSA, HC and PLE | Implementations and maintained host parity tests exist. Presets `reference`, `qsa-attention`, `qsa`, `all` exist. | A usable native selection mechanism and console A/B measurements. |
| Service | Owned generation jobs, bounded queue, cancellation, SSE and earliest stop matching exist. | UTF-8 streaming fix below. |
| Prefix reuse | Engine checkpoint reuse and bounded request/server settings exist. | Native cap makes it ineffective; see section 7. |
| Expert cache | Persistent cache, layer-local eviction, route capture and byte counters exist. | Actual quota enforcement is missing; see section 6. |
| MTP | Packer, weight loader, drafter, engine verifier and HTTP/native wiring exist. | Two defects below, independent numerical reference, real pack and measured acceptance. |
| Context/memory | Context config drives admission/state; tracked GPU hard cap and dense reservation floor exist. | CPU/checkpoint/MTP peak accounting and actual native high-water. |
| Qualification | Tool checks prompt/output counts, build/preset and accounting. | No latest-source native 2K/1,000-output result. |

Previous-probe receipts:
partial rejection (`results/completion-audit3-2026-11-10/partial-rejection.json`),
QSA restore (`results/completion-audit3-2026-11-10/qsa-restore.json`),
constructor failure (`results/completion-audit3-2026-11-10/allocation-failure.json`).

## 3. High: MTP projects only one residual stream

Source: `src/mtp_drafter.cpp:77–83`, `:328–339`;
`src/dense_compute.cpp:41–45`, `:54–57`.

The hidden projection is constructed with a one-row input/output capacity.
`form()` normalizes all residual streams but calls
`fc_hidden_->evaluate(hidden_normed_.data(), 1)`. That computes only stream 0.
The following loop reads `h + s * hidden_` for every stream, beyond the logical
output buffer for streams 1–3.

A diagnostic audit copy compares this intermediate against an independent
scalar F32 projection, with distinct residuals in the four streams:

| Variant | Computed rows | Required rows | Maximum absolute error |
| --- | ---: | ---: | ---: |
| Current source | 1 | 4 | **0.289056729** |
| Audit-only correction | 4 | 4 | **2.01918876e-8** |

Current first components were `[0.268868059, 0, 0, 0]`, while the reference was
`[0.268868059, -0.283296913, 0.289056718, -0.288294137]`.
The corrected variant is diagnostic evidence only; it was not applied to
production source or qualified as a complete MTP fix.

Implement:

1. Give `fc_hidden_` capacity for `streams_` rows and evaluate `streams_` rows,
   or project/copy each stream explicitly. Keep the embedding branch one-row.
2. Assert intermediate extents at this boundary. A mapped Vulkan allocation
   can expose padding beyond the logical buffer, so a passing sanitizer run
   does not establish that these reads are valid.
3. Add a numerical intermediate test with distinct stream inputs and a scalar
   or NumPy reference. Greedy target-output equality alone cannot test a
   drafter's arithmetic: the verifier can reject bad predictions.

Evidence: current (`results/completion-audit3-2026-11-10/mtp-projection-current.json`),
corrected intermediate (`results/completion-audit3-2026-11-10/mtp-projection-fixed.json`),
driver (`results/completion-audit3-2026-11-10/mtp_projection_probe.cpp`).

## 4. Medium: MTP commit preserves speculative cells after correction

Source: `src/mtp_drafter.cpp:238–269`.

`commit()` immediately returns success if the requested cell already exists.
The comment assumes it came from real trunk data through `sync()`, but
`propose()` also creates cells. The API has no confirmed/speculative distinction
at that early return. A corrected token therefore need not replace the draft
cell or invalidate its dependent tail.

Reproduction:

1. Sync one real cell at position 0.
2. Propose three tokens, forming speculative cells 1 and 2.
3. Observe a real trunk residual for position 1.
4. Commit position 1 with token **160**, replacing proposed token **159**.

`commit()` returns success and retains **3 cells**. Rebuilding corrected cell 1
and discarding its dependent tail should leave **2 cells**.

Track a confirmed frontier or per-cell provenance and rebuild speculative cells
from observed trunk residuals and the decided token. Invalidate all dependent
cells first. Add zero-accept, partial-accept and all-accept integration checks
that inspect drafter state, not just target output IDs.

This reproduction demonstrates stale draft state. It does not demonstrate a
wrong emitted target token; target verification remains separate.

Evidence: receipt (`results/completion-audit3-2026-11-10/mtp-commit.json`),
probe (`results/completion-audit3-2026-11-10/mtp_commit_probe.cpp`).

## 5. Medium: stop withholding can split UTF-8 streaming chunks

Source: `src/strata_engine.cpp:248–253`.

The streamer finds a complete UTF-8 boundary, then subtracts `longest_stop - 1`
bytes. That subtraction can move the release point inside a code point.

The real engine probe changes only two printable vocabulary labels in the tiny
fixture. With stop `zz`, final output is valid UTF-8 `€AUDIT_TAIL`. Its chunks
start with hex **`e282`**, then **`ac4155...`**: the euro sign is split between
events. Concatenation matches the blocking output, so the maintained
concatenation check misses this. Separately serialized SSE JSON strings need
valid character boundaries.

First compute the stop-safe byte limit, then round that limit down to a UTF-8
boundary. Check each emitted chunk with an independent strict UTF-8 decoder.
Cover stop lengths 2–4 with multibyte text, stops spanning tokens, no match,
and final/incomplete-byte policy. The maintained stop-stream case uses a
one-byte stop, which withholds zero bytes and cannot expose this bug.

Evidence: receipt (`results/completion-audit3-2026-11-10/streaming-utf8.json`),
probe (`results/completion-audit3-2026-11-10/streaming_probe.cpp`).

## 6. High for performance: the layer cache does not enforce quotas

Source: `src/expert_stream.cpp:225–229`, `:238–246`, `:366–372`.

The initial fill checks only total cache capacity. It does not enforce each
layer's quota. Once full, replacement is restricted to the requesting layer.
Early layers can consume all persistent entries; later layers with no entries
cannot take any of them. The promised retention floor is therefore absent.

Fresh synthetic replays used identical capacity for the two policies:

| Workload, three laps | Global LRU | Current partitioned policy |
| --- | --- | --- |
| 4 layers, 2 experts/layer, 4 cache entries | 0 hits; invariants pass | 8 hits; **invariants fail**; entries `[2,2,0,0]` |
| 48 layers, 10 experts/layer, 126 cache entries | 0 hits | 240 hits, but **35 layers have no entries** |

The native-shaped partitioned replay retains 10 entries in each of the first
12 layers and 6 in the next layer. The other 35 get none. Its invariant check
passes because the remainder allowance is applied to every layer rather than
enforcing one allocation of the shared remainder.

The maintained 0-to-16-hit test uses one expert per layer and **increases cache
capacity from 6 to 8 entries**. It does not establish an equal-capacity policy
gain or test quota pressure. These are synthetic cache results, not PS5 speed.

Implement:

1. Define a real per-layer allocation whose sum equals the persistent budget.
   Account for both ready entries and in-flight reservations before admission.
2. Keep excess demand in transient slots or replace an eligible entry within
   its layer. If borrowing is supported, reclaim borrowed capacity when an
   underfilled layer needs its guaranteed share.
3. Validate per-layer counts, aggregate reservations and the shared remainder.
   Add repeated multi-expert, skewed-layer, concurrent and pinned-entry cases.
4. Measure retention on real decode routes at equal bytes/capacity. Even a
   correct small per-layer LRU can thrash when its repeated expert working set
   exceeds its quota; admission policy still needs evidence.

Evidence: replays (`results/completion-audit3-2026-11-10/cache-partition.json`),
probe (`results/completion-audit3-2026-11-10/cache_partition_probe.cpp`).

## 7. Native prefix cache cannot pass its current size guard

This is a source/configuration finding, supported by a host footprint check;
it is not a native runtime measurement.

The title uses context **32,768** and caps prefix checkpoints at **512 MiB**
(`app/strata/engine_thread.cpp:233–242`). Before storing a checkpoint,
`StrataEngine` checks `session_.checkpoint_bytes()` against that cap.
`checkpoint_bytes()` includes every QSA state's **whole configured buffer**,
independent of actual prompt length. `QsaState::snapshot()` also copies its
full-capacity KV arrays.

Using the geometry in the saved native model plan, the QSA term alone is
**1,668,354,096 bytes**, above the **536,870,912-byte** cap. Thus a short prompt
also cannot populate this cache. Enabling the variable/request does not make
prefix reuse useful in the current title configuration.

Implement compact active-prefix snapshots, or explicitly admit a larger full
checkpoint from the shared memory budget. Include old-plus-new replacement
peak, restore scratch, cached token IDs and MTP CPU state. Do not simply raise
the cap without native memory admission. Verify repeated short prompts at the
actual 32K configured capacity produce cache hits and equal output IDs.

Evidence: footprint check (`results/completion-audit3-2026-11-10/prefix-capacity.json`),
probe (`results/completion-audit3-2026-11-10/prefix_capacity_probe.cpp`).

## 8. Remaining deployment, performance and evidence gaps

1. **Native feature selection.** The title reads `STRATA_GPU_PRESET`,
   `STRATA_MTP_PACK` and `STRATA_PREFIX_CACHE`, but the checked title launcher
   passes null arguments and provides no environment/config transfer.
   Setting a host shell variable is not demonstrated to configure a separately
   launched console title. Add a title-visible config file, supported launch
   arguments, or explicit build presets; publish effective settings in health
   and receipts. The default GPU preset remains `reference`.
2. **Final title and console validation.** The fresh cross-build covers engine
   archives only. The newest saved deployment manifest still names eboot
   `3d25c26016d2e41028cbde95d10c803dea8b903e81b65ae354f4d73bdafe42e4`
   (50,443,077 bytes), whose app-source hash differs from this review's source.
   It does not establish deployment of these new features. Live console state
   was deliberately not queried.
3. **Real MTP readiness.** Only synthetic tiny F32 packs were exercised here.
   A real draft pack, independent BF16/numerical parity, native memory
   admission, draft acceptance and net throughput remain unverified. Native
   MTP warms from the final retained prefill window and has its own bounded
   cell history; evaluate its effect on acceptance. DFlash remains absent.
4. **Profiler meaning.** `storage_ms` sums elapsed read calls across workers;
   it can overlap trunk/GPU work and exceed elapsed wall time. It is not a
   disjoint blocked-I/O phase. The “all four are disjoint” comment in
   `strata_engine.hpp` is misleading. Draft-pack reads use separate uncounted
   sources, so trunk read/cache counters do not describe total MTP I/O.
5. **Execution overhead.** Expert and GDN command batching exists, but general
   device views, shared scratch, cross-stage command chaining, fewer CPU
   boundaries and reusable command plans remain incomplete. GPU QSA still
   mirrors CPU state. GPU presets are candidates until native timing shows a
   gain; moving a small operation to a new dispatch can add overhead.
6. **Native I/O/cache evidence.** Capture real decode routes and physical I/O
   behavior. Route capture currently starts before prefill, so its bounded
   trace may fill before the decode interval of interest. Logical model bytes
   are not automatically physical SSD reads.
7. **Qualification.** No latest-source native run demonstrates the requested
   decode/prefill targets. The qualification tool still needs explicit
   speculation selection and interval-rate evidence for MTP comparisons.

The last saved long native diagnostic remains **0.710573 decode t/s** and
**2.133191 prefill t/s**, with a **13-token prompt and 1,000 forced outputs**.
It predates this implementation and is not the required 2K qualification or a
current measurement. Its 2,811,920 dispatches and 1,366,730 submits/waits show
why dispatch/CPU-boundary work deserves measurement. No measured multiplier
can yet be assigned to the new fixes, and they do not guarantee Linux parity.

## 9. Repair and qualification order for the next agent

1. Fix sections 3–6 and add the targeted numerical/state/UTF-8/quota regression
   cases. Fix or explicitly disable the ineffective native prefix-cache setup.
2. Make the native configuration mechanism usable and report its actual
   settings, including cache policy/capacity and draft-pack identity.
3. Rebuild and link the title from the tested source. Preserve its source,
   dependency and eboot hashes. Deploy only when console work is available;
   preserve the user's existing application and never overwrite ProsperoStore.
4. Start with short native parity/health checks, then compare `reference`,
   `qsa-attention`, `qsa` and `all` on identical model/input/sampling/cache
   policies. Use real route and phase evidence to select the next optimization.
5. Qualify **2,048 prompt tokens and 1,000 actual output tokens**, with at
   least three complete comparable runs and interval stability. Declare EOS
   suppression and also test ordinary EOS/stop chat. Record output IDs,
   model/build/settings, memory high-water, reads and submits/waits.
6. Compare MTP off/on only after numerical/state fixes and a real pack are
   ready. Include draft I/O, warmup, rollback and head costs. Combine only
   configurations that improve the same measured workload with parity intact.
7. Extend selected tests to 8K and at most 32K total context with output
   headroom. **Do not prefill 128K.** Two-SSD work remains a later phase.

The reproducible host probes are driven by
`run_probes.py`.
Its MTP correction is an isolated diagnostic, not a production patch. The
PS5 was left untouched for this review.
