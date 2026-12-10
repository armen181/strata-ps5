# Linux-parity performance work: implementation status

Last updated: 10 November 2026. Companion to
[LINUX_PARITY_PERFORMANCE_REQUIREMENTS_2026-11-10.md](LINUX_PARITY_PERFORMANCE_REQUIREMENTS_2026-11-10.md).

This record states, requirement by requirement, **what was changed, what test
covers it, and whether it has been run on the console.** A requirement is only
marked `done` when a host test covers the change; nothing here claims a native
speed result.

## Update, 10 November 2026 (later): first console measurements

Record: `results/perf-2026-11-10/README.md`.
The changes below were measured on the console; nothing here reaches Linux
parity.

- R01: profiled on the console. Decode is storage-bound (54 of 74 s waiting
  for expert reads); prefill was CPU-bound in QSA attention.
- R03: the dense ledger's 16 MiB-per-pending-matrix floor clamped the head to
  one tile, so the 338 MB head was re-read every token. Fixed (1 MiB floor,
  64 MiB per-matrix bound); 0.64 → 0.94 decode t/s.
- R04: the memory plan ignored `expert_staging_mib`; it now grants the request
  up to what fits (2,016–2,043 slots, ~3 GB). 0.98 → 1.37 decode t/s.
- R06 (partial): `expert_group` evaluates every ready expert in one submission.
- R11 (partial): `prefill_layer_major` runs a prompt chunk layer by layer;
  2K-prompt prefill 683 s → 252 s together with `cpu_workers`.
- R16: `io_workers` was overwritten by a later default; fixed. 8 readers are
  best on the console (4: 0.94, 8: 0.98, 1: 0.73 decode t/s).
- Storage: the console filesystem gives 0.7–0.9 GB/s for expert-sized reads
  and collapses with concurrent readers on one device (`readbench-*`).

## Evidence labels

- **host test** — built and run on this workstation. Not console throughput.
- **console receipt** — produced by the PS5. Named with its build id.
- **not measured** — no number exists.

## Summary

| Requirement | Status | Host test | Console |
| --- | --- | --- | --- |
| R01 profile and read accounting | done | `profile`, `engine-accounting`, `validate-native` | not measured |
| R02 honest route/read counters | done | `expert-stream`, `engine-accounting`, `validate-native` | not measured |
| R03 dense inventory and planned residency | done | `dense-inventory`, `session-trunk` | not measured |
| R04 byte-budgeted expert tier | done | `expert-stream` | not measured |
| R05 contiguous pack and overlap | partial | `expert-stream` | not measured |
| R06 asynchronous device execution | not implemented | — | — |
| R07 GPU residual graph and MoE reduction | partial | `vulkan-operators`, `session-trunk` | not measured |
| R08 specialized quantized kernels | not implemented | `vulkan-operators` (generic path) | not measured |
| R09 authoritative device QSA + compressed KV | partial | `qsa-state`, `qsa-numpy-reference` | not measured |
| R10 fused GDN projections | partial | `vulkan-operators` | not measured |
| R11 large-batch prefill | not implemented | — | — |
| R12 DFlash2 | not implemented | — | — |
| R13 MTP bridge confirmation | done | `mtp-drafter` | not measured |
| R14 approximate route policy | done | `approximate-route` | not measured |
| R15 phase-aware memory admission | partial | `memory-plan` | not measured |
| R16 bounded reader workers | done | `expert-stream`, `title-config` | not measured |
| R17 effective settings and manifest | done | `title-config`, `capabilities`, `qualification-tool` | not measured |
| R18 dual-SSD comparison | deferred | — | — |

The capability report in `/health` computes this table from the running build
(`src/capabilities.cpp`), so a receipt cannot cite a requirement this build does
not have. A `not_implemented` entry is a refusal, not a plan.

## R01 — profiling that explains the critical path

**Change.** `Profile` (`include/ps5_native/profile.hpp`, `src/profile.cpp`) with
three levels: `off` (every entry point returns immediately), `counters`
(counters and interval totals), `phases` (also latency samples). A request may
override the title setting with `"profile": "off" | "counters" | "phases"`, and
`/health` publishes the configured level.

Reported per request, as one embedded JSON object under `strata.profile`:

- intervals `request.total`, `request.prefill`, `request.decode`,
  `engine.trunk_s`, `engine.head_s`, `gpu.busy_s`, `gpu.fence_wait_s`,
  `storage.reader_s`;
- counters `cache.*`, `model.read_bytes`, `gpu.submits/waits/dispatches`,
  `head.evaluations`;
- latency series (`p50`, `p95`, `max`) for `expert.service_s`;
- `intervals_overlap`, `thread_cpu_available`, `thread_cpu_seconds`,
  `omitted_series`.

**GPU timestamps.** `VulkanCompute` now queries the queue's `timestampValidBits`
and `timestampPeriod`, creates a two-query pool when both are usable, and reads
the pair after the fence. A wrap during a submission is handled from the valid
bit count. When timestamps are unavailable, the reason is carried in
`strata.gpu_timestamps.unavailable` and `/health`; `gpu_busy_s` is never reported
as zero shader time. `VulkanStats` keeps `gpu_busy_s` and host `wait_s` as
separate fields on purpose.

**Honesty.** Intervals recorded by reader workers are not sequential; the
receipt says `intervals_overlap: true` and no total is presented as a share of
wall time. `storage.reader_s` sums reader-thread durations and overlaps
`request.total`.

**Test.** `tests/test_profile.cpp` (`profile`): off is a true no-op, counters
does not retain samples, nested scopes are reported as overlapping, percentiles
are ordered, `json(cap)` is bounded and counts omissions, and a recorded interval
never exceeds the wall time that contains it.

`tests/test_engine_accounting.cpp` asserts a profiled request produces the three
required intervals, is one JSON line, and does not change the token stream.

**Limit.** No console profile exists yet. The `wait_ms` share of wall time in the
saved native receipts (9.46 %) was measured before this change.

## R02 — cache/read evidence repaired before any cache tuning

**Defect.** `try_submit()` incremented `misses`, `miss_bytes` and the route trace
*before* slot admission could fail, so a refused request looked like a read. The
independent probe recorded 20 failed admissions as 20 misses and 20 route records
with 0 bytes read (`results/completion-audit4-2026-11-10/cache_backpressure.json`).

**Change.** `ExpertCacheStats` now separates, each with exactly one incrementing
site:

```text
lookups  ready_hits  pending_joins  admission_success  admission_backpressure
read_started  read_completed  read_failed  requested_bytes  miss_bytes
logical_routes  distinct_demands  evictions  cancellations  peak_queue_depth
prediction_submitted/hits/unused/completed/canceled/failed/bytes
```

- A refused admission increments `admission_backpressure` only. It starts no
  read, adds no byte and records no miss, so a retry cannot duplicate anything.
- `miss_bytes` is counted **after** a read completes; `requested_bytes` is what
  the admitted misses asked for, so a short read shows up as a difference.
- Route capture moved out of the read path entirely: `record_routes()` is called
  once per token/layer by `MoeCompute` at routing time, before any cache
  interaction. `route_trace` is therefore the model's demand, not a read log.
- Each record now carries the phase: `(phase << 36 | rank << 32 | expert << 16 |
  layer)`. The engine sets phase 0 for prefill and 1 for decode, so a trace that
  starts before prefill cannot label prompt traffic "decode".
- Cache events are a second, optional stream (`cache_events` request field, or
  the title setting `cache_event_entries`) packed as
  `(sequence << 36 | event << 32 | expert << 16 | layer)`.

**Test.** `tests/test_expert_stream.cpp` (`expert-stream`) adds:

- `backpressure_is_not_a_miss` — 20 refused admissions on a one-slot stream
  produce 20 backpressure events and **zero** extra misses, bytes or reads; the
  one admitted request completes exactly one read.
- `cache_events_separate_from_routes` — lookups, a ready hit, two completed reads
  and one eviction are recorded as events while the route trace stays empty.
- The route-trace case now asserts one record per logical route, in call order,
  carrying the phase and rank, and that the cap is a hard bound.

`tests/test_engine_accounting.cpp` asserts `cache_logical_routes` equals the
trace length, every record's layer/expert/rank is in range, both prefill and
decode phases appear, `read_completed <= misses`, `miss_bytes <=
requested_bytes`, and `admission_success == misses`.

`ExpertStream::validate()` enforces the same invariants at runtime.

**Limit.** The existing replay tooling still consumes the old 63-bit packed form
for saved traces; new traces use the phase/rank layout. They are not
interchangeable, and a saved trace is labelled with the layout it was captured in.

## R03 — dense inventory and deliberate full residency

**Defect.** A matrix was resident only when the whole matrix fit the granted
tile; otherwise every `project()` reread every tile, with no retained partial
matrix. The 4 GiB aggregate budget did not mean the matrices were resident, and
constructor order decided who won.

**Change.**

- `enumerate_dense_matrices()` (`src/dense_inventory.cpp`) walks the model's
  tensor index and reports every 2-D matrix with name, category (head, embedding,
  router, shared_expert, hc, qsa, gdn, ple, other), type, shape, stride, payload
  bytes, storage conversion and a per-token stream cost.
- `plan_dense_placement()` settles residency for the whole model at once by
  benefit per byte, with exact integer comparison and a deterministic tie break
  (category rank, then name). Head and embedding are admitted first. A matrix
  larger than the per-matrix tile is streamed with that reason recorded; the head
  is admitted as a whole up to two head-segment budgets.
- `DenseCompute` takes an optional `DensePlacement`: the plan decides whether it
  asks for the whole matrix or a bounded tile, and the actual outcome is logged.
  A planned-resident matrix that could not be allocated whole reports
  `resident: false`, and `DensePlacementLog::summary_json()` reports
  `agrees: false` with the names.
- `/health` publishes `dense_inventory` and `dense_placement` summaries.

**Test.** `tests/test_dense_inventory.cpp` (`dense-inventory`): oversized
matrices stream with a reason; the head wins the only slot over a later matrix;
tie-breaking is independent of enumeration order; an unplanned inventory decides
nothing; the bounded JSON honours its cap and counts omissions; the placement log
reports disagreement instead of assuming agreement.

`tests/test_session.cpp` (`session-trunk`) adds a planned session on the real
trunk fixture: every matrix is decided, the head is planned `head` and is
resident after allocation, the placement summary says `agrees: true`, and a
second head projection performs zero steady-state reads.

**Limit.** The real model is not on this host, so the real geometry's plan has
not been printed. The first console run with `planned_dense_residency = 1` will
publish it in `/health`.

## R04 — byte-budgeted expert tier with size classes

**Change.** In `ExpertStream`:

- `cache_bytes` is a persistent **payload** budget enforced in addition to the
  slot count. An entry is admitted only when its payload fits alongside the
  entries and reservations already made; a replacement is checked against the
  post-eviction figure.
- `ExpertSlotClass` gives the staging arena one class per distinct layer payload
  size. A demand takes the smallest free class that can hold it, so a small layer
  does not pay the largest layer's size. An explicit class list that cannot hold
  the largest layer is refused. `arena_bytes` and `classes` are reported
  separately from `cache_payload_bytes`, because the arena is an allocation and
  the payload is what is retained.
- Victim selection requires the victim's class to hold the demand's payload;
  without that check a small slot could be written past its allocation (found by
  an ASan build during this work).
- `expert_cache_mib` and `expert_staging_mib` select the budgets from
  `engine.conf`; `expert_cache_policy = global|partition` selects the policy.

**Test.** `tests/test_expert_stream.cpp` (`expert-stream`, `byte-budget-cache`
group): a budget of `small + large - 1` retains exactly the small entry; room for
both retains both and reports an arena smaller than "every slot at the largest
size" with at least two classes; a class too small for the largest layer is
refused; the best-fit choice is exercised.

**Limit.** No capacity sweep on the console. 256 MiB / 512 MiB / 1 / 2 / 3 / 4
GiB remain experiment points to be admitted, not claims.

## R05 — contiguous pack and read/compute overlap (partial)

**Implemented.** Bounded predictive admission (`ExpertStream::predict`,
`cancel_predictions`, `predict_ahead`, `predict_reserve_slots`). A prediction
starts a read early and may admit the entry to the cache; it never changes
routing, weights or which experts compute, and it cannot use the reserved demand
slot. Cancelling a prediction releases its slot and its cache reservation.
`prediction_submitted/hits/unused/canceled/failed/bytes` are reported, with
predicted bytes kept out of `miss_bytes` so "avoided bytes" cannot be inflated.

**Not implemented.** The derived contiguous expert pack (gate/up/down for one
expert as one blob), and a trunk driver that actually generates route hints.
`io_depth` and `demand_ahead` are parsed, and reported as recorded-but-not-applied
in `/health` rather than silently ignored.

**Test.** `tests/test_expert_stream.cpp` (`prediction_hints`): a predicted expert
is read once and the later demand adds no read; the used prediction is counted as
a hit; a prediction cannot consume the reserve slot; cancelling releases the slot
and the demand still succeeds.

## R06, R07, R08, R09, R10, R11, R12, R15 — partial or absent

These are reported by the capability report. Concretely:

- **R06**: every projection is a synchronous submit-and-wait; `VulkanCompute`
  owns one command buffer and one fence. No asynchronous executor, no device
  views, no completion ownership. Not started.
- **R07**: the residual `[token, stream, hidden]` and the MoE aggregation stay on
  the host. `gpu_hc` moves the three boundaries only.
- **R08**: `quant_rows` / `quant_rows_tiled` remain the only quantized kernels.
  No packed multi-row kernel, no Q8 activation, no head microbenchmark on the
  console.
- **R09**: the CPU FP32 QSA cache is authoritative; `kv_format` is `fp32`. No K8V4.
- **R10**: GDN recurrence is on the device; QKV/z/alpha/beta remain separate
  synchronous projections.
- **R11**: prefill still uses the bounded window executor (`max_tokens = 32`).
  No `PrefillExecutor`.
- **R12**: DFlash2 is absent. Selecting it is refused, not approximated by MTP.
- **R15**: one ledger; no phase-aware loan of prefill scratch to a drafter.

## R13 — MTP accepted-bridge confirmation

**Defect.** After an accepted draft batch, `mtp_resync` synced from `draft_base`
without first confirming the cell at `draft_base - 1`. That cell could remain
speculative, so later drafts chained from a residual the trunk did not produce.
Three tiny-fixture requests with 12 resyncs left 12 unconfirmed bridges.

**Change.** `MtpDrafter::confirm_bridge(cell, token)` rebuilds that cell from the
retained trunk row and the token the trunk emitted there, refusing when the row
or token is unavailable and never fabricating a cell. The engine calls it at the
start of every resync. Two counters are published: `mtp_bridge_confirmations`
(resyncs that had to rebuild the bridge) and `mtp_unconfirmed_cells` (the worst
number of speculative cells *below the next window base* after a resync, which
must be zero) plus `mtp_trailing_cells` (the trailing chain the last `propose()`
left, bounded by the draft width).

**Test.** `tests/test_mtp_drafter.cpp` (`mtp-drafter`) asserts
`unconfirmed_cells == 0` after every resync and `trailing <= 4`. Removing the
`confirm_bridge` call makes the suite fail with "a resync left a speculative cell
below the next window base" — this was checked, not assumed.

**Limit.** No measured net speed gain. The saved console MTP-on/off pair (0.635
versus 0.344 t/s) was measured on an earlier build and is unchanged by this fix.

## R14 — the approximate route policy as a distinct mode

**Change.** `apply_entry_cap()` and `apply_tail_skip()` (`src/moe_compute.cpp`)
transcribe the archived kernel and patch:

- **entry cap** — keep the first K entries, then the `cap - K` highest-weight
  later entries; every other entry is *redirected* to a kept expert's ID with
  weight 0 (not zeroed in place), matching `ecap_redirect`.
- **rank fold** — the redirect target walks `(fold + attempt) % count` and takes
  the first candidate whose carried rank is `<=` the dropped entry's rank.
- **tail skip** — an expert routed only at rank `>= R` in every row of the window
  and not cache resident is skipped: weight 0 in every row, IDs kept, **no
  renormalisation** of the others.

Order matters and is preserved: cap (rewriting IDs) first, then tail skip over
the rewritten window. The policy refuses windows larger than 8 rows and a cap
outside `K < cap < rows`, like the archive. `MoeCompute` applies it and skips
zero-weight entries when building read jobs, so a dropped entry costs no read.

**Visibility.** `route_policy` (`full` or `approximate-tail-R-cap-C[-fold]`),
`route_approximate_dropped` and `route_tail_skipped` are in every response;
`route_tail_rank`, `verify_entry_cap`, `verify_rank_fold` are title settings and
a request that tries to set them is refused by name, because they change session
construction. `/health`'s capability report reports the mode and refuses an
exactness claim.

**Test.** `tests/test_approximate_route.cpp` (`approximate-route`): off is a
byte-for-byte no-op (cap 0, cap == k, cap == window, tail rank 0); 864
window/rank/fold/seed cases match an independent transcription of the archived
kernel byte for byte (IDs and weights); tail skip keeps a weight when an expert
appears once at a low rank, skips a high-rank-only expert, does not renormalise,
exempts a resident expert, and refuses out-of-bound windows and ranks; the label
is explicit.

**Limits.** No quality report on held-out tasks. The archived kernel's own 3/4
quality screen and arithmetic failure carry forward as limits, not evidence that
a workload is safe.

## R16 — workers as overlap, not utilisation

`io_workers` is parsed (0..32) and sets the expert reader count; `/health`
publishes it with the capability report. No worker/affinity sweep exists, and no
claim is made that more readers help.

## R17 — reproducible settings and manifests

- `TitleConfigParse` returns the config, the applied keys, the unsupported keys
  and the notes. Unknown keys, out-of-range values and values this build cannot
  honour are three different reports.
- `/health` publishes every effective setting (`config_profile`,
  `planned_dense_residency`, `expert_cache_mib`, `expert_staging_mib`,
  `expert_cache_policy`, `io_workers`, `io_depth`, `demand_ahead`,
  `route_tail_rank`, `verify_entry_cap`, `verify_rank_fold`), the memory plan,
  the dense inventory and placement summaries, the GPU timestamp state, and the
  capability report.
- `tools/qualify_native.py` gains `--expect-prompt-tokens` (exact count, not a
  minimum), `--profile`, `--route-trace`, `--cache-events`,
  `--expect-route-policy`, and records `route_policy`, `profile` and
  `gpu_timestamps` per run. It fails a receipt whose profile lacks the three
  required intervals, whose GPU timestamps claim support without a period, or
  whose timestamps are unsupported without a reason.
- `tools/validate_native.py` requires the new health fields and checks the
  capability report covers all 18 requirement ids.

**Test.** `title-config`, `capabilities`, `qualification-tool`, `validate-native`.

## R18 — dual-SSD

Deferred, as the requirement orders. Nothing was done.

## What is still missing for parity

1. **No console measurement of any change above.** Everything here is host-tested.
   The first native receipt from this build is the next step.
2. **R06/R08** are where the saved 178.5 ms/head-evaluation and the submits-per-
   token figure live. Neither has an implementation yet, so no amount of cache
   work can reach a 25 ms/output budget.
3. **R11** blocks any prefill claim above the window path.
4. **R12** blocks a comparison against the saved Linux **18.2 t/s** fixture,
   which used DFlash2 and K8V4.
5. **R14** blocks a comparison against the saved **39.9 t/s** result, and its
   quality gate is not passed.

## Reproducing the host result

```sh
# Host build: find_package(Vulkan) needs Vulkan_INCLUDE_DIR (PS5_NATIVE_VULKAN_INCLUDE_DIR
# is read only by the PS5 target build). Three tests need numpy in the chosen Python.
cmake -S ps5-native -B ps5-native/build-parity -DPS5_NATIVE_VULKAN_OPERATORS=ON \
      -DCMAKE_BUILD_TYPE=Release -DVulkan_INCLUDE_DIR=$PWD/ps5-native/build-deps/Vulkan-Headers/include \
      -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build ps5-native/build-parity -j "$(nproc)"
ctest --test-dir ps5-native/build-parity -j 8
```

Release: **40/40 pass**. ASan/UBSan (`-DPS5_NATIVE_SANITIZERS=ON`,
RelWithDebInfo): **40/40 pass**. Host device for the GPU operator suite: Intel
Arc MTL, 591 operator cases, 5,185,717 comparisons, worst scaled error
`2.38418579e-6`, tolerance `2e-5`. That device is not the PS5.
