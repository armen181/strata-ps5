# Native PS5 Strata: fourth-audit fixes

10 November 2026. This records the work done in response to
[the fourth audit](strata-missing-audit-4.md). The audit itself is unchanged.

**All four findings are implemented. The dashboard now reports the context the
engine actually admits, the MTP packer refuses an incomplete or unexpected fetch
by name, the MTP drafter is admitted against the GPU headroom the plan leaves and
publishes its size, cell state and pack provenance, and the console checklist
names the field `/health` really emits. A fresh title was linked from this
source; it has not been deployed or run on a console.**

Host validation only. No console was contacted. The Linux engine was not
modified. Evidence is under
`results/audit4-2026-11-10/`.

## 1. Validation

- Fresh Release/Vulkan build in `build-completion-audit2-2026-11-09` and
  ASan/UBSan in `build-audit2-sanitize-2026-11-09`.
- **35/35 maintained CTest suites pass in both builds** (the MTP and memory-plan
  suites gained checks; no suite count changed).
- Fresh PS5 cross-build of the engine libraries, and a linked title from this
  source: eboot sha256
  `6d2eedb8c2927539187915b6a5c5fc1242c30f48ed862bb05c6f045af7e97be6`,
  **50,712,949 bytes**. Build receipt:
  `.cache/engine-build/kit/dist/PPSA99584/build-manifest.json`. Not deployed.
- The audit's own packer probe now reports `packer_refused: true`
  (`results/audit4-2026-11-10/packer_completeness.json` and its `.py` driver,
  rerun after the fix).

## 2. Medium: one context value for engine, `/health` and dashboard

Source: `app/strata/engine_thread.cpp`, `app/strata/strata_live.{h,cpp}`.

The settings file lives in `/data`, which a title can only open after `open_data()`
runs on the engine thread. `strata_live_begin()` is called from
`strata_start_engine()` before that thread starts, so it could only pass the
compiled default. Reading the file earlier is not an option: `open_data()` may
wait for the HEN for up to ten seconds and must not block the UI thread.

Change:

- `strata_live_begin()` keeps the compiled default, so the dashboard still shows
  `Loading` immediately.
- New `strata_live_context(uint32_t)` replaces that value from the engine thread
  once the file has been parsed. `run()` calls it with `config.context_tokens` —
  the same variable that drives the session — so the dashboard, `/health` and
  admission cannot diverge.
- The local `g_context` placeholder from the previous round is gone; the begin
  call uses `kContext` directly and the override is explicit.

Evidence: the ordering is now one assignment from one variable
(`app/strata/engine_thread.cpp:222`), and `strata_live_begin` no longer depends on
a value written later. The design already prefers `status_.context` when non-zero
(`app/strata/strata.cpp:319–320`), so the displayed value is the admitted one.

Not tested by execution, because the title-only path does not build on the host;
the parser and the plan are host-tested, the plumbing is a single assignment.

## 3. Medium: the packer refuses an incomplete or unexpected fetch

Source: `ps5-native/tools/pack_mtp_native.py`.

Before: the completeness check covered `Q8 + F32 + EXPERTS` but not the router,
and every unrecognised name fell through to `continue`. A fetch missing
`mtp.layers.0.mlp.gate.weight` packed 27 tensors and failed only when the title
started.

Change:

- `expected_names()` enumerates **every tensor the loader reads**: the nine Q8
  projections, the five F32 constants, the two expert tensors, the router and the
  eleven hyper-connection tensors (28 total).
- `missing` is computed from that set, so any absent tensor is named.
- `SKIP` is an explicit set of exactly the three indexer tensors; any other name
  in the fetch is rejected as unexpected.
- The loop classifies every name; an unclassified name is an internal error
  rather than a silent drop.
- A final count check asserts the pack holds 28 tensors.
- Shape expectations now include the hyper-connections and the
  `[1][hidden]` shared-expert gate, so a transposed or wrong-width tensor is
  caught at pack time.

Evidence: `tests/test_mtp.py` drops each of the 28 tensors in turn and asserts a
refusal naming it, adds a bogus tensor and asserts a refusal, and checks the
provenance hash is 64 hex characters and stable across two identical fetches.
The audit's probe went from `packer_refused:false, tensors_written:27` to
`packer_refused:true`.

## 4. Medium for deployment: MTP is admitted and published

Source: `src/mtp_drafter.cpp`, `include/ps5_native/mtp_drafter.hpp`,
`src/memory_plan.cpp`, `app/strata/engine_thread.cpp`.

Before: `enable_mtp` constructed the drafter without consulting any budget, and
nothing reported its memory or the reason a load failed.

Change:

- `MemoryPlan::gpu_unreserved_bytes` is the GPU limit minus the categories the
  trunk itself reserves (resident dense, staging, head and the opt-in GPU
  stages). It is computed once in the plan and published in the plan JSON.
  `memory-plan` asserts that it never exceeds the limit, that
  `limit − unreserved` equals exactly those categories, and that the real
  geometry leaves at least 256 MiB of headroom.
- `MtpDrafter::Config::resident_budget` is checked **before** the large
  allocations. The bound is
  `18 × matrix_budget + expert_stage_budget + qsa_state_buffer_bytes(context)`
  where 18 is the number of dense matrices the drafter builds (six direct, eight
  hyper-connection, four MoE) — an upper bound, since each matrix may hold at
  most one tile. A drafter above the budget is refused with both numbers.
- The title sets `resident_budget` from the plan's headroom, so MTP is admitted
  only if the trunk left room for it.
- The drafter publishes `pack_bytes()` (on-disk shard sizes),
  `planned_resident_bytes()`, `state_bytes()` and `source_sha256()`.
- `/health` publishes `mtp_error`, `mtp_pack_bytes`, `mtp_state_bytes`,
  `mtp_resident_bytes`, `mtp_resident_budget` and `mtp_source_sha256`, so a
  receipt taken from `/health` alone can tell "requested and refused, with the
  reason" from "never requested".

**Provenance, not a payload hash.** `mtp_source_sha256` is the packer's hash over
the fetched tensors' own SHA-256 values — the same convention
`tools/mtp_pack.py` writes for the Linux engine. It names the checkpoint tensors
behind the pack without hashing hundreds of megabytes at startup. It is not a
checksum of the pack file.

Evidence, host tiny fixture:

| Figure | Value |
| --- | ---: |
| `pack_bytes` | 2,373,856 |
| `planned_resident_bytes` | 218,435,652 |
| `state_bytes` | 331,844 |
| `source_sha256` length | 64 |
| Budget one byte below the need | refused, message names the budget |
| Budget exactly at the need | accepted |

For the real geometry (hidden 2560, 48 layers, 12 QSA) with the synthetic
16 GiB pool the plan leaves about **7.30 GB** (7,302,096,848 bytes) unreserved on
the GPU pool, well above the drafter's bound, so admission is expected to pass on
a console of that size. That is a plan computation, not a console measurement.

## 5. Low: the console checklist names the field `/health` emits

`docs/CONSOLE_VALIDATION.md` said to confirm `gpu_preset`; `/health` publishes
`preset`. Corrected. The guide also now lists the new MTP fields so the console
step checks them.

## 6. What is still open

1. **Console validation** of the linked title. Nothing in
   [docs/CONSOLE_VALIDATION.md](docs/CONSOLE_VALIDATION.md) has been run.
2. **Real MTP pack and acceptance.** Only the tiny pack is exercised. Building
   the pack from the BF16 checkpoint, native acceptance and net throughput are
   unmeasured. DFlash2 is absent.
3. **Compact prefix snapshots.** The prefix cache is still refused when a
   checkpoint cannot fit; that is the documented behaviour, not a working cache.
4. **Cache-policy evidence.** Quotas are correct; the cyclic replay shows zero
   hits for both policies. Retention on real decode routes is a measurement.
5. **Qualification.** No latest-source 2K/1,000-output run with three repeats.

The running console title was not rebuilt, deployed or restarted for any of the
work recorded here. One new eboot was linked and is described above.
