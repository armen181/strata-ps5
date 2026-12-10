# Native PS5 Strata: third-audit fixes

10 November 2026. This records the work done in response to
[the third audit](strata-missing-audit-3.md). The audit itself is unchanged; this
is the implementation and evidence record beside it.

**All four reproduced defects are fixed and covered by maintained tests. The
prefix-cache configuration that could never admit a checkpoint is now refused
explicitly instead of being switched on and never hitting. The title's settings
no longer depend on a shell environment: a `key = value` file under `/data` is
read at startup and the effective values are published in `/health`. A fresh
title was linked from this source; it has not been deployed or run on a
console, and no native number is claimed.**

Host validation only. No console was contacted, restarted or benchmarked. The
Linux engine was not modified. Evidence is under
`results/audit3-fixes-2026-11-10/`.

## 1. Validation

- Fresh Release/Vulkan build in `build-completion-audit2-2026-11-09`, and the
  same source under ASan/UBSan in `build-audit2-sanitize-2026-11-09`.
- **35/35 maintained CTest suites pass** in both builds (34 previous + the new
  `title-config` suite).
- Fresh PS5 cross-build of both engine static libraries in
  `build-completion-audit3-native-2026-11-10`.
- A fresh title was linked from this source:
  eboot sha256 `cf23a6430f0c4508ecd0054cf1ddf0b45cfa8c254c8ba55fd00ba3d36a54f035`,
  **50,704,549 bytes**
  (manifest (`results/audit3-fixes-2026-11-10/title-build-manifest.json`)).
  This is a build receipt, not a deployment or a console result.
- The audit's own probes were recompiled against the fixed libraries and rerun:
  `mtp-commit`, `streaming-utf8`, `cache-partition`, `prefix-capacity`. The
  projection probe embeds a private copy of the drafter, so its replacement
  evidence is the maintained `mtp-drafter` numeric check (§2).

## 2. High: the MTP hidden branch now projects every stream

Source: `src/mtp_drafter.cpp`. `fc_hidden_` was built with a one-row capacity and
called as `evaluate(..., 1)`, so only stream 0 was projected while the residual
add read `h + s * hidden` for all four streams — beyond the logical output
buffer for streams 1–3.

Change:

- `fc_hidden_` is constructed with `streams_` rows and evaluated with `streams_`
  rows. The embedding branch stays one row, and every other projection is still
  one row.
- `Config::keep_hidden_projection` keeps a copy of the last `fc_hidden` output
  for a numerical test; inference never reads it.
- `mtp-drafter` now compares the drafter's own output against an FP64 scalar
  reference over the pack's real weights, with distinct residuals in every
  stream.

Evidence, host, tiny fixture:

| Variant | Maximum absolute error |
| --- | ---: |
| Before the fix | **0.319603** |
| Fixed | **2.98023224e-08** |

The "before" row is the value the maintained test reports when the one-row call
is reinstated; it was measured to prove the test catches the defect, then the
fix was restored. No production source was left in the broken state.

## 3. Medium: a corrected token replaces a speculative cell

Source: `src/mtp_drafter.cpp`, `commit()`. The early return treated any existing
cell as confirmed, but `propose()` also creates cells. A corrected token
therefore left the speculative cell and its dependent tail in place.

Change:

- Cells now carry per-cell provenance (`cell_confirmed_`, `cell_token_`).
  `sync()` forms confirmed cells; `propose()` forms speculative ones.
- `commit(cell, token)` is a no-op only when the cell is confirmed **and** holds
  the same token. Otherwise it drops every cell at and above `cell` — including
  the speculative one — and rebuilds `cell` from its observed trunk residual.
- A `confirmed(position)` accessor exposes the state for tests.

Evidence: the audit's probe recompiled against the fixed library
(receipt (`results/audit3-fixes-2026-11-10/mtp-commit.json`)):

| Observation | Before | After |
| --- | ---: | ---: |
| Cells before the corrected commit | 3 | 3 |
| Cells after | 3 | **2** |
| `defect_observed` | true | **false** |

The maintained test also repeats a confirmed commit and asserts it changes
nothing.

## 4. Medium: a stop window no longer splits UTF-8

Source: `include/ps5_native/utf8.hpp`, `src/strata_engine.cpp`. The release point
was `utf8_complete_prefix(text) - (longest_stop - 1)`, a byte subtraction that
can land inside a multi-byte character.

Change:

- `utf8_boundary_at_or_below(text, limit)` returns the largest code-point
  boundary at or below a limit, stepping back over continuation bytes.
- `utf8_releasable(text, hold)` is the whole policy in one inline function:
  subtract the stop window, then round down to a boundary.
- `StrataEngine` uses that function, so every emitted chunk is whole code points.

Evidence: the audit's probe recompiled against the fixed library
(receipt (`results/audit3-fixes-2026-11-10/streaming-utf8.json`)). Text is
`€AUDIT_TAIL`, stop `zz`:

| Chunk | Before | After |
| --- | --- | --- |
| 0 | `e282` (split) | `e282ac41554449545f544149` |
| 1 | `ac41…` (split) | `4c` |
| Invalid chunk indices | `[0, 1]` | **`[]`** |

The maintained `stop-match` suite drives the release loop byte by byte over the
same text for stop lengths 2–4 and validates every chunk with an independent
strict decoder; reinstating the old subtraction makes it fail with
`a streamed chunk is not valid UTF-8 on its own`.

## 5. High for performance: the layer cache now enforces quotas

Source: `src/expert_stream.cpp`. The partitioned policy only restricted
*eviction* to the requesting layer; the initial fill checked the global cache
capacity alone, so early layers could take every entry and later layers could
take none.

Change:

- A quota table splits the persistent budget as evenly as possible:
  `base = cache_slots / layers`, and the first `cache_slots % layers` layers get
  one extra entry. The quotas sum to exactly `cache_slots`.
- Per-layer `cached` and `reserved` counters are maintained on admission,
  eviction, completion and failure. A layer below its quota takes a free
  transient slot; at its quota it replaces its own LRU. A layer can neither
  borrow another's share nor be starved by an earlier layer.
- `validate()` checks the exact per-layer allowance, the counters against the
  map, and that the quotas partition the budget. The old
  `quota + remainder` allowance per layer is gone.
- The global (non-partitioned) path is unchanged and still the default.

Evidence: the audit's replay recompiled against the fixed library
(receipt (`results/audit3-fixes-2026-11-10/cache-partition.json`)):

| Workload, three laps | Before (partitioned) | After (partitioned) |
| --- | --- | --- |
| 4 layers × 2 experts, 4 entries | 8 hits, **invariant fails**, `[2,2,0,0]` | 0 hits, invariants pass, `[1,1,1,1]` |
| 48 layers × 10 experts, 126 entries | 240 hits, **35 empty layers** | 0 hits, invariants pass, no empty layer, ≤3 per layer |

**Honest reading.** The defect is the broken partition, not the hit count. When a
layer's repeated working set is larger than its quota the partition can still
thrash — the 4×2 case cannot hold two experts in one entry — and the replay
above shows no hits for either workload. What the fix guarantees is the
retention floor the audit asked for: no layer is empty, no layer exceeds its
quota, and the quotas add up. The maintained `expert-stream` suite asserts both
properties directly and keeps the single-expert cycle at 16 hits.

## 6. Native prefix cache: refused instead of ineffective

Source: `app/strata/engine_thread.cpp`. The title capped prefix checkpoints at
512 MiB, but the checkpoint figure covers each QSA state's whole configured
buffer (1,668,354,096 bytes at 32K for the twelve QSA layers), so no prompt could
ever populate the cache.

Change: the title now compares the session's own checkpoint figure against the
cap before enabling the feature. When it cannot fit it logs the two numbers and
leaves the cache off; a request that asks for it is refused by the server, as
before. `/health` publishes `prefix_cache` and the reason.

This is the audit's "explicitly disable" option. A compact active-prefix
snapshot is still the real fix and is listed as open.

Evidence: receipt (`results/audit3-fixes-2026-11-10/prefix-capacity.json`)
(`defect_fixed: true` under the new title rule, with the unchanged footprint
numbers).

## 7. Settings without a shell environment, and honest I/O accounting

Two items from the audit's section 8.

- **Title settings.** `include/ps5_native/title_config.hpp` parses a flat
  `key = value` file read from `/data/strata/engine.conf` (fallback
  `/download0/hui/dev/engine.conf` for development). Keys: `gpu_preset`,
  `mtp_pack`, `prefix_cache`, `context_tokens` (4096..32768). A typo is reported
  in the engine log and the default is kept — it never stops the title. The
  environment still overrides the file for development. The effective source,
  preset, MTP pack, prefix-cache state and context are logged and published in
  `/health` as `config_source`, `gpu_preset`, `mtp_pack`, `prefix_cache`,
  `prefix_cache_note`, `context_tokens`.
- **Misleading timing comment.** `GenerateResult` no longer says the phase timers
  are disjoint. `storage_s` sums elapsed read calls across workers, so it can
  overlap `trunk_s`/`head_s` and exceed wall time; the header now says exactly
  that.
- **MTP I/O.** The drafter's sources are separate from the trunk's. They are now
  wrapped in a counting source and `GenerateResult::mtp_read_bytes` reports the
  per-request total (also in the chat response). The `mtp-drafter` test asserts
  it is non-zero.

## 8. What is still open

1. **Console validation.** The title is built but not deployed or run. Section 9
   of the audit and [docs/CONSOLE_VALIDATION.md](docs/CONSOLE_VALIDATION.md) list
   the checks; none of them has been performed.
2. **Real MTP pack and acceptance.** Only the tiny synthetic pack is exercised.
   A pack from the BF16 checkpoint, native memory admission, draft acceptance and
   net throughput are unmeasured. DFlash2 remains absent.
3. **Compact prefix snapshots.** The prefix cache is off by design until a
   snapshot can be bounded by the active prefix rather than by full QSA
   capacity.
4. **Measured cache policy.** Quotas are now correct; which policy retains more
   on real decode routes is still a measurement, not a claim.
5. **Execution overhead and qualification.** General device views, shared
   scratch, cross-stage chaining, real route capture and the 2K/1,000-output
   qualification are unchanged.

The running console title was not rebuilt, deployed or restarted for any of the
work recorded here. One new eboot was linked and is described above.
