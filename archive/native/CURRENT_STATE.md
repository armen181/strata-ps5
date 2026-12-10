# Native PS5 work: current state

Goal tracker: [GOAL.md](GOAL.md).

10 November 2026. Target: **ISTA-DASLab Qwen3.8 Flash Next GSQ-RCO IQ2_XS**,
architecture **qwen4exp**. Work stays in `ps5-native/`; Linux/root engine work
belongs to another agent.

**Current: the current build is deployed and running on the PS5. The quick
console validation passes end to end, including MTP draft/verify parity with the
real 822 MB pack and a prefix-cache hit; the first draft-acceptance and
real-route retention numbers are recorded. The 2K/1,000-output qualification is
running.**

The native title runs our engine and serves the real 68 GB model; the dashboard
is live. The first review's correctness, server, timing, build, output-head and
chunked-prefill items are implemented, and the second completion audit's three
reproduced defects (partial draft rejection, GPU QSA full restore, constructor
cleanup) are fixed with maintained tests. Device-stage presets, SSE streaming,
exact prefix reuse, expert route capture, layer-aware cache quotas and the
title settings file are implemented on the host suite. MTP drafting (native
pack, drafter and engine wiring) is implemented and tested on the host; its
acceptance on the real model is unmeasured. The native 2K/1,000-output
qualification still needs the console.

## Console run (10 November, latest)

Record: `results/console-2026-11-10/README.md`.

The current source runs on the real PS5 (`<ps5-ip>`, firmware 13.590.001,
direct pool 12,280,922,112 bytes). Runtime build id `69d243532438b826`; linked
eboot `af1f6b57a06400a4f8ba168896817b3770ae696001b75b72c60e7a2643cb876e`
(50,712,885 bytes; the console stores it decrypted, as etaHEN does for a SELF
written under `/data/homebrew`).

`tools/validate_native.py --skip-qualification`, one run, all sections pass:

| Section | Detail |
| --- | --- |
| health | build `69d243532438b826`, kinds `off,suffix,mtp` |
| greedy | same prompt twice, same token IDs |
| streaming | every SSE chunk valid UTF-8; join equals the blocking text |
| prefix cache | **hits=1, 123,871,757 bytes** cached |
| MTP | IDs with the drafter **equal** IDs without; **48 drafts / 21 accepted / 10 rollbacks**; 4,988,805,120 draft bytes read |
| route trace | **29,916** entries |

- The title read `/data/strata/engine.conf` (`config_source`), loaded the real
  822,153,824-byte pack (`mtp_source_sha256` `4ef37223…`), and admitted the
  drafter at 235,535,364 bytes against 2,837,194,704 bytes of plan headroom.
- The prefix cache admits a 2K prompt (123.9 MB) and refuses a full 32K one
  (1,956,755,504 bytes against the 512 MiB cap) — the compact-snapshot behaviour
  measured on the host, confirmed on the console.
- **First draft-acceptance measurement:** 21 of 48 drafts on one 48-token
  request (43.8 %), 10 rollbacks, identical output. One request, not a rate for
  the model.
- **First real-route retention evidence:** replaying that request's 29,916
  admissions twice at equal capacity, the partition gives **0 empty layers**
  where the global LRU leaves 35–41, and the hit count is identical at 64/126
  entries and 2,092 lower at 510. The partition is a fairness guarantee, not a
  retention win, on this trace.
- The 2K/1,000-output qualification (three repeats) is running; nothing is
  claimed until it finishes.

**Console deployment needed no console interaction:** `ftpsrv` was built from
source and started through `elfldr` (9021), the app folder was backed up and then
uploaded over FTP (2121), and a small payload force-killed and relaunched only
`PPSA99584`. Details in the record above.

## Remaining open items (10 November)

Record: [strata-missing-open-fixes.md](strata-missing-open-fixes.md).

- **Compact prefix snapshots — done.** A QSA snapshot now carries only the active
  prefix. At the real geometry a 2K prompt needs **103,840,284** bytes across the
  twelve QSA layers, 8K needs 415,267,356, and a full 32K prompt still needs
  1,660,975,644 (previously every case needed that). The title enables the prefix
  cache with a 512 MiB cap and the engine admits or skips each request by its
  actual size. `session-trunk` asserts a 16-token QSA blob stays under 1 MiB.
- **Real MTP pack — built.** `mtp-bf16/mtp-native.gguf` from the pinned BF16
  checkpoint: **822,153,824 bytes**, sha256
  `fd6fb51f…`, 28 tensors, Q8_0 dense / BF16 router / Q2_0 experts / F32 raw
  norms, provenance `4ef37223…`. The production loader accepts it at the shipped
  geometry (512 experts, hidden 2560, fused strides 921,600 / 460,800). The
  packer now quantizes experts one at a time, which is what made the build fit
  this host's memory.
- **Console validation and the 2K/1,000 qualification — one command, not yet
  run.** `tools/validate_native.py` runs health, greedy determinism, SSE UTF-8,
  prefix-cache hit, MTP on/off identity, route capture and the qualification, and
  writes one receipt. A section the title cannot serve reports `not_applicable`,
  never `pass`. Host suite `validate-native` covers it against the HTTP stub.
- **Still blocked:** MTP draft acceptance and cache-retention evidence both need
  the 68 GB trunk model, which is on the console and not on this host.

## Fourth-audit fixes (10 November)

Report: [strata-missing-audit-4.md](strata-missing-audit-4.md). Fix record:
[strata-missing-audit-4-fixes.md](strata-missing-audit-4-fixes.md). It
re-verified the third-audit fixes from source under a fresh build and found three
new defects in that repair plus one deployment gap. All four are fixed:

- **One context value.** `strata_live_begin()` keeps the compiled default so the
  dashboard shows `Loading` at once; `strata_live_context()` replaces it from the
  engine thread with `config.context_tokens`, the same variable the session
  admits, so the dashboard and `/health` cannot disagree.
- **Packer completeness.** `expected_names()` covers all 28 tensors the loader
  reads; the three indexer tensors are an explicit skip list; every other name is
  rejected. `tests/test_mtp.py` drops each of the 28 in turn and expects a
  refusal naming it, plus an unknown-tensor case.
- **MTP admission and reporting.** `MemoryPlan::gpu_unreserved_bytes` is the GPU
  limit minus the trunk's own GPU categories. The drafter checks
  `Config::resident_budget` before the large allocations and is refused with both
  numbers if it cannot fit. `/health` publishes `mtp_error`, `mtp_pack_bytes`,
  `mtp_state_bytes`, `mtp_resident_bytes`, `mtp_resident_budget` and
  `mtp_source_sha256` (the packer's provenance hash over the fetched tensors, not
  a payload checksum).
- **Guide field names.** `docs/CONSOLE_VALIDATION.md` says `preset` and now checks
  the new MTP fields.

## Third-audit fixes (10 November)

Full record: [strata-missing-audit-3-fixes.md](strata-missing-audit-3-fixes.md).
Host suite: **36/36 pass in Release and under ASan/UBSan** (the new
`title-config` suite is the 35th).

- **MTP hidden branch.** `fc_hidden` was projected with a one-row capacity, so
  only stream 0 was computed and the other three streams read past the logical
  buffer. It now projects `streams` rows; the `mtp-drafter` suite compares the
  output against an FP64 scalar reference (`2.98e-08`) and fails at `0.319603`
  when the old call is reinstated.
- **MTP commit provenance.** A corrected token now replaces a speculative cell
  and invalidates its dependent tail; only a confirmed cell with the same token
  is a no-op. The audit probe went from 3 cells to the expected 2.
- **UTF-8 stop window.** The stop hold is now rounded down to a code-point
  boundary (`utf8_releasable`), so every streamed chunk is valid UTF-8 on its
  own. The audit probe's split euro sign is no longer split.
- **Expert-cache quotas.** The partitioned policy now splits the persistent
  budget into exact per-layer quotas. The audit's replays keep their invariants
  and no layer is empty; a quota smaller than a layer's working set can still
  thrash, which is a policy result, not an invariant.
- **Prefix cache.** The title no longer enables a cache that cannot admit a
  checkpoint: it compares the session's checkpoint figure with the cap, logs the
  reason and leaves it off. A compact snapshot is still the real fix.
- **Native settings.** `/data/strata/engine.conf` (`gpu_preset`, `mtp_pack`,
  `prefix_cache`, `context_tokens`) is read at startup; environment variables
  still override it for development. The effective source and values are logged
  and published in `/health`. `title-config` covers parsing and typo reporting.
- **I/O accounting.** `GenerateResult::mtp_read_bytes` counts the drafter's own
  reads, and the misleading "all four are disjoint" timing comment is gone.
- A fresh title was linked from this source (eboot sha256
  `cf23a6430f0c4508ecd0054cf1ddf0b45cfa8c254c8ba55fd00ba3d36a54f035`,
  50,704,549 bytes). It has not been deployed or run on a console.

## Second-audit fixes (9 November)

Full record: [strata-missing-audit-2-fixes.md](strata-missing-audit-2-fixes.md).
Host suite: 35/35 in Release and under ASan/UBSan.

- Accepted draft prefix tokens are recorded exactly once after a window restore,
  and `GenerateResult` reports `evaluated_tokens`/`committed_tokens` so a hidden
  commit cannot pass an equal-ID assertion.
- `QsaLayerCompute::restore()` repopulates the device KV and pooled caches from
  the authoritative CPU state; a full checkpoint now restores GPU history.
- `ExecutorLimitGuard` restores the executor's GPU/dense limits when the session
  constructor throws, and `release()` transfers ownership on success.
- `dispatch_batch()` uses the same validator as `dispatch()`: packed-weight
  extent, stride, type, output view and codebook.
- Batch `download_s` no longer repeats the fence wait. New `storage_ms`,
  `trunk_ms` and `head_ms` measurements plus cache hit/miss bytes separate the
  phases a receipt has to explain.
- `gpu_preset.*` defines `reference`/`qsa-attention`/`qsa`/`all`; the title reads
  `STRATA_GPU_PRESET` and publishes the effective preset, model hashes and
  context in `/health` and every response. Default stays `reference`.
- An expert cache can be partitioned per layer; the audit's cyclic replay moves
  from 0 hits / 18 evictions to 16 hits / 0 evictions. `start_route_trace()`
  records the real `(layer, expert, hit)` routes for a retention study.
- `find_stop()` returns the earliest occurrence across all stop strings, with
  overlapping, tie and split-UTF-8 cases in a new suite.
- `stream:true` is served as chunked SSE with a metric final chunk and
  `[DONE]`; the engine releases only bytes that cannot become a stop match.
- Opt-in exact prefix reuse restores a bounded cached checkpoint and evaluates
  only the new suffix.
- `Config::context_tokens` drives the plan, QSA state and admission; the plan
  carries QSA/GDN geometry and reports `checkpoint_bytes` separately.
- The aggregate dense ledger keeps a minimum tile for every matrix still to be
  constructed, so an early matrix cannot starve a later one.

## Current build (10 November 2026)

- Reproducible build: [`app/strata/build_engine.sh`](app/strata/build_engine.sh).
  A fresh disposable cache (`.cache/engine-build-test`) builds the engine
  libraries, fetches the pinned kit, applies the app/runtime changes, links
  the RADV title and writes `build-manifest.json`. It does not use
  `/tmp/opencode`. A second invocation rebuilt after an engine source change.
- **Latest linked title (this source, not deployed):** eboot
  `af1f6b57a06400a4f8ba168896817b3770ae696001b75b72c60e7a2643cb876e`,
  **50,712,885 bytes**. Manifest copied to
  `results/open-items-2026-11-10/title-build-manifest.json`.
- Settings for a console run come from `/data/strata/engine.conf`
  (`gpu_preset`, `mtp_pack`, `prefix_cache`, `context_tokens`); the environment
  overrides it for development. The effective source and values are logged and
  published in `/health`. See
  [docs/CONSOLE_VALIDATION.md](docs/CONSOLE_VALIDATION.md).
- The previously installed console title is eboot
  `3d25c26016d2e41028cbde95d10c803dea8b903e81b65ae354f4d73bdafe42e4`
  (50,443,077 bytes); it predates the third-audit fixes.
- Pins: kit `bbe19054ee2e7ec069254775273aeb8846c4bd3e` (tarball
  `786fed8e...`), PS5_Vulkan `f410e67a...`, RADV archive `f0010e15...`,
  ps5-opengl 1.0.0 manifest `f4b91f67...`, payload SDK in
  `build-deps/.../ps5-payload-sdk`.
- Model: `/data/strata/models/qwen38-iq2-xs/`, **68,026,093,024 bytes**,
  shards 39,225,954,592 + 28,800,138,432. The copy is made before the title
  starts because the title cannot see `/mnt/ext1` and its `/data` view does
  not include later submounts.
- Runtime: `vulkan: PlayStation 5 GPU (RADV NAVI21)` → `model loaded` →
  `serving on 0.0.0.0:8080`.
- API: `/health`, `/v1/models`, `/v1/chat/completions`; no API key, one
  generation at a time. Blocking chat by default, SSE streaming on request,
  opt-in suffix or MTP speculation, and opt-in prefix reuse (refused when a
  full checkpoint cannot fit the cap).

## Post-audit fixes (9 November, later)

See [strata-missing-progress.md](strata-missing-progress.md) for the full
record and validation commands. Host suite at that time: 30/30 (now 35/35).

- `GenerationServer` now returns an owned `GenerationJob` from `submit()`
  immediately. `cancel()` works while queued or running; admission is bounded
  by pending count and bytes; queue time is admission-to-dequeue; `stop()`
  rejects queued work, cancels active work and wakes waiters. HTTP uses
  `submit()` + `run()`. New `generation-server` CTest covers these cases.
- `VulkanCompute` tracks every allocation and enforces an optional hard limit.
  A planned session sets that limit before the first executor allocates and
  reports allocated/peak bytes in each response.
- `MemoryPlan` is built from loaded geometry, real head bytes and the prefill
  window; QSA state uses the exact `QsaState` footprint. It reports the
  CPU-reserved and GPU-limit split. Dense weight buffers now reserve from one
  aggregate ledger and shrink their tile when it is exhausted; the output head
  is built first so it stays resident.
- Expert cache tests now assert the slot/map invariant. The reproducible
  `group parallel` hang was a test race: an early throw skipped `resume()` and
  `shutdown()` correctly waited for the held read.
- Checkpoint/restore no longer replays the prefix. It copies GDN, QSA, PLE,
  position, residual and logits through versioned geometry-checked blobs. The
  session test asserts a restore performs no model reads. A 32K checkpoint is
  about 1.6 GiB of QSA state plus smaller GDN/PLE state.
- GDN's four-stage chain is now one command buffer, submit and wait instead of
  four. `dispatch_batch` covers the GDN operators; the host GDN test asserts one
  submit.
- `quant_rows_tiled` reuses each dequantized weight across eight prompt tokens
  instead of four. The Vulkan test compares it with the row kernel at 1, 4, 5
  and 8 tokens. No native timing claim is made.
- Dense projections now write through an output view (`out_rows` stride and
  `out_row_offset`) into one full `[token][row]` buffer. Tiled and resident
  matrices both return that buffer directly; the duplicate CPU result array
  and per-tile gather are gone. Push constants grew to 44 bytes and all
  shaders were updated.
- GDN passes qkv/z device buffers directly to the recurrent stage, and the MoE
  shared expert runs `SiLU(gate) * up` on device before its down projection.
  Both paths avoid host copies that were present before.
- `/health` and chat responses carry a `build` identifier. `build_engine.sh`
  generates it from the engine archives and app sources. Chat responses also
  carry `strata.token_ids`.
- `tools/qualify_native.py` writes repeatable qualification receipts with raw
  IDs, counts, timings, counters and hashes. No native run has been performed.
- GPU QSA norm/RoPE, pooling, block scoring and attention are implemented as
  opt-in stages: `qsa_norm_rope.comp`, `qsa_pool.comp`, `qsa_scores.comp`,
  `qsa_attention.comp`, device KV/pooled/score buffers and the matching
  executors. Top-k selection has an opt-in GPU bitonic ranker with a CPU
  fallback. All GPU QSA buffers are charged in `MemoryPlan`; HC and PLE now
  also have opt-in GPU paths (`gpu_hc`, `gpu_ple`) with charged buffers and
  parity tests. Parity tests cover the CPU/GPU combinations in
  resident and tiled modes and the complete tiny session. The plan charges the
  extra device state.
- HC GPU boundaries are an opt-in stage (`Qwen4ExpSession::Config::gpu_hc`,
  default off): `hc_norm.comp`, `hc_combine.comp` and `hc_write.comp` run the
  per-(token,stream) RMS norm, the gated stream combine and the gated residual
  write on the device, so the two low-rank projections read and write device
  buffers instead of host copies. The divide-by-streams and SiLU on the
  low-rank result stays on the CPU, exactly as in the reference path. The
  working set is charged in `MemoryPlan` as `hc_gpu_bytes` (424 MiB for the
  compiled geometry at a 32-token prefill window). Parity tests run both
  boundary modes against the same FP64 reference, and the all-GPU session
  reproduces the CPU logits.
- Verified suffix speculation is opt-in (`temperature 0`, no stop strings),
  with bounded window rollback and acceptance metrics. Plain and speculative
  greedy runs produce identical IDs on the host engine test.
- **MTP drafting** is opt-in and implemented against the model's own MTP block:
  `MtpDrafter` (`include/ps5_native/mtp_drafter.hpp`, `src/mtp_drafter.cpp`),
  `load_mtp_weights`, and `StrataEngine::enable_mtp` with
  `SpeculationOptions::UseDrafter::mtp`. A pack is built from the BF16
  checkpoint by `ps5-native/tools/pack_mtp_native.py` after
  `tools/mtp_fetch.py fetch`; the shipped GSQ-RCO GGUF has no `mtp.*` tensors, so
  the drafter needs that separate pack. Drafts are proposals only: the verifier
  decides every token. The `mtp-drafter` suite asserts identical greedy IDs with
  a real drafter and with an all-zero one (48/42/0 and 216/50
  drafts/accepted/rollbacks on the host fixture). Enable it with
  `mtp_pack = <pack>` in `/data/strata/engine.conf` (or `STRATA_MTP_PACK` for
  development) and `{"speculation":{"kind":"mtp"}}` in the request; without a
  pack that request is refused with a 400. The drafter's own reads are reported
  as `mtp_read_bytes`. Real-model acceptance and throughput are unmeasured.
- The old `build-completion-audit-2026-11-09` directory is stale; its HTTP
  failure came from objects older than the 12-worker source.

## Correctness now

- **Chat template**: `src/chat.cpp` renders the stored template's supported
  text subset exactly: merged leading system/developer messages, thinking
  on/off, the xhigh instructions, `<think>`/`</think>` special tokens, tool
  responses and the assistant suffix. Token IDs for thinking off/on match the
  saved parity file exactly (13 and 53 prompt tokens for `hi`).
- **Tokenizer**: exact `qwen35` branch order and newline/whitespace behavior,
  generated Unicode L/M/N tables, U64/I64 EOS metadata width, and an
  O(n log n) BPE. **175/175** review cases match; 100,000 repeated characters
  tokenize in 0.21 s.
- **Sampler**: top-k is a hard truncation and top-p uses the retained top-k
  mass. The review's `[.4,.3,.2,.1]`, top-k 2, top-p .55 case selects token 0
  in 1,000/1,000 seeds.
- **Session/head**: `evaluate_trunk` + `evaluate_last_logits`; a P-token
  prefill performs **one** output-head evaluation. The IQ4_XS head is split
  into two bounded resident segments. Window sizes 1/4/8/16/32 match within
  `1e-3` on the complete tiny fixture.

## Server and timing

- Thread-per-connection HTTP with a bounded eight-client cap; health and
  models stay responsive during generation. Host test: health answered in
  **<250 ms** while a 450 ms stub generation ran; console health was
  **17–22 ms** during a real generation. Accepted sockets have 10 s I/O
  timeouts.
- `stream:true`, stop sequences, tools, `n>1`, conflicting thinking options
  and unsupported response formats return 400 instead of being ignored.
- Prompt + `max_tokens` is checked against the 32,768-token context before
  prefill (the last sampled token needs no extra evaluation). A 200,000-char
  prompt returns 400 in **0.14 s**.
- Disconnect cancellation is polled between prefill chunks and sampled
  tokens; an aborted 20-token request released the engine, and the next
  request prefilled in 8.3 s.
- Per request the response reports queue, encode, prefill, TTFT, decode,
  total, stop reason, head evaluations, dispatches, model read bytes and
  GPU upload/submit/wait/download time. The UI reports prefill/decode rate,
  TTFT, requests, tokens, live token chart, direct-memory estimate and the
  title's own free space.

## Performance (short diagnostics, not a qualification benchmark)

Same prompt `hi`, greedy, 13 prompt tokens, one run each, window changed:

| Build | Prefill | Prefill t/s |
| --- | ---: | ---: |
| Original, one token at a time | 28.84 s | 0.45 |
| Head skipped, window 1 | 26.29 s | 0.49 |
| Window 4 | 14.16 s | 0.92 |
| Window 8 | 11.30 s | 1.15 |
| Window 16 | 8.53 s | 1.53 |
| Window 32 | 7.52–8.44 s | 1.49–1.73 |
| Window 32 + tuned budgets | 6.3–7.4 s | 1.97–2.07 |

A 13 prompt + 5 completion request at window 32 with the tuned budgets:
prefill 6.2–6.5 s, TTFT 6.2–6.5 s, decode **0.65–0.72 t/s**, 12.1–14.0 s
total, **20,935–21,430 dispatches**, 6.23 GB model reads, 1.9–2.8 s GPU fence
wait. The untuned window-32 run was 18.1 s at 0.43 decode t/s.

### GPU batching and tiled prompt kernel (late 9 November)

- One expert's gate/up -> activation -> down chain is now recorded into one
  command buffer with per-operation descriptor sets and memory barriers,
  submitted once and waited once. `dispatch_batch` keeps the synchronous
  `dispatch` as the reference path.
- A 4-token `quant_rows_tiled` kernel reuses each dequantized weight across
  four prompt tokens; dense and expert projections use it for `nt >= 4`.
  The 73-token/window-sweep fixture still matches the row kernel.
- The 13 prompt + 5 completion request now reports **8,555 submits/waits**
  (was 20,945), 174 ms submit, 1.36 s fence wait, 2.20 prefill t/s and
  **0.745 decode t/s**, total 11.3 s. Submits fell 59%; wall time improved
  modestly because reads and GPU execution dominate.

### Sustained 1,000-output diagnostic

On build `5851770e...` (batch + tiled kernel; before the final cache/health/
rollback fixes), a 13-token prompt generated **1,000 actual completion tokens**
with `ignore_eos:true`, `temperature:0`, `max_tokens:1000`, `finish_reason:
length`. This is a forced EOS-suppressed diagnostic, not ordinary chat.

| Measure | Result |
| --- | ---: |
| Total wall time | 1,412.0 s |
| Prefill / TTFT | 6.09 s / 6.10 s (2.13 t/s) |
| Isolated decode | **0.711 t/s** |
| Dispatch / submit / wait | 2,811,920 / 1,366,730 / 1,366,730 |
| Logical model reads | **747.4 GB** |
| GPU fence wait | 154.9 s |
| Expert cache | 0 hits, 481,730 misses/evictions |
| Output | 1,000 tokens, 365 visible characters |

The latest build `3d25c260...` measured 0.795 decode t/s on a 100-token forced
run. Neither reaches 30 decode / 350 prefill t/s. No measurement exists for the
10 November source; do not carry these numbers over to it. The 2,048-prompt
primary qualification and three comparable repeats have not been run.
- Stop strings now match the earliest complete occurrence in the incremental
  decoded stream, including across token boundaries. `stop:["!"]` on the
  `Hello!` output returns `Hello` with `finish_reason:stop`; the stop token is
  generated/evaluated but withheld from visible content and still counted in
  `completion_tokens`.
- `ignore_eos` is a diagnosis-only request field for sustained-token timing;
  ordinary chat leaves it off and every use must be labelled.
- Cache admission now reserves in-flight entries, rejects duplicate in-flight
  misses, replaces unpinned LRU entries on a full cache, and has tests for all
  three audit reproductions. Native memory discovery fails actionably instead
  of fabricating capacity; host plans are explicitly `synthetic:true`.
- Twelve connection workers and an eight-job generation queue keep health
  responsive with eight blocking chats (host saturation test <250 ms).
- The sequence state now exposes epoch, committed position, valid/last-hidden/
  logits flags and a replay-based checkpoint/restore. A restore resets and
  re-evaluates the committed prefix, which reproduces GDN/QSA/PLE/history
  state without partial-state reuse; it is correct but O(prefix) replay, not a
  fast snapshot.
- Native memory discovery now fails with an actionable error on a failed
  total/availability query; the 16/15 GiB host capacity is marked
  `synthetic:true`. QSA admission per layer is derived from the configured
  context instead of a fixed 256 MiB.
- Stop matching uses incremental decoded bytes and the earliest occurrence,
  including inside a token or across token boundaries. `ignore_eos` is a
  disclosed diagnostic field for sustained-token timing. The 30 decode / 350 prefill t/s
targets are **not reached**. These are one-run short diagnostics; they are
not a same-day formal baseline/candidate qualification.

## UI

The title runs the live dashboard at 60 fps (`frames=600 mean=16.68 ms`,
draws=2, audio errors 0). It shows the real model, engine, API, address,
storage, state, uptime, prefill/decode progress, TTFT, route and a per-second
token chart. The screenshots in `app/strata/screenshots/` are console
captures, not host renders; the request chart is live.

## Tests

**36/36 host CTest suites pass** in Release and under ASan/UBSan, including the
complete-trunk tiny session, window 1/4/8/16/32 sweep, head selection/count,
sampler boundary, chat-template strings, tokenizer fixture, HTTP
health-under-generation, SSE streaming, end-to-end generation accounting, the MTP
drafter with a real and an all-zero pack (including a numeric per-stream
projection check and the commit-provenance case), GPU QSA full-restore parity,
the cyclic expert-cache replay plus the per-layer quota floor, stop matching with
the multibyte stop-window case, the title settings parser, and the existing
operator/storage/title suites. Tokenizer real-header parity:
**175/175**.

## Remaining

1. **Run the console validation** (`tools/validate_native.py`) against the
   linked title. Nothing in it has been run; the title is not deployed.
2. **MTP draft acceptance and cache-retention evidence.** Both need the 68 GB
   trunk model, which is on the console. The real pack is built and
   loader-validated; the numbers are not.
3. **The 2K/1,000 qualification** is part of the validation tool and has not been
   run.
4. General GPU device-view/descriptor ownership and batching beyond the expert
   chain; dense/GDN chains still use the synchronous reference path.
5. GPU QSA normalization/RoPE/pooling/selection/attention and the remaining
   HC/PLE CPU work (the low-rank SiLU and the whole PLE layer). QSA and the HC
   boundaries are opt-in device stages only.
6. Independent real-model logits comparison; the local full-model reference was
   not available. The tiny-fixture window/head equivalence and coherent console
   outputs are the current numerical evidence.
7. Authentication is intentionally not implemented. SSE streaming is.

## Model and real native checks

The complete two-shard model is at
`/mnt/ext1/strata-native/models/qwen38-iq2-xs`. Both files passed full SHA-256
verification on PS5. Total: **68,026,093,024 bytes**. The relay and receiver have
exited. Do not download again. See `models/iq2-xs.json` and
`build-iq2xs-download/download-progress.json`.

Bounded native inspection validates all **1,224 tensor spans**, split metadata,
geometry and overlap checks. It maps at most 16 MiB per shard and uses `pread`
for payloads. The original failed whole-shard mmap is preserved in the receipt.
Native callers must use the generated override headers consistently and open
real files with `GgufModel::open(path, 16U << 20)`; do not mix class layouts.

The real pack contains zero literal type-17 IQ2_XS tensors. Across 48 expert
layers, gate/up uses IQ2_XXS (11), IQ2_S (34), IQ1_M (3); down uses Q2_0 (48).
Prior native AVX2 samples passed 18 cases / 1,014 comparisons, worst error
`9.7497832e-8`. Those sampled rows do not establish complete inference.

**New native real-weight planning passed** in
`results/native-model-plan-qsa-2026-11-08-run2/`:

- 736 dense matrices: **3,684,026,880 bytes**, checked by name, shape, span and
  available row type. This byte total excludes norms and other vectors.
- 48 expert plans, 36 GDN layers, 12 QSA layers.
- **1,482,624 GDN constants** loaded and decoded through bounded reads; all
  finite, decay range `[-157.984985, -0.000804733019]`.
- Decoded constants FNV-1a64: `c01d7c52b60d7baa`.
- **97 HC mixers / 993,280 gamma values** and **48 MoE plans / 122,880
  shared scalar-gate values** loaded and checked. Gamma range
  `[-4.9375, 13.375]`, HC/shared FNV-1a64 `00b22d8c3966d240`.
- All 36 complete GDN projection/constant plans checked. No metadata keys
  matching rotation/hadamard/gsq/rco/scale were found. This scan alone is not
  a complete transform or numerical-parity audit.
- All **12 complete QSA plans** and **9,216 QSA norm values** checked;
  FNV-1a64 `c4c659993780dcc8`. Stored configuration: 24 query heads, 2 KV heads,
  dimension 256, 4 indexer heads of dimension 128, 64 rotated dimensions,
  block 4, top-k budget 2048, unscaled RoPE base 10,000,000. Attention scale
  metadata is zero, selecting `1/sqrt(head_dim)`.
- Build: `build-model-plan-qsa-v2`, ELF SHA
  `e9858705194caa8f6f3a22fb6473c4ff740fdcd4eb6c7667ef4502c45ad1e8b5`.

This is actual model planning/constant loading on PS5. No native GPU dispatch or
transformer forward pass was performed by that payload.

**New native CPU QSA execution passed**, separately from planning, in
`results/native-qsa-state-2026-11-08-run2/`: **6 cases / 86,950 comparisons**,
worst scaled error `9.34876147e-8`, tolerance `2e-5`. It allocated a real-head
FP32 cache with **32,768-token capacity**, then ran 12 synthetic projected
tokens at that geometry. Smaller tests exercise sparse selection and history
boundaries. This was not a 32K prefill or a full-model execution. Build:
`build-qsa-state-v2`, ELF SHA
`5451c7959f30df028a35ae24f9f8071a3421e3a87fa1dc085f0e4ff088430cfd`.

## Implemented execution components

All 12 storage types observed in the pack now have Vulkan row support, plus
literal IQ2_XS: F32/F16/BF16, Q8_0, Q6_K, IQ2_XXS/IQ2_XS/IQ2_S/IQ1_M,
IQ3_S, IQ4_NL/IQ4_XS, Q2_0.

`DenseCompute` keeps small matrices resident and streams larger matrices in
bounded whole-row tiles directly into mapped buffers. It checks source bounds,
activation/weight budgets and propagates read failures. The GGUF span resolver
uses the same split reader as the expert path. The language-model head need not
be allocated as one full weight buffer. This is a synchronous correctness path.

`GdnCompute` implements the non-projection part of one GDN layer: four-tap causal
convolution + SiLU, Q/K L2 normalization, softplus decay/sigmoid beta, modulo
head pairing, recurrence in [key row][value head][value col] order, and per-head
RMSNorm/gamma/sigmoid(z). It owns one sequence's state and history, supports
reset and windows of 1..32 tokens. Softplus retains small negative tails;
tests include the real model's extreme decay magnitudes.

`GdnLayerCompute` now wraps QKV/z/alpha/beta projections, `GdnCompute`, and the
output projection. It resets state on construction. A failed execution marks
the sequence invalid until reset, including failures after state advances.
`load_gdn_layer_weights` resolves the complete layer from the actual GGUF.

`HcCompute` implements per-stream norm, down/divide/SiLU/up/gated-mean and
injection/scatter, including the final output mixer. Projections use Vulkan;
normalization and small nonlinear operations use CPU. **FP32 activations**,
with FP64 sum-of-squares on CPU; this is not bit parity with a GPU reduction.
GGUF gamma is already `(1+w)`; no second offset is added. This contract was
checked against pinned llama.cpp `3cf03257`, saved in
`build-deps/qwen4exp-3cf03257.cpp`. HC matrices stay in their GGUF orientation.

`MoeCompute` now executes the full routed + shared expert sublayer. It uses
full softmax, stable top-k by probability (ties by index), then selected-sum
normalization with the `2^-14` clamp. It groups window tokens by expert so
each selected expert is read once. Prefetch overlaps shared GPU projections;
bounded admission works with one slot. Contributions accumulate in routing
rank order, then add the sigmoid-gated shared expert. Failed calls drain their
own admitted reads before returning. GPU projections use FP32 activations;
routing, shared scalar gate and aggregation run on CPU. The caller must give
it exclusive access to its `ExpertCompute` for the duration of evaluation.

`QsaState` now supplies causal text QSA: per-head Q/K normalization, partial
NeoX RoPE, FP32 K/V cache, raw index-key pooling before norm, per-index-head
ReLU before summation, finite tail bias, stable cell top-k, GQA attention and
the interleaved query/gate split. Blocks rotate at their first absolute token;
the incomplete tail uses the normalized first raw key at position zero.
The selected width is `min(cells, top_k+block-1)` and returned IDs are ascending.
This is a bounded CPU correctness path with FP64 reductions and FP32 storage.
It supports one contiguous causal text sequence, an explicit buffer budget and
reset; no image positions, YaRN, eviction, paging or cache quantization.

`QsaLayerCompute` connects all six dense projections to that state: query/gate,
K, V, indexer Q, indexer K and output. Dense projections run through Vulkan;
the state, indexer and attention run on CPU. Token windows advance sequentially
to preserve causal selection. A failure after state changes requires reset.
`load_qsa_layer_weights` checks actual projection/norm shapes and rejects RoPE
scaling that this path does not implement. Default cache capacity is 32K;
session-level memory/performance qualification is still needed.

The small-constant loaders check F32/F16/BF16 storage, exact shapes, finite
values and bounded native reads. Positive GDN decay coefficients are refused.
The pinned model card describes GSQ/RCO as scalar quantization/type assignment
that ships standard GGUF; see `build-deps/iq2xs-pinned-README.md`. Do not infer
full-model correctness from the card or metadata scan.

Workstation **Intel Arc MTL**, not PS5 GPU: **88 cases / 4,893,702 comparisons**,
worst scaled error `1.63682463e-6`, tolerance `2e-5`. This includes 54 prior
row/vector/GDN/dense cases, 9 HC cases, 11 routing/MoE cases and 5 complete GDN
sublayer cases, plus 9 complete QSA composition cases. Tests cover FP64 HC/expert arithmetic, stable/underflow routing
ties, grouped read counts, one/three staging slots, injected read failures and
retry, sequence state/history, reset, and batched versus single-token calls.
The complete GDN composition check uses independent CPU projections and the
recurrent component already checked against an FP64 oracle.

The independent **NumPy QSA oracle passes 5 sequences / 104,178 comparisons**,
worst scaled error `6.01033173e-8`, including the real head geometry, sparse
selection, nonzero absolute positions, alternate block/attention scale, ties
and extreme gates. Selected IDs match exactly. This also runs on CPU.

**17 CTest suites pass** in Release and Clang ASan/UBSan; the configuration with
Vulkan disabled passes 15. Native model planning and native title cross-linking
also pass. No new TSan or PS5 GPU result is claimed. Final receipts and detailed
logs are in `results/native-qsa-2026-11-08/`. The 18 model-weight fixture
cases include HC norm reshape rules, no double fold, shared gate validity and
complete GDN/QSA projection shapes and unsupported RoPE scaling. Host tests use
`/usr/bin/python3` with NumPy 2.5.3; CMake's formerly selected Python 3.11 lacked
NumPy. Select a NumPy-capable interpreter with `-DPython3_EXECUTABLE=...`.

### PLE (8 November 2026, late)

- `PleHash`, `PleTable`, `PleState` and `PleLayerCompute` are implemented.
  PLE hashing, bounded IQ4_NL/F32/F16/BF16 sparse gather, CPU recurrence and the
  two Vulkan projections are connected.
- Host: 19/19 CTest suites pass in Release; 19/19 in Clang ASan/UBSan; 17/17
  with Vulkan off. PLE layer cases are in `vulkan-operators`.
- Native model plan: `results/native-model-plan-ple-2026-11-08-run2/` validates
  1 PLE layer / 16 heads / head dim 160 / ngram 3 / kernel 4 / EOS 248044,
  the IQ4_NL table (320,001,536 rows, 28,800,138,240 bytes), 71,680 constants
  (FNV `749aa591506d3b6f`) and 64 sampled rows (FNV `7908d87844d08e3c`).
- Native CPU: `results/native-ple-state-2026-11-08-run1/` passed 12 cases /
  316,144 comparisons, worst `2.87830215e-07`. The post-fix build
  `build-ple-state-v2` passed identically in
  `results/native-ple-state-2026-11-08-run2/` (ELF SHA
  `4ec5d9eebbd06924526c19549353a594c4d8ea393e70a89256505f9def9145f8`).
- `build-title-ple-v2`/v3 were superseded by `build-title-ple-v4`, which is
  now installed and registered (see "Title runtime bring-up" and "Exact staged
  title"). v4 installer SHA
  `bbc3299f47caf67a7d667505a902e6c721d01db4f7ceeb55a6d4b87350485037`.
  `title/param.json` now carries the `pubtools` block used by PS5LM and the
  system title; eboot SHA
  `e05ad7a2b866a11f1774a0585f72f9e5bad42e11c52fc41a45c9f5a56054677f`,
  param.json SHA `e25a0c9ea0bf97386e2e43def074e40e818c0828e31e2d20b707f9643ccbd302`.
  This is packaging parity, not the registration solution.
- The old blocker was a missing `sce_sys/icon0.png` and a stale app.db entry;
  both are fixed. The current blocker is the title runtime (see “Title runtime
  bring-up” below), not registration.

## Title runtime bring-up (8 November 2026, later)

etaHEN was started by the user. Its FTP on 1337 is reachable; the console is
healthy (firmware 13.590.001). `elfldr` on 9021 works when payloads are sent
one at a time.

Registration is now understood and fixed:

- ShadowMountPlus aborts registration when `sce_sys/icon0.png` is missing:
  `[COPY] Failed to copy staged icon`. `title/icon0.png` (512x512) is now part
  of the build; `tools/build_title.py` copies it to `sce_sys/icon0.png`.
- `title/param.json` now carries `pubtools`, a 16-character content-id suffix
  (`...STRATANATIVE0001`) and `contentVersion` `01.001.000`.
- After changing `param.json`, the app.db must be recreated. `games/uninstall`
  followed by `/api/v1/scan {"reset_attempts":true}` re-registers with the
  current content id/version. Without this the app.db keeps the first values
  and launch fails.
- Current PPSA99584 app.db: `content_id
  UP9000-PPSA99584_00-STRATANATIVE0001`, version `01.001.000`,
  `runtime_path /data/homebrew/PPSA99584`, `installed: true`.

PS5LM v0.11.0 was deployed as a known-good control and **runs**:
`big_app_id 49176`, `running_title PPSA99575`, RADV NAVI21, dashboard ready in
`/data/PS5LM/app.log`. It uses the same `libc.prx` (SHA `e6ff45d1...`) and the
same `sceLncUtilLaunchApp` launcher path.

Our title still fails with `0x80AA001A` (CE-107750-0), even after registration,
correct app.db metadata, a 25 MB PLE v4 build, and a 7 KB minimal title under
PS5LM's exact `PPSA99575`/`PS5LMVULKAN00001`/`01.011.000` identity.
ShadowMountPlus creates the sandbox and releases it immediately. The title
process never reaches `main` (no `/data/strata-native/min-title.log`, no title
marker). The SELF loader fields are identical to PS5LM (`segments 12`,
authority `0x3100000000000002`, program type 1, `MappedLoads 4`,
`LinkingLoadIndex 9`, `ORBI`, companion `0x8050001`, SDK `0x2000009`, static
errors 0). The remaining difference is the linked `eboot`/CRT/runtime, not PLE
and not the title ID.

Current installed states for continuation:

- PPSA99584: `build-title-ple-v4` (build `e0a99df20618b7841f6f6cd3`, eboot
  `e05ad7a2...`, param `e25a0c9e...`, 11 files installed). It registers but
  does not launch (`0x80AA001A`).
- PPSA99575: minimal `title_min.c` test with PS5LM's exact param also failed.
  It was moved to `/data/psa-min-99575-backup2`; PS5LM was restored to
  `/data/homebrew/PPSA99575` and re-registered
  (`...PS5LMVULKAN00001`, version `01.011.000`).
- Diagnostic builds: `build-title-min-v1`, `build-title-min-99575`,
  `build-title-min-99575-ps5lm`; `src/title_min.c`; `--main-source`/`--param`
  options in `build_title.py`.

Link experiments (8 November 2026, late):

- `app_crt.cpp` compiled with `-fno-exceptions -fno-rtti` produced a
  byte-identical eboot (`c2ac7a60...`); not the cause.
- `PS5_Vulkan/build/host/ps5-native-tool` and
  `build/runtime-shim/ps5-native-tool` are byte-identical (`20e3be90...`);
  not the cause.
- Using `ps5-pie-unwind.ld` instead of `ps5-pie.ld` produced a byte-identical
  eboot; not the cause.
- Padding the minimal title to 50,437,411 bytes did not change the launch
  result; not a minimum-size rule.
- The compat archive (`compat_app.c`) is not referenced by the minimal title
  and is not pulled; no byte change.
- Adding PS5LM's `--wrap=sceAgcInit` fails the link with undefined
  `__wrap_sceAgcInit`; PS5LM supplies that symbol in its app/kit. This and the
  full PS5LM link recipe are the remaining difference.
- `_start` disassembly is instruction-identical between PS5LM and our title;
  only the address of the local FPU-init callee differs because of layout.
  The CRT code itself is not the difference.
- Adding a minimal `sceVideoOutOpen` / register-buffers / submit-flip
  handshake (`build-title-min-display-v1`, from `gpu-broker/display.cpp`)
  still failed before `main`; neither `/data/PS5LM/display.log` nor the marker
  appeared. A headless title is not the cause.

The custom title/CRT path is **superseded for the app**. It still fails with
`0x80AA001A` and remains unresolved; do not change PLE code for it. The app
now uses the kit's title container, which starts on the same console.

## Historical continuation (superseded 9 November 2026)

The earlier continuation plan — connect the session graph, add tokenizer,
sampling, the HTTP loop and live status, then replace the demo snapshot — is
complete; the current sections above are the source of truth. The old
`4a1d82...` UI-only eboot and the “zero native output tokens” note are
historical. The installed engine build is `3d25c260...` and it has generated
real tokens. No commit was requested.
