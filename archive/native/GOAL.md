# Goal: finish the native PS5 Strata audits

Last updated: 10 November 2026.

## Objective

Close every remaining item in [strata-missing-audit.md](strata-missing-audit.md)
and [strata-missing-audit-2.md](strata-missing-audit-2.md) without inventing
measurements, assets or console results. Keep the Linux engine and the running
console title untouched.

## Definition of done

- The host build and every maintained host test pass, in Release and under
  ASan/UBSan.
- Each audit item is either implemented and tested, or blocked with evidence.
- Claims distinguish host parity from native measurement.
- The installed console title is only replaced after an explicit rebuild and
  deployment decision.

## Remaining open items

Record: [strata-missing-open-fixes.md](strata-missing-open-fixes.md).

| Item | Status | Where |
| --- | --- | --- |
| Compact prefix snapshots | Done | active-prefix serialization; 2K prompt 104 MB, 8K 415 MB, full 32K 1.66 GB; 123.9 MB hit on the console |
| Real MTP pack (BF16 checkpoint) | Done | `mtp-bf16/mtp-native.gguf`, 822,153,824 bytes, loaded on the console, provenance `4ef37223…` |
| Console validation | **Done for the quick sections** | build `69d243532438b826` on the PS5; health, greedy, SSE, prefix cache, MTP and route trace all pass (record (`results/console-2026-11-10/README.md`)) |
| 2K / 1,000-output qualification | Running | three repeats on the console |
| MTP draft acceptance | First measurement | 21 of 48 drafts on one 48-token request, IDs identical; not a model-wide rate |
| Cache-retention evidence | First measurement | real routes: partition gives 0 empty layers (global leaves 35–41), equal hits at 64/126, global +2,092 at 510 |

## Status after the fourth audit

Report: [strata-missing-audit-4.md](strata-missing-audit-4.md). Fix record:
[strata-missing-audit-4-fixes.md](strata-missing-audit-4-fixes.md). It
independently re-verified the third-audit fixes (35/35 suites, fresh build,
probes recompiled from source) and found three new defects in the repair itself
plus one deployment gap. All four are now fixed:

| Item | Status | Evidence |
| --- | --- | --- |
| Dashboard reports the default context when `engine.conf` overrides it | Done | `strata_live_context()` from the same value the session admits; `mtp-drafter`/plan tests unaffected |
| MTP packer accepts an incomplete fetch (router unchecked) | Done | `expected_names()` covers all 28; each missing tensor and an unknown name are refused by name; probe `packer_refused:true` |
| Console checklist names a `/health` field that does not exist | Done | guide says `preset` and lists the new MTP fields |
| MTP memory not admitted by the plan or published | Done | `MemoryPlan::gpu_unreserved_bytes`, `resident_budget` checked before allocation, six new `/health` fields |

## Status after the third audit

Full record: [strata-missing-audit-3-fixes.md](strata-missing-audit-3-fixes.md).
The four defects the review reproduced are fixed and covered by tests; the
ineffective prefix-cache configuration is now refused explicitly, and the title
reads its settings from `/data/strata/engine.conf`. The title was linked from
this source and has not been run on a console.

## Status after the second audit

Full record: [strata-missing-audit-2-fixes.md](strata-missing-audit-2-fixes.md).

| Item | Status | Evidence / blocker |
| --- | --- | --- |
| Partial draft rejection lost accepted tokens | Done | replay records the prefix once; `evaluated_tokens`/`committed_tokens`; `engine-accounting` |
| GPU QSA full checkpoint restore | Done | device KV/pooled repopulated from CPU; `qsa_restore_cases`; probe `1.86e-8` |
| Constructor failure left changed limits | Done | `ExecutorLimitGuard`; `test_session`; probe limits unchanged |
| Batch validator parity | Done | shared `validate_quant_call()`; batch rejection cases |
| Overlapping download timing | Done | `download_s` starts after the fence wait |
| Batch timing attribution | Done | `storage_ms`, `trunk_ms`, `head_ms`, cache bytes |
| Explicit native GPU presets | Done | `gpu_preset.*`, `STRATA_GPU_PRESET`, `/health` fields |
| Build identity published | Done | `/health` and chat carry the build id and preset |
| Global LRU was useless for layer-ordered decode | Done (policy) | layer-partitioned cache, 0→16 hits on the audit replay |
| Expert cache capacity from real memory | Open | needs native remaining-memory data |
| Route capture for retention studies | Done | `start_route_trace()`, `route_trace` request field |
| Stop matching chose the first configured string | Done | `find_stop()`; `stop-match` suite |
| SSE token streaming | Done | chunked `text/event-stream`; `on_text`; HTTP test |
| Exact prefix reuse | Done (opt-in) | bounded checkpoint cache; `engine-accounting` |
| Context fixed at 32K | Done | `Config::context_tokens` drives plan/state/admission |
| Geometry carried into all GPU estimates | Done | plan geometry fields for QSA/GDN |
| Checkpoint cost from admission | Done (reported) | `MemoryPlan::checkpoint_bytes`, `checkpoint_bytes()` |
| Dense constructor starvation | Done | per-matrix minimum tile floor |
| Shared scratch/suballocation | Open | needs a measured placement policy |
| MTP/DFlash | Done on host (native pack + drafter); acceptance unmeasured | `MtpDrafter`, `tools/pack_mtp_native.py`, `mtp-drafter` suite; needs the BF16 checkpoint pack and a console run |
| Third audit: MTP per-stream projection | Done | `fc_hidden` projects `streams` rows; numeric check `2.98e-08` |
| Third audit: MTP commit provenance | Done | confirmed/speculative cells; probe 3→2 cells, `defect_observed:false` |
| Third audit: UTF-8 stop window | Done | `utf8_releasable`; probe chunks all valid, invalid indices `[]` |
| Third audit: cache quota enforcement | Done | exact per-layer quotas; invariants pass, no empty layer |
| Third audit: ineffective prefix cache | Resolved by explicit disable | title refuses it when a full checkpoint exceeds the cap |
| Third audit: native settings | Done | `/data/strata/engine.conf`, published in `/health`; `title-config` suite |
| Native 2K/1,000-output qualification | Blocked | requires the console and a rebuilt title |
| Per-operator GPU timestamps, physical I/O | Open | needs native profiling |
| Native CPU-vs-GPU stage comparison | Open | needs native measurement |
| 20/30 decode, 250/350 prefill t/s | Unachieved | not measured on the new source |

## Current validation

```sh
ctest --test-dir ps5-native/build-completion-audit2-2026-11-09 --output-on-failure -j 4
ctest --test-dir ps5-native/build-audit2-sanitize-2026-11-09 --output-on-failure -j 2
```

- **36/36 host CTest suites pass**, Release and ASan/UBSan.
- Vulkan operators: **591 cases / 5,185,717 comparisons**, worst scaled error
  `2.38418579e-6`, tolerance `2e-5`, host Intel Arc MTL.
- The audit's three defect probes report `defect_observed:false`.
- No native performance claim is made.

## Hard blockers

1. **MTP acceptance is unmeasured.** The drafter and its packer are implemented
   and tested on the host, but the shipped GSQ-RCO pack has no `mtp.*` tensors,
   so a pack must be built from the BF16 checkpoint first
   (`tools/mtp_fetch.py fetch`, then `ps5-native/tools/pack_mtp_native.py`), and
   no draft-acceptance or throughput number has been produced on the console.
2. **Native qualification** cannot be produced here; the receipt tool is ready
   and now records build, model, preset and token accounting.
3. A measured CPU-vs-GPU stage comparison and expert-cache capacity choice need
   a console run.
4. **Console validation** of the current title has not been performed. The
   checklist is [docs/CONSOLE_VALIDATION.md](docs/CONSOLE_VALIDATION.md); the
   last linked eboot is sha256
   `af1f6b57a06400a4f8ba168896817b3770ae696001b75b72c60e7a2643cb876e`
   (50,712,885 bytes), not deployed.

## MTP draft layer (host implementation)

Strata's model ships one multi-token-prediction block. The Linux engine has
read it since plan v0.3 (`src/core/mtp.cpp`); this port now does too, through the
same checkpoint tensors and the same indexing:

- cell `p` pairs the trunk's final multi-stream residual at position `p` with the
  token at `p+1`, at RoPE position `p`, and predicts the token at `p+2`;
- `e = fc_embedding * rms(embed(tok))`, `h = fc_hidden` per stream on
  `rms(R)`, `R' = h + e`, then attention hyper-connection, dense QSA attention on
  the layer's own K/V, MLP hyper-connection, MoE, residual write, the layer's own
  final mixer and the trunk's output head;
- attention is **dense** over the cells the layer has seen. That equals the
  model's own block selection below the indexer window, so the three indexer
  tensors are not packed or read.

`tools/pack_mtp_native.py` writes the 28 tensors the loader reads (the 31
checkpoint tensors minus the indexer's three) as a plain GGUF with checkpoint
names, GGUF row order `[in, out, experts]`, F32 raw norms (the loader adds the
GemmaRMSNorm `+1`), Q8_0/BF16 dense rows and Q2_0 routed experts. The fused
`gate_up_proj` keeps the checkpoint's layout through `ExpertSpan::stride`, so the
existing streamed expert reader serves it unchanged.

Drafts are proposals only: the verifier decides every token, so a wrong draft
costs work and never output. The `mtp-drafter` suite asserts exactly that on the
tiny fixture — real drafter and an all-zero drafter both reproduce plain greedy
IDs (48 drafts / 42 accepted / 0 rollbacks and 216 drafts / 50 rollbacks
respectively, host run). Draft acceptance on the real model is **not measured**.

To enable it:

```sh
python tools/mtp_fetch.py fetch --out mtp-bf16
python ps5-native/tools/pack_mtp_native.py --src mtp-bf16 --out mtp-native.gguf
# then start the title with the pack, and ask per request:
STRATA_MTP_PACK=/data/mtp-native.gguf <title>
#   {"speculation": {"kind": "mtp", "max_draft_tokens": 4}}
```

`/health` lists `mtp` among the speculation kinds only when a pack is loaded;
asking for it otherwise is a 400, never a silent fallback.

