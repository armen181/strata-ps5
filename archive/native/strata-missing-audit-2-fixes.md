# Native PS5 Strata: second-audit fixes

9 November 2026, after [strata-missing-audit-2.md](strata-missing-audit-2.md).
This file records what was changed for each audit item, what was measured, and
what remains open. The audit itself is not edited.

Host-only work. No console was contacted, restarted or benchmarked, and no
native numerical or performance claim is made here.

## Validation

```sh
cmake -S ps5-native -B ps5-native/build-completion-audit2-2026-11-09 \
  -G Ninja -DCMAKE_BUILD_TYPE=Release -DPS5_NATIVE_VULKAN_OPERATORS=ON \
  -DVulkan_INCLUDE_DIR="$PWD/ps5-native/build-deps/Vulkan-Headers/include" \
  -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build ps5-native/build-completion-audit2-2026-11-09 -j 4
ctest --test-dir ps5-native/build-completion-audit2-2026-11-09 --output-on-failure -j 4
```

- **34/34 host CTest suites pass** (30 at the first audit, 3 added for the
  audit fixes, 1 added for the MTP drafter, 2 extended).
  Log: `results/audit2-fixes-2026-11-09/ctest.log`.
- The same suites pass under ASan/UBSan:
  `results/audit2-fixes-2026-11-09/ctest-sanitize.log`.
- The cyclic cache replay prints `global 0 hits / 18 evictions`,
  `partitioned 16 hits / 0 evictions`; receipt:
  `results/audit2-fixes-2026-11-09/cyclic-cache.json`.
- Vulkan operator suite: **591 cases / 5,185,717 comparisons**, worst scaled
  error `2.38418579e-6` against tolerance `2e-5`, on the host Intel Arc MTL
  device. Receipt: `results/audit2-fixes-2026-11-09/vulkan-operators.json`.
- The audit's three defect probes were re-run against the fixed source; all
  three now report `defect_observed:false`:
  partial rejection (`results/audit2-fixes-2026-11-09/partial-rejection.json`),
  QSA restore (`results/audit2-fixes-2026-11-09/qsa-restore.json`),
  constructor limits (`results/audit2-fixes-2026-11-09/allocation-failure.json`).

## 1. Partial draft rejection lost accepted output tokens

Source: `src/strata_engine.cpp`. The mismatch branch restored the draft window,
re-evaluated the accepted prefix and never called `record()` for those tokens.
They were committed in the session but absent from `ids`, `completion_tokens`,
the progress callbacks and the output text.

Fix:

- Every accepted prefix token is recorded exactly once after the replay.
- `GenerateResult` now carries `evaluated_tokens`, `committed_tokens` and
  `committed_ids`. After a complete run `prompt_tokens + evaluated_tokens` must
  equal `committed_tokens`, and the committed suffix must equal `ids` minus the
  intentionally unevaluated final token.
- Draft batches are capped by the remaining context and by the positions the
  admission check reserved (`prompt + max_tokens - 1`), not only by the window.
- `GenerateOptions::proposer` is a production seam for a fault-injected drafter;
  the maintained test injects through it instead of patching a symbol.

Test: the new `engine-accounting` suite runs the real engine, session, sampler
and verifier on the tiny complete fixture and covers full acceptance, partial
acceptance at index 1, forced rejection at index 0, a context-boundary prompt
and a stream/stop-string run. It also asserts that streaming text equals the
blocking text.

Probe re-run: prompt 4, output 6, accepted 1, rejected 1, replayed 1,
evaluated 5, final position **9 = expected 9**, IDs equal, accounting OK.

## 2. A full QSA checkpoint restored only CPU caches

Source: `QsaLayerCompute::restore()` delegated only to `QsaState::restore()`,
leaving the previous sequence's device KV cache and pooled score rows in place.
The probe measured `0.128221303` after reset, a different prefix and a restore.

Fix:

- `QsaState` exposes its authoritative persistent cache (`key_cache()`,
  `value_cache()`, `pooled_cache()`), valid with zero cells.
- `QsaAttentionGpu::restore()` clears and repopulates the device KV cache from
  the CPU arrays; `QsaScoresGpu::restore()` does the same for pooled rows and
  zeroes rows past the restored block count.
- `QsaLayerCompute::restore()` restores the CPU state first, then repopulates
  every enabled device stage from it. Selection and scores stay derived state.

Tests: `qsa_layer_cases.hpp` gained `qsa_restore_cases`, which covers
attention-only, attention+scores, every stage and tiled projections. Each case
evaluates prefix A, checkpoints, resets, evaluates a different prefix B,
restores A and requires parity with a cold CPU run; a shorter restored prefix is
also required to forget the longer device history.

Probe re-run: control `1.86264515e-8`, restored **`1.86264515e-8`**, defect
false.

## 3. Failed construction left changed GPU limits

`Qwen4ExpSession`'s constructor changed the shared executor's allocation and
dense limits and only the destructor restored them. A throwing constructor never
runs it. The probe measured a 512 MiB limit becoming 13.8 GB and a 32 MiB dense
limit becoming 4 GiB.

Fix: an `ExecutorLimitGuard` installed before the first policy change restores
both limits if any later constructor step throws. `release()` transfers
ownership to the fully constructed session, whose destructor then restores them
as before.

Test: `test_session.cpp` fails a planned session after the limits change and
asserts unchanged policy limits, unchanged tracked/dense bytes, and that a
successful session still installs and later restores its limits. The probe now
reports `defect_observed:false` with both limits unchanged.

## 4. Batch validation was weaker than synchronous validation

`dispatch_batch()` checked only quant input/output sizes. Fix: one shared
`validate_quant_call()` now serves both paths and checks the row type via
`quant_row_bytes()`, the whole packed-weight extent, the row stride, the output
view, the input size and the format's codebook size.

Test: `test_vulkan_operators.cpp` drives the same valid request through
`dispatch_batch` and then one invalid variant per field (unsupported type, short
stride, truncated packed weight, offset outside the buffer, output view past the
buffer, partial block width, truncated codebook) and requires each to be
refused.

## 5. Timing counters

- `download_s` in the batch path started from `wait_start`, so it repeated time
  already counted in `wait_s`. It now starts after the fence wait.
- New disjoint measurements in every chat response: `storage_ms` (time inside
  the model reader, measured at the `ReadSource` boundary), `trunk_ms` and
  `head_ms`. Together with the GPU counters they account for the decoder without
  summing overlapping quantities.
- `GenerateResult` reports cache hit/miss **bytes** as well as entry counts.
- Still open: per-operator GPU timestamps and physical SSD traffic (logical
  model read bytes are not physical I/O).

## 6. GPU presets and build identity

- New `gpu_preset.{hpp,cpp}` defines `reference`, `qsa-attention`, `qsa` and
  `all`, applies them by name and reports the effective flags as JSON.
- `app/strata/engine_thread.cpp` reads `STRATA_GPU_PRESET`, logs the choice, and
  publishes the effective preset, the model manifest hashes, model bytes and
  context in `/health` and in every chat response. The default remains
  `reference` (all device stages off), so the deployed title is unchanged unless
  a candidate is requested explicitly.
- The build identifier still comes from `build_engine.sh` over the two engine
  archives and the app sources compiled into the title.
- Test: new `gpu-preset` suite.

## 7. Expert cache retention and route capture

- The cyclic replay from the audit (eight layer-ordered keys, six cache slots,
  three laps) was added as a maintained case. Global LRU: **0 hits /
  18 evictions**; a layer-partitioned cache: **16 hits / 0 evictions** at the
  cost of one extra slot per layer.
- `ExpertStreamConfig::layer_partitioned` selects the partitioned victim policy:
  a layer over quota evicts only its own LRU entry, so a decode step cannot evict
  another layer's expert. `ExpertStream::validate()` checks per-layer quotas.
  `Qwen4ExpSession::Config::expert_cache_layer_partitioned` defaults to true for
  a planned session and falls back to global LRU when the plan cannot afford one
  slot per layer.
- `ExpertCacheStats` and the chat response now report `hit_bytes`/`miss_bytes`.
- `ExpertStream::start_route_trace()` records every admitted
  `(layer, expert, hit)` in call order, bounded by a cap. `Qwen4ExpSession`
  forwards it, `GenerateResult::route_trace` carries it, and a chat request can
  ask for it with `"route_trace": N` (0..65536). This is real routing, which a
  retention study can replay, rather than a synthetic pattern.

Still open: choosing the actual cache capacity from the remaining memory and
recording avoided read time per configuration. The policy and the capture exist;
the capacity decision needs native data.

## 8. Service features

- **Stop matching**: the first configured string that matched anywhere was
  returned. New `find_stop()` returns the earliest complete occurrence among all
  strings, ties by longest match then list order, and ignores empty entries. New
  `stop-match` suite covers earliest/match, overlapping matches, ties, duplicate
  entries, split UTF-8 and malformed bytes.
- **Streaming**: `stream:true` now returns a chunked Server-Sent Events stream
  (`text/event-stream`). The header is sent before generation, one
  `chat.completion.chunk` per released text fragment, then a final chunk with the
  stop reason, usage and the same `strata` metrics object, then `data: [DONE]`.
  The engine drives it through `GenerateOptions::on_text`, which only releases
  bytes that cannot still become a stop match and never splits a UTF-8
  character; the concatenation of every chunk equals the blocking response text
  exactly. A failure after the header is reported inside the stream.
  `HttpServer::set_prefix_cache_cap` and request field `prefix_cache` are the
  opt-in switch; the title enables it from `STRATA_PREFIX_CACHE`.
- **Exact prefix reuse**: opt-in and bounded. A completed request stores one
  full sequence checkpoint when it fits `max_bytes`. A later prompt that extends
  it restores that checkpoint (no model reads), evaluates only the new suffix,
  and reports `prefix_cache_hits`, `prefix_cache_reused_tokens` and
  `prefix_cache_bytes`. The maintained `engine-accounting` test asserts: cold run
  has no hit, repeated prompt reuses the whole prefix with unchanged IDs, an
  extended prompt reuses only its shared prefix and matches a cold run, and an
  undersized cap stores nothing.

## 9. Memory accounting

- `Qwen4ExpSession::Config::context_tokens` now governs the QSA state footprint,
  the memory plan and the admission check. It was hard-coded to 32K.
- `MemoryPlanGeometry` carries the QSA and GDN geometry (head counts,
  dimensions, block, state size, convolution kernel); the plan's QSA and GDN
  state estimates and the device QSA caches follow the model instead of compiled
  defaults.
- `MemoryPlan::checkpoint_bytes` reports one full checkpoint separately from
  planned/live bytes. `Qwen4ExpSession::checkpoint_bytes()` returns an upper
  bound computed from the same components, and the session test asserts it never
  under-reserves the blob it just produced.
- Dense constructors: the aggregate ledger now keeps a minimum tile for every
  dense matrix the session still has to construct
  (`set_dense_pending_allocations(count, min_tile)`), so an early matrix cannot
  make a later constructor fail. Tested both directly and through a planned
  session.
- Chat responses separate `planned_bytes`, `planned_qsa_gpu_bytes`,
  `planned_checkpoint_bytes`, `cpu_reserved_bytes`, `gpu_allocated_bytes`,
  `gpu_peak_allocated_bytes`, `dense_resident_bytes` and `expert_cache_slots`.

Still open: shared scratch/suballocation across executors and a measured
placement policy; CPU allocation high-water is still estimated, not tracked.

## 10. Qualification tooling

- `tools/qualify_native.py` now defaults to `--expect-min-prompt-tokens 2048`
  (the primary qualification workload), can require `--expect-model` and
  `--expect-preset`, records the effective preset and stage flags, the model
  identity, and `evaluated_tokens`/`committed_tokens`. It fails a run whose
  prompt plus evaluated tokens differs from the committed length, or whose
  `/health` does not report streaming support.
- Still no native qualification run: it needs the console and a rebuilt title.

## 11. MTP draft layer (native)

The model ships one multi-token-prediction block. The Linux engine reads it from
the BF16 checkpoint (`src/core/mtp.cpp`); the native port now reads the same
tensors from a native pack.

- **Asset pipeline.** `tools/mtp_fetch.py fetch` (Linux tree) downloads the 31
  `mtp.*` tensors by HTTP range; `ps5-native/tools/pack_mtp_native.py` writes the
  28 the drafter reads (the indexer's three are skipped because attention is
  dense) as one GGUF. Names are the checkpoint's; rows are GGUF order
  `[in, out, experts]`; norms are F32 and raw, and the loader adds the
  GemmaRMSNorm `+1`; dense projections are Q8_0/BF16 and routed experts Q2_0.
  `--dense f32 --experts f32` exists so a pack can be built at the tiny test
  geometry, where the inner widths are not whole quantized blocks.
- **Fused experts.** The checkpoint stores gate and up interleaved in one
  `gate_up_proj` tensor `[experts][2*ff][hidden]`. `ExpertSpan::stride` and
  `expert_stride()` let the existing streamed reader address one expert's pair,
  so no relayout and no second reader is needed.
- **Drafter.** `MtpDrafter` builds one cell per position from the trunk's own
  final residual (`sync`, plus `commit` for the single-token decode path) and
  runs the layer with the trunk's existing executors: `HcCompute`, `QsaState`
  (`step_dense`, no indexer), `DenseCompute`, `ExpertCompute`/`MoeCompute`, and
  the trunk's output head through `Qwen4ExpSession::project_head`. Cells are
  formed in order; `rollback` drops the speculative tail, and a failed chain
  leaves nothing half-formed.
- **Engine.** `enable_mtp()`, `SpeculationOptions::UseDrafter::mtp`,
  `mtp_warm_tokens`, and `GenerateResult::mtp_enabled/mtp_drafts/mtp_note`. The
  drafter is warmed from the prefill window the session still holds, and after
  each verify window its cells for the accepted positions are rebuilt from the
  trunk's residuals, so the chain cannot drift away from the trunk.
- **Opt-in surfaces.** The title reads `STRATA_MTP_PACK=<path>` and enables the
  drafter only when it is set and the pack loads. `/health` then lists `mtp`
  among the speculation kinds, and a request selects it with
  `{"speculation": {"kind": "mtp", "max_draft_tokens": N, "warm_tokens": M}}`.
  With no pack, that request is a 400 — never a silent fallback to the suffix
  drafter. The response reports `speculation.kind`, `mtp_drafts` and `mtp_note`.
- **Test.** `mtp-drafter` builds the trunk fixture, a synthetic
  `mtp_fetch.py` directory and the pack through the real packer, then asserts:
  `sync` forms `count-1` cells; cell `p` predicts position `p+2`; `propose`
  chains and forms cells in order; `rollback` and `commit` keep the order; and
  greedy IDs are byte-identical with a real drafter and with an all-zero one.
  Host run: real drafter 48 drafts / 42 accepted / 0 rollbacks; all-zero drafter
  216 drafts / 50 rollbacks; both reproduce the plain greedy IDs.

Not measured: draft acceptance on the real model, throughput, and console
behaviour. The shipped GSQ-RCO GGUF has no `mtp.*` tensors, so a user must build
the pack from the BF16 checkpoint before enabling MTP.

## Still open

1. MTP: the drafter, the native packer and the engine wiring are implemented and
   host-tested (see section 11). What is still open is the pack itself — the
   shipped GSQ-RCO GGUF has no `mtp.*` tensors, so it must be built from the BF16
   checkpoint — and every real-model number: draft acceptance, throughput and
   console behaviour. DFlash2 has no pack for this model.
2. Native 2K/1,000-output qualification and context/stability evidence: no
   console run was performed. The receipt tool and the identity fields are ready.
3. Per-operator GPU timestamps, physical storage traffic and CPU time by
   thread/phase.
4. HC low-rank `SiLU` and the PLE hash/table gather remain on the CPU; QSA
   selection expands cells on the CPU by design.
5. Choosing the expert-cache capacity from measured native remaining memory, and
   reporting avoided read time.
6. 20/30 decode and 250/350 prefill t/s remain unachieved and unmeasured on the
   new source.

The running console title was not rebuilt, deployed or restarted.
