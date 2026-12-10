# Native PS5 Strata: second completion audit

9 November 2026. Reviewer notes on the state of this tree after the fixes
recorded in [strata-missing-audit-2-fixes.md](strata-missing-audit-2-fixes.md).

This document is an assessment, not a claim of native qualification. No console
was contacted, restarted or benchmarked to write it, and no native speed number
appears here.

## 1. What the second audit found, and where each item stands

The audit's own table is not repeated. Each finding is listed with its current
state, the source that now implements it, the test that holds it, and what is
still unproven.

| # | Finding | State | Source | Test | Unproven |
| --- | --- | --- | --- | --- | --- |
| 1 | Partial draft rejection lost accepted tokens | Fixed | `src/strata_engine.cpp` records the replayed prefix once; `GenerateResult` carries `evaluated_tokens`/`committed_tokens`/`committed_ids` | `engine-accounting` (full, partial, reject-at-0, boundary) + `partial-rejection.json` | Nothing on the host path; native A/B still needs a console |
| 2 | Full QSA checkpoint restored only CPU caches | Fixed | `QsaAttentionGpu::restore`, `QsaScoresGpu::restore`, `QsaLayerCompute::restore` | `qsa_restore_cases` (4 stage combinations) + `qsa-restore.json` | Nothing on the host path |
| 3 | Failed construction left changed limits | Fixed | `ExecutorLimitGuard` in `qwen4exp_session.cpp` | `test_session.cpp` failure/success cases + `allocation-failure.json` | Nothing on the host path |
| 4 | Batch validation weaker than synchronous | Fixed | shared `validate_quant_call` in `vulkan_compute.cpp` | batch rejection cases in `vulkan-operators` | A malformed request never reaches the shader; no native fault injection is claimed |
| 5 | Overlapping download timing | Fixed | `download_s` starts after the fence wait | covered by the operator suite's counters | Per-operator GPU timestamps still absent |
| 6 | Native app did not select GPU paths | Fixed (opt-in) | `StrataEngine::Config` presets, `STRATA_GPU_PRESET`, `/health` fields | `gpu-preset`, `http-server` | Which preset is actually faster on the console |
| 7 | Global LRU useless for layer-ordered decode | Addressed (policy) | `ExpertStreamConfig::layer_partitioned` | cyclic replay: 0→16 hits | Capacity from measured native memory |
| 8 | Profiler could not explain wall time | Improved | `storage_ms`, `trunk_ms`, `head_ms`, cache bytes, non-overlapping download | response fields + tests | Per-operator timing, physical I/O |
| 9 | Stop match chose the first configured string | Fixed | `find_stop()` | `stop-match` suite | Nothing on the host path |
| 10 | SSE streaming, exact prefix reuse | Implemented (opt-in for reuse) | `SseStream`, `on_text`, bounded prefix checkpoint | `http-server`, `engine-accounting` | Native throughput effect |
| 11 | Context fixed at 32K, geometry partly unused | Fixed | `Config::context_tokens`, plan geometry fields | `memory-plan`, `session-trunk` | Native placement/fragmentation |
| 12 | Dense constructors could starve later matrices | Fixed | dense floor in `reserve_dense_resident` | `vulkan-operators`, `session-trunk` | Native placement policy |
| 13 | MTP/DFlash absent | Implemented on host, unmeasured | `MtpDrafter`, `load_mtp_weights`, `enable_mtp`, `tools/pack_mtp_native.py` | `mtp-drafter`: identical greedy IDs with a real and an all-zero drafter | The pack must be built from the BF16 checkpoint; acceptance and throughput are unmeasured |
| 14 | No native 2K/1,000-output qualification | Blocked | `tools/qualify_native.py` with build/model/preset identity | `qualification-tool` (host stub) | The console run itself |

## 2. What is verified, and how

Everything below was produced in this tree on the host. It is parity and
behaviour evidence, not throughput evidence.

- **34/34 CTest suites pass** in Release (`results/audit2-fixes-2026-11-09/ctest.log`)
  and under ASan/UBSan (`ctest-sanitize.log`).
- **591 operator cases / 5,185,717 comparisons**, worst scaled error
  `2.38418579e-6` against tolerance `2e-5`, on the host Intel Arc MTL
  (`vulkan-operators.json`). No PS5 GPU was used.
- The three audit defects now report `defect_observed:false`:
  - partial rejection: final position 9 of expected 9, IDs equal, accounting OK;
  - QSA restore: `1.86264515e-8`, the same as the control;
  - constructor failure: limits unchanged at 512 MiB / 32 MiB.
- The cyclic cache replay is part of `expert-stream` and prints
  `global 0 hits / 18 evictions`, `partitioned 16 hits / 0 evictions`.

## 3. What is not verified

1. **Native speed.** The only sustained native diagnostic predates this work
   (0.710573 decode t/s, 13-token prompt, 1,000 forced outputs). The newest
   source has no native timing. The 20/30 decode and 250/350 prefill targets are
   unachieved.
2. **Native parity of the GPU stages.** They are parity-tested on the host
   device. The console's RADV path has not run them.
3. **Cache usefulness with real routes.** The policy and route capture exist;
   no native route trace has been recorded, so the capacity choice is open.
4. **Memory placement.** The plan and the dense floor are enforced bounds on
   tracked allocations and estimated CPU/checkpoint categories. Actual
   fragmentation and high-water on the console are unknown.
5. **Streaming and prefix reuse under load.** Both are tested on the host; their
   interaction with the console's networking and its storage latency is not.

## 4. Recommended order from here

1. Rebuild the title from this source and correlate its build id with the
   artifacts that were tested here.
2. Run `tools/qualify_native.py` with `--expect-build`, `--expect-model`,
   `--expect-preset reference` and a 2K prompt for a baseline, then repeat with
   `STRATA_GPU_PRESET=qsa` and `all` on the same workload. Keep every receipt.
3. Capture a route trace with `"route_trace": 65536` during the baseline run and
   size the expert cache from it plus the measured remaining memory.
4. Only then consider further device chaining or tile changes, keeping only
   changes that improve the same native workload with parity intact.
5. Build the MTP pack from the BF16 checkpoint (`tools/mtp_fetch.py fetch`,
   `ps5-native/tools/pack_mtp_native.py`) and measure draft acceptance and
   throughput on the console. The drafter itself is host-tested; no DFlash2 pack
   exists for this model.

The running console title was not rebuilt, deployed or restarted for any of the
work recorded here.
