# Exact mode: no quality loss from speed shortcuts (12 November 2026)

The user's requirement (12 Nov): **no quality or accuracy loss because of speed**, decode 35 t/s in thinking mode with
an 8K prompt in a 128K context, prefill 450 t/s. This folder is the work on that. Every number is measured on the
console (`ps5@<ps5-ip>`, PS5 Linux, gfx1013), model ISTA-DASLab Qwen3.8-Flash-Next IQ3_S, `p8k` fixture
(8,192-token prompt, 1,000 generated tokens, thinking on, app sampling), one fresh server per run.

## 1. What the served config was doing to quality

The config served after round 2 (`t06-c-keep.json`, engine `r22`) skips experts in two ways:

- `STRATA_PS5_VERIFY_ECAP=16` (+ `ECAP_RANK_FOLD=1`): in a verify window, the first row keeps its 10 experts and all
  draft rows together keep only the 6 heaviest extra entries; the rest get weight 0. About two thirds of the emitted
  tokens (and their K/V and GDN state) come from those rows.
- `STRATA_ROUTE_TAIL_SKIP=6`: an expert that every row ranks 7th-10th is skipped unless it is in the 2-slot GPU tier
  (the RAM cache is not consulted).

**Teacher-forced comparison** (spec 07's harness, `q38_quality2.py tf`): the same token sequence is forced through
each config's decode verify windows, and each position's distribution is compared with the exact model's. Set `tfs`:
4 reference texts of 1,000 tokens (code, docs, English, multilingual) + 2 recall items over an 8K archive, 4,659
scored positions. Reference `TF-R0d` = exact (no cap, no tail skip).

| Config vs exact | KL nats/token, all | KL, free text | top-1 same, free text | KL, 8K recall | Δ log-prob of the real text |
| --- | ---: | ---: | ---: | ---: | ---: |
| exact, run again (`R0a`/`R0c` vs `R0d`) | **0.00000** | 0.00000 | 100% | — | 0 |
| **served (`L`: cap 16 + tail skip 6)** | **0.355** | 0.413 | **74.5%** | 0.007 | −0.243 |
| cap only (`E`) | 0.338 | 0.391 | 75.0% | 0.022 | −0.233 |
| tail skip only (`T`) | 0.080 | 0.093 | 87.9% | 0.002 | −0.012 |

For scale: upstream Strata accepts a tail skip of rank 7 (cache-aware) at teacher-forced KL 0.003-0.006 on its CUDA
setups (`docs/DETAILS.md` at `ffa80d7`). The served PS5 config is about **70x** that. Copying values from an 8K
archive survives it; free text (and thinking) changes on one token in four.

## 2. Exact mode

Exact = `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_PS5_VERIFY_ECAP` and `_ECAP_RANK_FOLD` unset. Everything else (drafting
with the MTP shortlist head, caches, read-ahead, kernels) is lossless.

**Speculative decoding is then exact:** the 1,000-token answer is bit-identical with `--spec 2`, `3` and `4`, with and
without lookup chains (seed 7 `ef5b959e…`, seed 13 `3c12648e…`). The teacher-forced harness gives KL 0.00000 between
two exact runs.

**A bug that exact mode exposed, fixed:** a window could need more cache slots of the largest size (layer 47's
IQ4_XS experts, 2,662,400 bytes) than were free, and the request failed with "demand overlap: selected expert
read/plan failed" (seed 7, and 1 of 6 TF items). Patch `spill-pool` (`exact_patch.py`, `STRATA_PS5_SPILL_POOL=16`):
the read goes to one of 16 mapped spill buffers (42 MB, reused per layer) instead. Engine `r24`
(`ce2c7949…` = r22's 28 patches + `hot-large-extra` + `spill-pool`). After it: 6/6 TF items, 0 failures in every
run since; 2-3 spill reads per request.

**Speed (exact, r24):**

| Config | decode s7 / s13 | thinking s7 / s13 | MB read per token | ms per window |
| --- | ---: | ---: | ---: | ---: |
| served lossy (r22, for comparison) | 39.64 / 39.63 | 31.56 / 31.00 | 100-102 | 76-78 |
| exact, `--spec 4` | 15.69 / 15.12 | 14.22 / 13.34 | 309-322 | 207-213 |
| exact + ring 256 + header fold | 15.32 / 14.86 | 13.61 / 12.89 | 318-330 | 214-220 |
| exact + ring 256 + fold + `--spec 3` (served now, `xG.json`) | 15.57 / 15.32 | 13.29 / 13.75 | 309-316 | 174-178 |
| … + `STRATA_PS5_PRED_AHEAD=8` | 15.38 / 14.57 | 13.75 / 13.02 | 319-332 | 213-224 |

**Why exact decode cannot reach 35 t/s here:** each token routes 10 of 512 experts in each of 48 layers; ~5 GB of the
50 GB of experts fit in RAM, and the exact model misses enough of them to read **~310-330 MB per token** from the SSD.
The SSD peaks at 6.6 GB/s, so exact decode is capped at about **20 t/s** even with perfect overlap (today the SSD is
busy ~75% of the time). 35 t/s needs ~150 MB per token, i.e. a cache about 3x larger than the RAM allows.

## 3. Prefill (exact arithmetic), 8K prompt

The cap and the tail skip do not touch prefill. The prefill arithmetic is unchanged (dense GEMMs with FP32 sums,
experts with FP16 partial sums flushed to FP32 every 32 terms: relative error 1.4e-3, 8x smaller than llama.cpp's
standard q8_1 path).

| Change | prefill t/s | TTFT s |
| --- | ---: | ---: |
| control | 369.1 | 22.4 |
| header fold (`STRATA_PS5_TURN_FOLD=1`) | 383.0 | 21.6 |
| stager ring 128 (`STRATA_STAGER_RING=128`) | 377.5 | 21.9 |
| stager ring 256 | 379.3 | 21.8 |
| **ring 256 + fold** | **398.7** | **20.8** |

The ring lets the SSD read more of a layer's experts while the GPU runs that layer's attention half; the "dequant"
stage (the GPU waiting for expert data) fell from 1.80 to 1.00 s. The decode cache is unchanged (1,632 MiB hot
extension in every arm); the RAM floor during prefill is 1.22 GB (gate 1.0).

`GPU_MAX_HW_QUEUES=2/4` changed nothing (369.4 / 368.1 / 368.2).

## 4. Files

| File | What |
| --- | --- |
| `exact_patch.py` | patches `hot-large-extra` and `spill-pool` (registered at the end of the console's `q38_variant_patches.py`) |
| `batch_b.sh`, `batch_c.sh`, `batch_d.sh` | the console runs above (logs `/data/build/q38-n12-batch-*.log`) |
| console `xS.json` / `xF.json` / `xG.json` | exact r24 / + ring 256 + fold / + `--spec 3` (served) |
| console `quality2/tf/TF-*` | teacher-forced rows (`R0a/b/c/d` exact, `L`, `E`, `T`) |

## 5. Later the same day

- Batch E (exact `xG`): `STRATA_PS5_REQUEST_FREQ_RESET=0` 15.58/15.33 t/s, `STRATA_PS5_HOT_FLOOR_MIB=640` 15.59/15.26
  (no change; the hot extension stays at 1,632 MiB, capped by `STRATA_PS5_HOT_ADAPT`). Profile: waitB 122.6 of
  174.6 ms per window. (The control arm reused an old name and returned stale numbers; compare with `n12d2`.)
- Batch F: the near-exact frontier (tail skip of the lowest ranks only, no cap); see `SPEED_OPTIONS.md` section 4.
- The internal SSD, USB storage, compression and memory findings: `SPEED_OPTIONS.md`.

## 6. Long prompts with the decode changes (batch K, 16-token runs, seed 7)

`xJ` = served exact config + `STRATA_PS5_CF_SHAPE=2`, `STRATA_PS5_HOT_DEV_MARGIN_MIB=off`, GTT limit 7,150 MiB, hot floors
768 MiB, ring 256 (engine `r27`). Batch J had shown two problems with it: the 64K prompt lost the layer-major path
(216.8 t/s) and the 120K prompt left only 466 MiB available (488.7 MB).

| Config | Prompt | Layer-major | Prefill t/s | Min. available |
| --- | --- | --- | ---: | ---: |
| `xJ` (ring 256) | 64K | declined (RAM admission) | 216.8 | 786 MiB |
| `xK64a` = `xJ` without the ring | 64K | yes, 8 super-chunks | 398.7 | 691 MiB |
| **`xK64b` = `xJ` + ring 128** | 64K | yes, 8 super-chunks | **406.1** | 521 MiB |
| `xJ` (ring 256) | 120K | off (no VRAM for a super-chunk) | 209.3 | 466 MiB |
| `xK120` = no ring, default floors | 120K | declined (RAM admission) | 214.2 | 764 MiB |

The 256-buffer ring pins ~680 MB during the prompt; 128 keeps the 64K prompt on the layer-major path. A 120K prompt
runs chunk-major (~210 t/s) with every config, as before these changes. The LAN server now runs `xK64b`.

## 7. Where exact decode loses time (batch L, p8k, 1,000 tokens)

**The drive alone on the real expert file** (`ssdbench`, random 2,046,400-byte reads over all 50.3 GB, io_uring,
drive at 50 °C): continuous 4+ reads in flight **6.61-6.62 GB/s**; 1 in flight 4.17; 2 in flight 6.19. Reads issued
as a batch and waited for together: 2 → 2.88 GB/s, 4 → 4.34, 6 → 5.16, 8 → 5.50, 12 → 5.86, 16 → 6.07. A token of 48
dependent steps of 7-10 reads (838 MB): 140.8 ms, 5.95 GB/s. (The 5.36 GB/s measured over a 50 GB span earlier in
the day did not repeat: the drive's state varies.)

**The drive during exact decode** (`inflight_probe`: `/sys/block/nvme0n1/inflight` polled every ~2 µs for 20 s of
the thinking phase; `inflight_stats.py`):

| Config | decode s7 / s13 | thinking s7 / s13 | MB/token | SSD busy | idle gaps | read rate while busy | read-ahead per window, share used |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `xJ` (read-ahead 4, rule rank 0-2) | 16.28 / 15.96 | 14.13 / 14.37 | 289 / 298 | 82.2% / 82.3% | 263-280/s, median 0.57-0.62 ms | 5.73-5.78 GB/s | 76-77, 0.89-0.90 |
| `xL1` = read-ahead 8, rule rank 0-4 | **17.10 / 16.28** | **14.71 / 15.38** | 305 / 314 | 88.9% / 88.4% | 177-187/s, median 0.50 ms | 5.78-5.87 GB/s | 153-156, 0.83-0.84 |
| `xL2` = read-ahead 8, rule weight ≥ 0.10 | 16.49 / — | 14.14 / — | 292 | 84.2% | 247/s | 5.73 GB/s | 95, 0.89 |
| `xL3` = `xJ` + `STRATA_SPEC_COST=1`, up to 4 drafts | 15.84 / — | 13.46 / — | 291 | 81.7% | 299/s | 5.64 GB/s | (2.24 tokens per window, 141.6 ms) |

Same answers in every arm (`23312b78…` seed 7, `390ef457…` seed 13). One idle gap per layer (48 layers × ~5.5
windows/s): the drive waits while the GPU finishes the layer and routes the next one (25.4-25.9 ms of each window).
**The rank 0-2 read-ahead can cover at most 21% of the misses** (RTR1 trace s7: 8.21 misses per layer-window; the
rank 0-2 candidates are 87-98% right but are mostly RAM-cache hits already). Reading ranks 0-4 too covers more:
+3.5% decode, +5.6% thinking (two-seed means), for +5.5% bytes. The cost-aware draft window (`xL3`) picks
narrower windows and is slower (−2.7% decode, −4.7% thinking): rejected.

The LAN config `xK64b` (ring 128) in the same batch, seed 7: prefill 394.8 t/s at 8K (ring 256: 394.6-397.3), decode
15.16, thinking 13.87, the same answer and the same 289.6 MB/token as `xJ`, but the drive delivered only 5.26 GB/s
while busy (5.73 for `xJ` 12 minutes earlier). The ring is released after the prompt, so this is drive-state
variance (~7% between back-to-back runs of the same decode path), not the config: comparisons need interleaved
control runs.

Bound: at 6.6 GB/s with every read overlapped, a window of ~820 MB takes ~125 ms, i.e. about **21-22 t/s** for
exact decode with today's cache. 35 t/s needs about half the bytes per token.

## 8. Read-ahead: how wide (batch M)

| Config | decode s7 / s13 | thinking s7 / s13 | MB/token | read-ahead per window, share used | SSD busy |
| --- | ---: | ---: | ---: | --- | ---: |
| `xM1` = every predicted expert (weight order), 8 reads, at once | 15.53 / 15.18 | 13.31 / 14.16 | 363 / 375 | 308-314, 0.68 | 94.5-95.1% |
| `xM2` = `xM1`, issued after the layer's own reads (`afterB`) | 14.83 / — | 13.27 / — | 364 | 309, 0.68 | 94.1% |

Same answers. Reading every predicted expert keeps the drive busy (95%) but a third of those reads are never used,
and at ~90% busy every wasted 2 MB read costs time: −5 to −9% against `xJ`. **Precision decides**: rank 0-2
candidates are ~95% right, rank 3-4 ~78%, the rest lower. The best width so far is rank 0-4 with 8 reads (`xL1`).

**A simple model fits all four seed-7 arms within 0.7 ms** (`xJ`, `xL2`, `xL1`, `xM1`): window ≈ 181.7 ms − 0.287 ms
per used read-ahead read + 0.536 ms per unused one. A wasted read costs more than the 0.31 ms the drive needs for it
(it delays the layer's own reads and evicts a cached expert), so a candidate is worth reading only above ~65%
precision. Rank 3-4 candidates (~78%) pass; ranks 5-9 do not.

## 9. Memory: hipMalloc rounds up (alloc_round.hip, server stopped)

300 allocations of 1-13 MiB (2,116.1 MiB requested) took **2,404.0 MiB** (`hipMemGetInfo` and `mem_info_gtt_used`
agree): 0.96 MiB per allocation, i.e. 2 MiB granules. One allocation of the same total took 2,118.0 MiB. The
engine's 300 native dense matrices (2,018.9 MiB of payload, one `cudaMalloc` each) therefore take ~2,238 MiB: this
is report 11's "unexplained 219 MiB". Patch `dense-arena` (`STRATA_PS5_DENSE_ARENA=1`, `exact_patch.py`) moves them
into one allocation after loading (device-to-device copy, bit for bit). Measured value of RAM for the cache (batch I):
+452 MiB of hot extension gave −5.7% bytes and +4.6% decode, so ~218 MiB is worth ~+2%.

`xM3` (rank 0-4, 12 reads per layer, engine `r28` = `r27` + `pred-limit16`), seed 7: 17.05 t/s decode, 14.38 thinking,
307 MB/token, 159 read-ahead reads per window (0.83 used): the same as 8 reads (`xL1`: 17.10 / 14.71, 153). The rank
0-4 list rarely holds more than 8 uncached experts; the rule, not the limit, sets the coverage. Seed 13: 16.74 / 15.15
(`xL1`: 16.28 / 15.38). Two-seed means 16.90 vs 16.69 decode: within the run-to-run spread.
`xM4` (16 reads): 17.10 / 16.77 decode, 14.73 / 15.17 thinking, 160 reads per window: identical to 12. The read
limit is not what holds the read-ahead back.

## 10. Two-stage read-ahead and the dense arena (batch N, engine `r29` = `r27` + `pred-limit16` + `pred-late` + `dense-arena`)

Interleaved order (seed 7: `xJ`, `xL1`, `xN2`, `xNr`, `xNa`; seed 13 reversed).

| Config | decode s7 / s13 | thinking s7 / s13 | MB/token | read-ahead per window, used | SSD busy |
| --- | ---: | ---: | ---: | --- | ---: |
| `xJ` (rank 0-2, 4 reads) | 16.26 / 15.95 | 13.72 / 14.12 | 290 / 299 | 76-77, 0.89-0.90 | 82.4-83.0% |
| `xL1` (rank 0-4, 8 reads) | 15.69 / 16.64 | 14.43 / 15.07 | 307 / 316 | 155-157, 0.83-0.84 | 88.6-90.8% |
| `xN2` = `xL1` + 2 late reads (any rank, after the layer's reads) | 17.49 / 16.25 | 15.12 / 15.58 | 316 / 325 | 191-195, 0.78-0.79 | 94.7-95.6% |
| `xNr` = rank 0-2 early (8) + rank 3-4 late (8) | 16.21 / 16.91 | 14.82 / 15.23 | 302 / 310 | 138-140, 0.83-0.84 | 91.1-92.2% |
| `xNa` = `xL1` + `STRATA_PS5_DENSE_ARENA=1` + hot cap 2560 | failed | | | | |

Two-seed means against the control in the same batch: `xL1` +0.4% decode / +6.0% thinking; **`xN2` +4.7% decode
(16.87 vs 16.11) / +10.3% thinking (15.35 vs 13.92)**, for +8.8% SSD bytes; `xNr` +2.8% / +8.0%. All answers
identical. Many late batches arrive after the next layer's plan began and are skipped (`stale` ~8,000 per run), so
the late reads that do run fill the gap without delaying the next layer.

`xNa` failed both seeds with "PS5 hot extension close failed": this engine parses `STRATA_PS5_DECODE_HOT_MIB` above
2,304 as invalid. The arena itself worked ("300 matrices in one 2019.1 MiB allocation"; VRAM free with everything
loaded 1,553 MiB instead of 1,339). Patch `hot-cap` (`STRATA_PS5_HOT_MAX_MIB`) lifts the 2,304 MiB limit for batch P.

## 11. RAM for the cache against SSD reads (batch P, engine `r30` = `r29` + `hot-cap`)

Every arm: `xN2` (rank 0-4 + 2 late reads) + `STRATA_PS5_DENSE_ARENA=1` + ring 128 + hot cap 4,096 MiB; swept the RAM
decode keeps free (`HOT_FLOOR` = `HOT_ADAPT_FLOOR`, + 192 MiB growth). Order 1024→448 (seed 7), 448→1024 (seed 13).

| Floor (keep) | hot extension | decode s7 / s13 (mean) | thinking s7 / s13 (mean) | MB/token | min MemAvailable | swap in/out pages | stall ms |
| --- | ---: | --- | --- | ---: | ---: | --- | --- |
| 1024 (1216) | 2030 / 1993 MiB | 16.66 / 17.00 (16.83) | 14.91 / 15.53 (15.22) | 317 / 328 | 1131-1175 MiB | 3/111, 0/21 | 38.7, 0.7 |
| **768 (960)** | **2267 / 2278 MiB** | **17.68 / 17.51 (17.60)** | **15.27 / 15.94 (15.61)** | 309 / 317 | **905-919 MiB** | 0/0, 2/17 | 11.7, 4.3 |
| 640 (832) | 2298 / 2298 MiB | 17.83 / 16.63 (17.23) | 15.41 / 16.00 (15.71) | 308 / 316 | 878-906 MiB | 0/0, 3/19 | 20.7, 0.4 |
| 512 (704) | 2298 / 2298 MiB | 17.86 / 17.52 (17.69) | 15.37 / 15.92 (15.65) | 308 / 316 | 884-902 MiB | 2/142, 6/28 | 5.5, 0.7 |
| 448 (640) | 2298 / 2298 MiB | 17.87 / 17.49 (17.68) | 15.47 / 16.00 (15.74) | 308 / 316 | 861-870 MiB | 2/21, 3/25 | 4.7, 6.4 |

Same answers in every run. Prefill 8K 395.5-396.4 t/s (TTFT 20.9 s). Below floor 768 the extension stops at
2,298 MiB: the adaptive sizing also keeps device memory + extension under `STRATA_PS5_GTT_LIMIT_MIB` (7,150), and the
arena lowered device memory to ~4,850 MiB. So floors 640-448 only give up free RAM (the speed differences there are
run-to-run noise: same cache, same MB/token). Memory pressure was negligible at every point (a few swapped pages,
< 40 ms of stalls in ~85 s). **Chosen: floor 768** (`xP768`): the largest cache under the GTT budget with ~900 MiB
still free; against floor 1024 it reads 3% less per token and decodes 4.6% faster.

**Long prompts, `xP768` (batch O, 16 tokens):** 64K: layer-major, 8 super-chunks, prefill 406.3 t/s, hot extension
1,548 MiB after the prompt, lowest MemAvailable 735 MiB (`xK64b` without the arena: 521 MiB).

## 12. Toward 20 t/s: late reads by queue depth, and more cache (batch Q, engine `r31` = `r30` + `pred-late-qd`)

| Config | decode s7 / s13 | thinking s7 / s13 | MB/token | read-ahead per window, used |
| --- | ---: | ---: | ---: | --- |
| `xQc` (= `xP768` on `r31`) | 17.77 / 17.44 | 15.21 / 15.95 | 309 / 317 | 187-191, 0.78-0.79 |
| `xQ16` (late reads also when ≤ 16 requests in flight) | 17.76 / 16.70 | 15.20 / 15.74 | 309 / 318 | 187-190, 0.78-0.79 |
| `xQ24` (≤ 24) | 16.93 / 17.42 | 15.18 / 15.87 | 309 / 317 | 187-190, 0.78-0.79 |
| `xQ24n4` (≤ 24, 4 late reads) | 17.22 / 17.07 | 15.10 / 15.59 | 323 / 328 | 216-218, 0.74-0.75 |
| `xQg` (GTT budget 7,400 MiB, floors 640: hot extension 2,386-2,417 MiB) | 17.92 / 17.54 | 15.34 / 15.84 | 306 / 314 | 185-187, 0.78-0.79 |

The queue-depth trigger does not help: the late batch still comes from the read-ahead thread only after its own
early batch landed (stale ~8,000 of ~14,100 predictions per run), and issuing it during the drain (24) competes with
the layer's own reads. Two-seed means: control 17.61 / 15.58; `xQ16` −2.2%, `xQ24` −2.5%, `xQ24n4` −2.6% decode;
`xQg` (+113 MiB of cache, lowest MemAvailable 741-749 MiB) 17.73 / 15.59, +0.7%.

## 13. Second read-ahead thread, windows of 4, layer-0 boost (batch R, engine `r32` = `r31` + `pred-late-thread` + `early-boost` + `mtp-keep`)

| Config | decode s7 / s13 | thinking s7 / s13 | code s7 | MB/token | read-ahead per window, used | stale |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `xRc` (= `xQc` on `r32`) | 17.64 / 17.32 | 14.86 / 15.96 | 17.99 | 310 / 317 | 188-191, 0.78-0.79 | 8,056 |
| `xRt2` (late reads from their own thread, 2) | 17.33 / 17.06 | 15.13 / 15.73 | 17.58 | 325 / 333 | 239-243, 0.75-0.76 | 66-70 |
| `xRt4` (own thread, 4) | 16.10 / 15.67 | 14.37 / 14.60 | 16.30 | 355 / 367 | 314-318, 0.69-0.70 | 93-107 |
| `xRs4` (`--spec 4 --draft-cap 4`) | 17.70 / 17.07 | 16.01 / 14.98 | 17.88 | 312 / 325 | 224-228, 0.80 | 3.24-3.27 tokens per window |
| `xRb` (`STRATA_PS5_CF_EARLY_BOOST=2`) | 17.75 / 16.69 | 15.19 / 15.03 | 18.06 | 309 / 316 | 188-190, 0.78-0.79 | 8,050-8,070 |

The second thread makes the late reads timely (stale 8,056 → 66) and that is the problem: the late candidates (rank
5+) are right ~55-60% of the time, and once all of them are read the waste (+5% to +15% bytes) costs more than the
gap they fill. In `xN2` the stale refusals had been acting as a filter. Rejected.
Two-seed means against `xRc` (17.48 / 15.41): `xRt2` −1.6%, `xRt4` −9.1%, `xRs4` −0.5% decode / +0.6% thinking (the
seed-7 thinking gain did not repeat), `xRb` −1.5%. All rejected. Profile (`xRh`, `STRATA_PS5_MTP_HIST=1`, 4,990 picks
over 256 drafts): 88 of the drafter's 512 experts never picked; the top 256 / 320 / 384 take 90.4 / 96.0 / 99.1% of
the picks.

## 14. The drafter keeps its most-used experts (batch S, engine `r33` = `r32` + `hot-gtt` + `embed-compact` v1)

Every arm: `xRc` on `r33` + `STRATA_PS5_HOT_GTT_LIMIT_MIB=9000` (the hot extension's own GTT line; the prompt guard keeps
7,150) + floors 640. `STRATA_PS5_MTP_KEEP` lists from the batch-R profile. Order s7 g/384/320/256/e, s13 reversed.

| Config | decode s7 / s13 (mean) | thinking s7 / s13 | MB/token | hot extension | drafts accepted | lowest MemAvailable |
| --- | --- | --- | ---: | ---: | --- | ---: |
| `xSg` control | 16.98 / 17.66 (17.32) | 15.44 / 15.80 | 305 / 313 | 2,400 / 2,386 MiB | 629/711, 632/713 | 778-823 MiB |
| `xSk384` (keeps 384: −169 MiB) | 18.11 / 17.94 (18.03) | 15.31 / 16.03 | 300 / 306 | 2,587 / 2,563 MiB | 627/716, 635/716 | 787-801 MiB |
| `xSk320` (−253 MiB) | 18.16 / 18.03 (**18.10**) | 15.50 / 15.69 | 300 / 304 | 2,628 / 2,654 MiB | 627/719, 632/713 | 771-812 MiB |
| `xSk256` (−338 MiB) | 17.89 / 18.22 (18.06) | 15.44 / 16.25 | 298 / 299 | 2,719 / 2,779 MiB | 622/718, 631/711 | 725-787 MiB |
| `xSe` (compact embedding v1) | 17.16 / 17.39 (17.28) | 15.04 / 15.48 | 315 / 315 | 2,586 / 2,634 MiB | **609/741, 617/730** | 733-770 MiB |

Same answers in every arm. Keeping 256-384 of the drafter's experts costs almost no acceptance and the RAM goes to the
cache: +4.1% to +4.5% decode against the same-batch control. The compact embedding v1 lowered acceptance (82-85%):
the drafter was handed each new bonus token (and its device-token prompt pass its own copy of the prompt) before
those rows were placed, so it read row 0. Fixed in `embed-compact` (three more hooks in `mtp.cpp`), batch T.

## 15. Both RAM savings together (batch T, engine `r34` = `r32` + `hot-gtt` + `embed-compact` with the drafter hooks)

Every arm: `xRc` on `r34` + `STRATA_PS5_HOT_GTT_LIMIT_MIB=9000` + floors 640. Order s7 g/k/e/ke, s13 reversed.

| Config | decode s7 / s13 (mean) | thinking s7 / s13 (mean) | MB/token (mean) | hot extension | drafts accepted |
| --- | --- | --- | ---: | ---: | --- |
| `xTg` control | 17.98 / 17.70 (17.84) | 15.15 / 16.10 (15.63) | 304 / 312 (308.0) | 2,421 / 2,415 MiB | 629/711, 633/718 |
| `xTk` drafter keeps 320 | 17.19 / 18.02 (17.61) | 15.54 / 15.70 (15.62) | 298 / 305 (301.6) | 2,655 / 2,618 MiB | 627/719, 632/711 |
| `xTe` compact embedding | 18.26 / 17.99 (18.13) | 15.81 / 16.31 (16.06) | 299 / 306 (302.8) | 2,592 / 2,595 MiB | 629/713, 633/718 |
| **`xTke` both** | **18.36 / 18.29 (18.33)** | 15.72 / 16.00 (15.86) | **293 / 298 (295.4)** | **2,854 / 2,839 MiB** | 627/720, 632/713 |

Same answers; no missing embedding rows; prefill 392-394 t/s; lowest MemAvailable 760-789 MiB. Bytes per token (the
steadier measure) fall 4.1% with both; decode +2.7% against the same-batch control. Run-to-run drive variance is
~3% (e.g. `xTk` s7), so the single savings are within noise on speed but clear on bytes.

**Long prompts, `xTke` (batch O, 16 tokens), served on the LAN since 22:34:** 64K: layer-major, prefill 406.6 t/s, hot
extension 2,127 MiB after the prompt, lowest MemAvailable 781 MiB. **120K: layer-major is now admitted** (15
super-chunks; every earlier config fell back to chunk-major at 209-214 t/s): **400.9 t/s**, hot extension 1,604 MiB,
lowest MemAvailable 651 MiB (139 MiB above the supervisor's 512 MiB stop line). The RAM the arena, the compact
embedding and the drafter keep-set freed also lets the 120K prompt's layer-major buffers fit.

## 16. More RAM for the cache (batch U, 13 Nov, engine `r35` = `r34` + `pooled-lazy`)

Every arm on `r35`, `xTke` + the changes below. Order s7 c/a/k, s13 reversed. All answers identical (`23312b78…` s7,
`390ef457…` s13).

| Config | decode s7 / s13 (mean) | thinking s7 / s13 (mean) | MB/token (mean) | hot extension | drafts accepted |
| --- | --- | --- | ---: | ---: | --- |
| `xUc` control (`xTke` on `r35`) | 18.45 / 18.34 (18.40) | 15.61 / 15.93 (15.77) | 292.7 / 297.7 (295.2) | 2,857 / 2,852 MiB | 627/720, 632/713 |
| `xUa` = + `STRATA_PS5_POOLED_LAZY=1` + `--kv-resident 4096` + `STRATA_PS5_EMBED_COMPACT_ROWS=16384` | 18.91 / 18.78 (18.85) | 15.95 / 16.19 (16.07) | 284.9 / 289.7 (287.3) | 3,137 / 3,097 MiB | 627/720, 634/712 |
| **`xUk`** = `xUa` + the drafter keeps 256 experts | **18.95 / 18.84 (18.90)** | **16.27 / 16.90 (16.59)** | **284.0 / 287.5 (285.8)** | 3,219 / 3,206 MiB | 622/718, 630/712 |

- `pooled-lazy`: the 12 QSA layers' pooled indexer keys (192 MiB, sized for 131,072 cells) become a lazy host copy that
  is registered with the K/V's cells (+2 rows) and grows and shrinks with it; every reader stops at the query's block
  count (checked in the kernels: rows/multi/dx scorers, the prompt's tiled scorers get the live count).
- `--kv-resident 4096` (was 9,216): with `STRATA_PS5_KV_DIRECT=1` the attention reads the pinned host K/V; the VRAM
  slots only take the appends. 4,096 is the engine's own floor.
- Device memory before the hot extension 4,854 → 4,614 MiB; the hot extension +360 MiB (2,855 → ~3,210 MiB).
- Decode +2.7%, thinking +5.2%, bytes per token −3.2% against the same-batch control. Draft acceptance unchanged.
- The engine's own timing (xUk s7): 139.9 ms per window = SSD/plan 107.5 + waiting for the GPU between layers 25.8 +
  draft 3.7. The read-ahead issues ~173 reads per window, 77% used: ~40 unused reads (~80 MB) per window.
- **120K prompt, `xUk` (16 tokens):** layer-major (15 super-chunks), prefill **401.1 t/s**; the lazy host copy (K/V and
  the pooled keys) grew to 122,880 cells (+1,258 MiB, 1.42 GiB pinned); hot extension 1,812 MiB after the prompt (was
  1,604 with `xTke`); lowest MemAvailable **750 MiB** (was 651). No errors.

## 17. The hyper-connection projections in a lossless 12-bit form (batch V, engine `r36` = `r35` + `hc12`)

`STRATA_PS5_HC12=1` keeps the 192 layer down / up projections (1,200 MiB of bf16 in the weight arena) only in a
12-bit form (`n12_hc12.cuh`): per 64-value block a base exponent, or a verbatim bf16 copy for a block whose exponents
span more than 15 binades or that holds a subnormal; per value a sign + mantissa byte and an exponent nibble. The PS5
v2 persistent read (and the read-ahead's next-layer prediction read) decodes in its loads (`hc_persist_v2_hc12.inc`:
the same values, the same arithmetic); every other reader (the prompt path's GEMMs) gets bf16 copies first.

Load (console): **192 matrices, 930.3 MiB (bf16 1,200.0 MiB), 0.96% of the 64-value blocks verbatim**; the host decode
checked against the pack's bf16 and the device decode against the host decode, bit for bit, every element. At start the
12-bit read ran against the bf16 v2 read for T = 1..8 with escaped blocks and signed zeros: **bit for bit**. Start-up
+6-7 s (16-17 s instead of 10 s).

| Config | decode s7 / s13 (mean) | thinking s7 / s13 (mean) | MB/token (mean) | hot extension | prefill 8K |
| --- | --- | --- | ---: | ---: | ---: |
| `xVc` = `xUk` on `r36` (control) | 18.66 / 18.85 (18.76) | 16.01 / 16.86 (16.44) | 284.3 / 287.0 (285.7) | 3,205 / 3,221 MiB | 389 |
| **`xVh`** = + `STRATA_PS5_HC12=1` | **19.17 / 19.14 (19.16)** | **16.37 / 17.02 (16.70)** | **278.4 / 280.1 (279.3)** | 3,438 / 3,435 MiB | 384 |

Same answers on both seeds. Device memory before the hot extension 4,614 → 4,378 MiB. Decode +2.1%, bytes −2.2%.
The engine's timing (s7): window 142.1 → 138.4 ms; the SSD wait ("plan") 109.5 → 104.0 ms, but the wait for the GPU
between layers 25.9 → 27.8 ms (+38 us per layer): the 12-bit loads cost GPU time. `r37` issues the three loads of
each 8-value group together (the first version waited for the header before loading the planes).
- **Long prompts, `xVh` (16 tokens):** 64K layer-major, prefill **400.4 t/s** (hot extension 2,626 MiB after the
  prompt, lowest MemAvailable 790 MiB); 120K layer-major, **397.0 t/s** (2,024 MiB, 786 MiB). The prompt path's bf16
  copies of the 12-bit rows cost ~1% of prefill.

## 18. The 12-bit read's loads, and config sweeps (batch W, engine `r37` = `r36` with `load8` issuing its loads together)

Interleaved (s7 o n k 4 6 l, s13 reversed). All answers identical.

| Config | decode s7 / s13 (mean) | thinking s7 / s13 | MB/token s7 / s13 | ms/window s7 / s13 | GPU-reach wait s7 / s13 |
| --- | --- | --- | --- | --- | --- |
| `xWo` = `xVh` (`r36`) | 19.02 / 19.08 (19.05) | 16.01 / 17.03 | 278.4 / 281.6 | 139.47 / 142.01 | 27.94 / 27.94 |
| `xWn` = `xVh` on `r37` | 19.12 / 19.08 (19.10) | 16.30 / 17.05 | 278.2 / 282.3 | 138.73 / 142.00 | 27.52 / 27.39 |
| `xWk` = + K/V and pooled keys in 2K-cell steps (`STRATA_KV_HOST_LAZY_INIT=4096`, `_STEP=2048`) | 19.21 / 19.16 (19.19) | 16.55 / 16.92 | 276.3 / 279.5 | 138.02 / 141.43 | 27.40 / 27.40 |
| `xW4` = `xWk` + `--spec-min-p 0.4` | 19.18 / 18.14 (18.66) | 16.36 / 17.23 | 277.9 / 277.5 | 138.65 / 150.97 | 27.40 / 27.45 |
| **`xW6`** = `xWk` + `--spec-min-p 0.6` | **19.42 / 19.21 (19.32)** | **16.77 / 17.08** | **273.3 / 277.7** | 136.55 / 140.67 | 27.26 / 27.55 |
| `xWl` = `xWk` + `STRATA_PS5_PRED_AHEAD_LATE=3` | 18.88 / 18.91 (18.90) | 16.33 / 17.14 | 282.8 / 284.2 | 140.44 / 143.24 | 27.42 / 27.37 |

- `r37`'s load order takes back ~0.4-0.5 ms of the 12-bit read's +1.85 ms GPU-reach wait (batch V); the rest is the
  decode itself (batch Y profiles it).
- The 2K-cell K/V steps give the cache ~50 MiB more at an 8K prompt: +0.5%.
- `--spec-min-p 0.6` drafts fewer tokens that would be rejected (709 / 704 drafts instead of 718 / 712, the same
  tokens per window): fewer verify rows, −1% bytes, **+0.7% decode, +1.1% thinking** over `xWk`. 0.4 is slower.
- Three late reads per layer: −1.5% (more unused reads). Rejected.

## 19. Where the 12-bit read's GPU time goes (batch Y: `STRATA_VERIFY_PROFILE=1`, `STRATA_PS5_LF_PROF=1`, seed 7, 300 tokens)

| Read | hc-read1, us per layer at T = 2 / 3 / 4 | stage "hc-read0", ms per window (GDN / QSA layers) |
| --- | --- | --- |
| bf16 v2 (`xVc`, r36) | 54.0 / 61.9 / 69.7 | 2.60 / 0.75 |
| 12-bit, `r37` (`xWn`) | 66.6 / 77.5 / 90.5 | 3.07 / 0.91 |

The 12-bit read is **~25% slower per read** although it reads 22% fewer bytes: the compiler reports the same occupancy
(10 waves per SIMD), no scratch (88 vs 93 VGPRs), so it is the decode's integer work (~100 operations per 8 values).
`r38` changes the layout so that two values decode in one 32-bit step (~38 operations per 8 values): bytes ordered
v0 v2 v1 v3 | v4 v6 v5 v7, nibbles v0 v2 v4 v6 | v1 v3 v5 v7, and a zero keeps its block verbatim (the 192 projections
hold no zero: 0 of 629,145,600 values; 99.04% of the 64-value blocks still take the 12-bit form).

## 20. The pair-decode layout, and the draft threshold (batch Z, engine `r38`)

| Config | decode s7 / s13 (mean) | thinking s7 / s13 | MB/token s7 / s13 | ms/window s7 / s13 | GPU-reach wait s7 / s13 |
| --- | --- | --- | --- | --- | --- |
| `xW6` (`r37`) | 18.78 / 19.25 (19.02) | 16.76 / 17.14 | 273.3 / 278.3 | 141.21 / 140.39 | 27.17 / 27.37 |
| **`xZh`** = `xW6` on `r38` | **19.51 / 19.19 (19.35)** | 16.91 / 17.21 | 272.6 / 278.4 | 135.97 / 140.43 | **26.38 / 26.49** |
| `xZ7` = `xZh` + `--spec-min-p 0.7` | 18.31 / 19.37 (18.84) | 16.34 / 17.28 | 270.6 / 275.5 | 144.03 / 138.40 | 26.15 / 26.44 |
| `xZ8` = `xZh` + `--spec-min-p 0.8` | 18.93 / 19.39 (19.16) | 17.45 / 17.34 | 268.7 / 274.4 | 138.59 / 135.71 | 26.10 / 26.11 |

All answers identical. `r38`'s decode (two values per 32-bit step) takes back ~0.85 ms of GPU-reach wait per window
over `r37`: the 12-bit read now costs ~0.6 ms a window more than the bf16 read (25.9 in batch V) instead of ~1.85.
Higher thresholds draft less (685-696 drafts instead of 704-710) and read less, and thinking gains (0.8: 17.40 vs
17.06), but the overall decode does not; 0.6 stays. The same config (`xW6`) ran 18.78 here and 19.42 in batch W
(identical bytes): drive variance, so only interleaved arms are compared.

## 21. The bonus token's layer-0 experts during the draft (batch AA, engine `r39` = `r38` + `bonus-ahead`)

`STRATA_PS5_BONUS_AHEAD=N`: each token's last layer-0 top-10 is kept (learned from layer 0's routed rows); when a window
ends, the bonus token's entry (up to N uncached experts) is read while the drafter runs, and when the next window opens,
its drafts' entries go through the normal read-ahead path. Every read-ahead batch then publishes only its own entries.

| Config | decode s7 / s13 (mean) | thinking s7 / s13 | MB/token s7 / s13 | ms/window s7 / s13 | read-ahead reads per window, used |
| --- | --- | --- | --- | --- | --- |
| `xAc` = `xZh` on `r39` (control) | 19.21 / 19.23 (19.22) | 16.82 / 17.21 | 273.4 / 278.0 | 137.66 / 140.15 | 167.8 / 169.1, 0.765 / 0.755 |
| **`xA6`** = + `STRATA_PS5_BONUS_AHEAD=6` | **19.55 / 19.25 (19.40)** | 16.84 / 17.23 | 273.4 / 278.9 | 135.65 / 139.59 | 170.1 / 171.8, 0.765 / 0.756 |
| `xAx` = + `STRATA_PS5_BONUS_AHEAD=10` | 19.51 / 19.28 (19.40) | 16.81 / 17.22 | 273.6 / 279.0 | 135.96 / 139.79 | 170.7 / 172.4, 0.764 / 0.755 |

All answers identical. ~2.5 more read-ahead reads per window at the same precision; the window is 0.6-2.0 ms shorter
(+0.9% decode). 410-418 batches in 300 windows, ~300 distinct tokens known per request.

## 22. A broader drafter keep set (batch X)

The 256 / 320 keep sets came from one run (p8k seed 7, the Snake-game code task). Profiles with all 512 drafter
experts in RAM (`STRATA_PS5_MTP_HIST=1`): `reason` s7 (prose, 4,940 picks, 563/740 drafts accepted), `short` s11
(5,010, 631/695), `p2k` s13 (5,010, 629/715), summed with the p8k s7 profile: 19,950 picks, 62 experts never picked;
256 kept cover 88.8% of the picks. The new set (`profiles/mtp_keep_mix256.txt`) shares 223 of 256 with the old one.

Checked on runs that are not in any profile (answers identical between the sets):

| Run | old 256 (`xA6`) | mixed 256 (`xXm`) |
| --- | --- | --- |
| `reason` s29 (prose) | 16.13 t/s, 523/729 drafts accepted, 335.1 MB/token | **16.31 t/s, 531/725**, 331.4 MB/token |
| p8k s23 (code) | 17.38 t/s, 611/719 (148.2 ms/window: a slow-drive run, same bytes) | 18.42 t/s, 611/722 |

The mixed set accepts as many drafts on code and more on prose: adopted (`xXm` = `xA6` + the mixed set). Prose
decodes slower than code in any config (2.1 against 2.6 tokens per window: the drafter guesses prose less often).

## 23. Final check: `xXm` against the night's start (`xTke`), four seeds (13 Nov, 01:47-02:07)

`xXm` (`configs/xXm.json`, engine `r39`) = `xTke` + `pooled-lazy` + `--kv-resident 4096` + 16K dynamic embedding rows +
the mixed drafter keep set (256) + `hc12` (pair decode) + K/V steps 2048 + `--spec-min-p 0.6` + `STRATA_PS5_BONUS_AHEAD=6`.
Interleaved: s7 T X, s13 X T, s11 T X, s19 X T. p8k, 1,000 tokens, thinking on, 128K context.

| Seed | `xTke` decode / thinking / code | `xXm` decode / thinking / code | MB/token T / X | answer (both) |
| --- | --- | --- | --- | --- |
| 7 | 18.36 / 15.38 / 18.74 | **19.49** / 16.41 / 19.87 | 293.5 / 272.7 | `23312b78` |
| 13 | 17.63 / 15.23 / 17.92 | **19.26** / 17.07 / 19.50 | 297.2 / 278.7 | `390ef457` |
| 11 | 18.73 / 16.23 / 19.08 | **19.91** / 17.54 / 20.23 | 288.1 / 267.0 | `1c7ac4fd` |
| 19 | 18.40 / 17.16 / 18.58 | **19.61** / 18.19 / 19.82 | 293.5 / 271.7 | `07dab4a4` |
| **mean** | **18.28 / 16.00 / 18.58** | **19.57 / 17.30 / 19.86** | 293.1 / 272.5 | identical on every seed |

**+7.1% decode, +8.1% thinking, −7.0% bytes per token**, the same answers on all four seeds. Prefill at 8K 383 t/s
(was 389-392: the prompt path's bf16 copies of the 12-bit rows and the smaller cache steps). Long prompts (16 tokens):
64K layer-major **400.0 t/s** (hot extension 2,703 MiB after the prompt, lowest MemAvailable 788 MiB); 120K
layer-major **397.2 t/s** (2,062 MiB, 782 MiB). The LAN server runs `xXm` since 02:07.

## 24. A copy of `experts.bin` on a USB drive (13 Nov 08:00-08:45, engine `r40` = `r39` + `mirror-read`)

The user asked to start using the USB SSD, aiming at 26 t/s with the same config.

**The drives (M).**
- The 64 GB USB SSD (`E2M2 64GB` in the Ugreen RTL9210 enclosure, front USB-C, 10 Gb/s UAS, now `/dev/sdc`, ext4,
  mounted read-only at `/mnt/ssd64`): random 2 MiB `O_DIRECT` reads **0.09 GB/s** at 1, 4 and 16 threads
  (`nvme_readbench`, a 4 GiB copy of the start of `experts.bin`); writes 129 MB/s (4 GiB, `O_DIRECT`). Same as on
  10 Nov (0.09 GB/s) and 12 Nov (57-64 MB/s buffered). The M.2 delivers ~5.3 GB/s during decode: this drive can add
  under 2%.
- The USB path is not the limit: on 12 Nov 16:44 rsync wrote 136 GB to a **1 TB drive in the same enclosure on the same
  port at 934 MB/s** (`/data/build/qwen-usb-copy.log`). That drive holds a sha256-checked copy of `experts.bin`
  (`ed9d0a87...`, `/data/build/qwen-usb-src.sha256`). It was unplugged at 16:56 with a write pending (kernel log).

**Patch `mirror-read`** (opt-in `STRATA_PS5_MIRROR=PATH`, `exact_patch.py`). `read_direct` sends each `O_DIRECT` read of
`experts.bin` to the drive expected to finish it first: the bytes already queued on that drive plus the read, over its
bandwidth (the copy's measured when it attaches, 48 random 2 MiB reads 4 at a time, or `STRATA_PS5_MIRROR_MBPS`;
`experts.bin` `STRATA_PS5_MAIN_MBPS`, default 5,500), plus `STRATA_PS5_MIRROR_LAT_US` (150) per USB read. The copy
attaches only if it is not longer than `experts.bin` and 32 sampled 64 KiB blocks are equal. A failed or short read of
the copy is read again from `experts.bin`; 8 failures turn the copy off. `STRATA_PS5_MIRROR_FORCE=1` sends every read
the copy holds to it. Unit test (scratch harness): 1, 2 and 4 of 12 reads go to a 0.85 GB/s copy with 0, 8 and 24
blobs queued on the M.2; the in-flight counts return to zero.

| Check (`r40`, sha256 `9f0c1ff1b371e158`) | Result |
| --- | --- |
| Correctness: `short` prompt, 64 tokens, seed 7, copy = the first 4 GiB (layers 0-3), FORCE | answer `faa545e8`, the same as the control; 4,253 MB read from the USB drive, 0 failed reads (1.37 t/s: the drive) |
| No regression, `p8k`, 1,000 tokens, the same copy, routed (1 of 146,113 reads went to it) | s7: **19.54** vs control 19.52 (135.0 vs 135.1 ms/window); s13: 17.96 and 19.25 vs control 19.33 and 18.23 (the same bytes per token, 279 MB; only the M.2 wait moved, 116 / 106 vs 106 / 112 ms per window: drive variance). Answers identical (`23312b78`, `390ef457`) |

**Not yet measured: the gain with a fast copy.** Expected (E) with one ~0.9 GB/s USB drive: +10-15%, about
21.5-22.5 t/s. 26 t/s at 272.5 MB/token is a 104 ms window, of which ~30 ms is GPU and draft time, so the reads would
need ~10 GB/s: not reachable with one USB drive. Ready on the console: `n12-exact/batch_mu.sh` (`MIRROR=` the copy,
`USBDEV=` its disk): sha256 of the copy, raw speeds alone and together, then `xMc` against `xMu` on four seeds.

## 25. Qwen3.8-Flash-Next IQ2_XS on the exact-mode engine (13 Nov 09:52-10:20, batch I2)

The user asked to download the IQ2_XS file (ISTA-DASLab, the same model at 2.50 bits per weight instead of 3.50) and
then: "lets now run iq2 version". Exact mode as before: every routed expert is computed (no tail skip, no expert cap).
IQ2_XS is a different quantization of the model, so its answers differ from IQ3_S's; quality was not measured here
(model card, ISTA-DASLab's numbers: task average 89.16 vs 93.26 for IQ3_S, AIME25 96.67 vs 100, GPQA-Diamond 87.37
vs 92.93, LiveCodeBench v6 83.43 vs 86.86).

**Files (M).** Shard 1 (39,225,954,592 bytes) downloaded from Hugging Face, sha256 checked
(`/data/build/dl_qwen38_iq2xs.py`, ~10 MiB/s). Shard 2 (the 28.8 GB PLE table) has the same sha256 as IQ3_S's shard 2:
hardlinked, not downloaded. `q38_iq2xs_prepare_model.py` built the pack and the contiguous `experts.bin`:
**35,454,976,000 bytes (70.5% of IQ3_S's)**, all 24,576 experts written, read back and compared with the GGUF bytes
in 113 s (sha256 `00cfaf10284a838e`, the size of the 7 Nov IQ2_XS pack). Expert formats: every down projection Q2_0
(as in IQ3_S), gate/up IQ2_S (68 tensors), IQ2_XXS (22) and IQ1_M (6); the engine's tuned kernel covers IQ2_S and
IQ2_XXS, Q2_0 and IQ1_M run its default kernel (IQ3_S: Q2_0 and IQ4_XS). Dense weights 2,405 MiB (IQ3_S 2,949), output
head IQ4_XS (1,360 bytes a row; IQ3_S's is Q6_K).

**Config `xI2b`** = `xXm` (engine `r39`) with the IQ2_XS files, and two changes the file forces:
- The drafter's in-place shortlist (`STRATA_PS5_MTP_SL`) reads only a Q6_K head; the first start (`xI2`, 10:04) refused
  ("cannot use draft_vocab_en32.bin"). Without it the drafter gathers its `--mtp-draft-vocab` rows (`draft_vocab.bin`,
  the 10 Nov setup) as Q4_0: **5.1 ms of draft per window instead of 3.7**.
- The compact embedding table took its 33,088 fixed rows from that shortlist: 49,472 rows on demand instead (the
  same 64 MiB, `STRATA_PS5_EMBED_COMPACT_ROWS=49472`).
- The smaller experts fit more of them in the same RAM: RAM budget 3.40 GiB = 2,524 experts (IQ3_S 1,769), hot
  extension 4,096 MiB = 2,977 (IQ3_S ~3,490-3,500 MiB = ~1,790): **5,501 experts in RAM, 22.4% of all (IQ3_S ~3,560,
  14.5%)**. The hot extension stops at its 4,096 MiB cap (`STRATA_PS5_HOT_MAX_MIB`) with 5,079-5,239 MiB available
  and 832 kept.

**Results (M), `p8k` (8,192-token prompt), 1,000 tokens, thinking on, fresh server per run, interleaved:**

| Seed (order) | IQ3_S `xXm`: decode / thinking / code (t/s) | MB/token | ms/window (tokens) | IQ2_XS `xI2b`: decode / thinking / code (t/s) | MB/token | ms/window (tokens) |
| --- | --- | --- | --- | --- | --- | --- |
| s7 (`xXm` first) | 18.98 / 16.35 / 19.29 | 273.3 | 139.4 (2.64) | 31.12 / 26.10 / 31.87 | 144.4 | 83.3 (2.58) |
| s13 (`xI2b` first) | 19.24 / 17.00 / 19.50 | 279.1 | 139.6 (2.68) | 31.59 / 26.43 / 31.92 | 142.5 | 83.3 (2.62) |
| s11 (`xXm` first) | 19.89 / 17.57 / 20.20 | 267.2 | 131.3 (2.60) | 31.13 / 26.61 / 32.04 | 137.6 | 77.8 (2.41) |
| s19 (`xI2b` first) | 19.60 / 18.20 / 19.80 | 271.7 | 133.9 (2.62) | 32.86 / 28.03 / 33.56 | 128.5 | 76.5 (2.50) |
| **Mean** | **19.43 / 17.28 / 19.70** | 272.8 | 136.0 (2.64) | **31.68 / 26.79 / 32.35** | 138.3 | 80.2 (2.53) |

- **IQ2_XS: decode +63%, thinking +55%, code +64%; bytes read per token −49%.**
- Window (means): IQ3_S = SSD wait (plan) 102.8 ms + GPU-reach wait 26.4 + draft 3.7; IQ2_XS = 45.3 + 26.9 + 5.1.
  The SSD is no longer most of the window: the GPU and the draft are now ~40% of it.
- Drafts accepted: IQ2_XS 82.2-86.8% (IQ3_S 87.7-88.3%), so 2.53 tokens per window instead of 2.64 (−4%).
- 8K prefill: IQ2_XS 366.4-366.5 t/s (TTFT 22.4 s), IQ3_S 373.9-383.6 (21.4-21.9 s).
- Lowest free RAM: IQ2_XS 946-961 MiB, IQ3_S 777-813 MiB.
- Answers: `xXm` equal to its references in all four (`23312b78`, `390ef457`, `1c7ac4fd`, `07dab4a4`). IQ2_XS:
  `38645699`, `820be4d6`, `1052b9e3`, `c37415d5`, each an HTML Snake game cut at 1,000 tokens (as IQ3_S's are);
  short prompt, 64 tokens, s7: a sensible plan of the game (25.4 t/s).

**Served:** the LAN server runs `xI2b` since 10:20 (model name `qwen3.8-flash-next-iq2_xs-ps5`, same address and key,
128K context). Back to IQ3_S: restart it with `xXm.json`.

**Left for IQ2_XS (E):** the drafter's in-place shortlist for an IQ4_XS head (draft back to ~3.7 ms and its context
slots: +2-5%); the hot extension's cap (150-300 MiB more would fit above the 832 MiB kept: +0.5-1%); a copy of the 35.5 GB `experts.bin` on
the 1 TB USB drive (`mirror-read`, section 24). Scripts: `n12-exact/batch_i2.sh`, `q38_iq2xs_prepare_model.py`.

## 26. IQ2_XS round 1: settings that do not change the output, and the GPU profile (13 Nov 10:30-10:44, batch I3)

The user's next target: **code decode 39 t/s** on IQ2_XS (32.35 in section 25), exact mode, same benchmark.

| Config (`xI2b` + ...) | s7 decode / thinking / code | MB/token | s13 decode / thinking / code | MB/token | Mean decode / code |
| --- | --- | --- | --- | --- | --- |
| `xI2b` (control) | 31.10 / 26.09 / 31.85 | 144.4 | 31.57 / 27.19 / 31.85 | 142.5 | 31.34 / 31.85 |
| `xI3h`: hot extension cap 4,608 MiB | 31.42 / 26.39 / 32.18 | 142.0 | 31.90 / 27.53 / 32.17 | 140.0 | **31.66 / 32.18 (+1.0%)** |
| `xI3v`: `--mtp-draft-vocab draft_vocab_en32.bin` | 31.24 / 26.16 / 32.01 | 143.7 | 31.57 / 27.18 / 31.84 | 142.4 | 31.41 / 31.93 (no effect) |
| `xI3a`: read-ahead 12 + 3 late | 30.65 / 24.94 / 31.55 | 149.5 | 30.86 / 27.02 / 31.09 | 148.3 | 30.76 / 31.32 (−1.9%) |
| `xI3s`: `--spec 4 --draft-cap 4` | 30.94 / 25.48 / 31.78 | 147.4 | 31.95 / 26.57 / 32.30 | 143.9 | 31.45 / 32.04 (+0.4%) |

All answers equal the control's (`38645699`, `820be4d6`).
- The bigger hot extension took 165 MiB more (lowest free RAM 775-778 MiB instead of 939-948): −1.7% bytes per token.
- `--mtp-draft-vocab` changed nothing, draft 5.12-5.19 ms in every arm: `STRATA_MTP_FULL_HEAD=1` drafts over the whole
  vocabulary, the main head itself (`mtp.cpp`: the subset head is built only without it). On IQ3_S the in-place shortlist
  (`STRATA_PS5_MTP_SL`) replaces that; on IQ2_XS it cannot (Q6_K only), so every draft step reads the whole 338 MB
  IQ4_XS head. Patch `mtp-sl-iq4xs` (section 27).
- More read-ahead reads 4% more and loses; 4-token drafts keep 2.98-3.12 tokens per window but each window takes 16-18%
  longer (SSD wait +8.5 ms, GPU-reach +3.3, draft +1.6).

**Where the GPU's time goes on IQ2_XS** (`xI3P`: `STRATA_VERIFY_PROFILE=1`, `STRATA_PS5_LF_PROF=1`, s7, 300 tokens,
77.4 ms per window): waiting for the host's reads 28.6 ms (waitB) + 2.9 (waitA); expert compute 21.0 ms (cached
experts 16.8, staged ones 3.6, combine 0.7); attention 11.9 (GDN 7.6, QSA 4.4); hyper-connection reads 3.5 + 3.2 (in
router+plan+bell, 4.9 in all); shared expert 2.9; head 1.4. The cached experts' compute (16.8 ms) runs while the misses
are read and the GPU still waits ~0.6 ms a layer after it, so it is not on the critical path. On the path, per layer:
the SSD from the routing decision to the last miss, then the misses' compute, the combine and the next layer's
attention, hyper-connection and router (~0.53 ms). The GPU reads pinned host memory at 408-413 GB/s, the same as device
memory (`investigations-2026-11-10/03-memory.md` §4): where the cache lives costs nothing.

## 27. The drafter's shortlist over IQ2_XS's IQ4_XS head (13 Nov 10:45-10:58, batch I4, engine `r41`)

**Patch `mtp-sl-iq4xs`** (`exact_patch.py`): `STRATA_PS5_MTP_SL` accepts an IQ4_XS head (type 23, 1,360-byte rows) as
well as Q6_K, and `ps5_mtp_sl.hip` gets `head_gather_iq4xs`: the Q6_K kernel's layout (a quad of lanes per row, FP32 x
in LDS, FP32 sums in a fixed order, no atomics) over ggml's `block_iq4_xs`. A Q6_K head runs the same check and kernel
as before. `r41` = `r40` + `mtp-sl-iq4xs` (sha256 `55c338580b652ac5`, built in 2 min).

**Unit test** (`test_mtp_sl.hip`, the r41 kernel file against a CPU reference written from ggml's
`dequantize_row_iq4_xs` / `dequantize_row_q6_K`; 4,100 random rows of random blocks, ~10% empty slots, random x):
IQ4_XS worst |gpu − ref| / Σ|w·x| **3.1e-8**, Q6_K 3.0e-8, 0 bad rows, empty slots −inf, two launches bit-identical,
a wrong row size refused: PASS.

| Config (r41) | s7 decode / thinking / code | MB/token | ms/window (tokens), draft | s13 decode / thinking / code | MB/token | Mean decode / code |
| --- | --- | --- | --- | --- | --- | --- |
| `xI4c` = `xI2b` on r41 | 30.87 / 25.42 / 31.71 | 144.5 | 83.9 (2.58), 5.12 | 31.59 / 27.24 / 31.86 | 142.5 | 31.23 / 31.79 |
| `xI4s` = + `STRATA_PS5_MTP_SL` (en32 + 8,192 context slots), embedding rows 16,384 | 33.09 / 27.69 / 33.90 | 138.4 | 80.8 (2.66), 3.76 | 32.91 / 27.71 / 33.25 | 139.4 | 33.00 / 33.58 (+5.7%) |
| **`xI4sh`** = `xI4s` + hot extension cap 4,608 MiB | 33.28 / 27.63 / 34.14 | 136.0 | 80.4 (2.66), 3.77 | 33.33 / 27.92 / 33.68 | 136.6 | **33.31 / 33.91 (+6.7%)** |
| `xI4x` = `xXm` (IQ3_S) on r41 | 19.54 / 16.47 / 19.92 | 273.0 | 135.0 (2.63), 3.69 | | | (IQ3_S unchanged) |

- Answers equal to the references in every run (IQ2_XS `38645699` / `820be4d6`, IQ3_S `23312b78`).
- The draft head now reads at most 53.5 MiB a step instead of the whole 338 MB head: **draft 5.1 → 3.8 ms a window**,
  and drafts accepted 85.7 → 90.2% (s7), 86.8 → 87.5% (s13), so 2.66-2.70 tokens per window. The hot extension took
  4,260-4,267 MiB (2,977 → 3,097-3,102 experts), all that fits above the 832 MiB kept.
- `xI4n` (r39, `STRATA_MTP_FULL_HEAD` unset, `--mtp-draft-vocab draft_vocab_en32.bin`) did not start: "mtp: writing
  the draft head". From the code (not checked further): `make_q4_head` rewrites the gathered rows as Q4_0 *in place*
  ("they are smaller"), true for Q6_K rows (2,100 bytes) but not IQ4_XS ones (1,360 < 1,440). Not on the served path.

## 28. IQ2_XS round 3 on `xI4sh` (13 Nov 10:59-11:14, batch I5)

| Config (`xI4sh` + ...) | s7 decode / thinking / code | MB/token | s13 decode / thinking / code | MB/token | Mean decode / code |
| --- | --- | --- | --- | --- | --- |
| `xI4sh` (control) | 32.93 / 28.30 / 33.60 | 136.9 | 33.35 / 27.90 / 33.71 | 136.7 | 33.14 / 33.66 |
| `xI5p5`: `--spec-min-p 0.5` | 32.97 / 27.73 / 33.75 | 137.3 | 33.12 / 27.90 / 33.46 | 138.0 | 33.05 / 33.61 |
| `xI5p7`: `--spec-min-p 0.7` | 33.32 / 27.66 / 34.19 | 136.5 | 33.23 / 27.86 / 33.58 | 137.0 | 33.28 / 33.89 |
| `xI5ed`: `STRATA_EXPDEC_DOWN=1` (tuned Q2_0 down kernel taken) | 33.20 / 28.67 / 33.85 | 137.2 | 33.20 / 27.49 / 33.58 | 137.6 | 33.20 / 33.72 |
| `xI5s4`: `--spec 4 --draft-cap 4` | 33.48 / 28.37 / 34.23 | 138.9 | 33.75 / 24.52 / 34.49 | 138.7 | **33.62 / 34.36 (+2.1% code)** |
| `xI5f`: RAM floors 512 MiB (were 640) | 28.87 / 25.18 / 29.40 | 174.8 | 28.97 / 24.82 / 29.23 | 175.1 | 28.92 / 29.32 |

All answers equal the control's. With the shortlist drafter, 4-token drafts now pay on code: 3.17-3.29 tokens per window
(2.67-2.70), each window 17-20% longer (SSD wait +8.6-11 ms, GPU-reach +3.8, draft +1.1); the thinking part of s13 fell
(24.52 vs 27.90, ~100 tokens): batch I6 checks it on four seeds. The thresholds and the tuned down kernel are within
noise. Floors of 512 MiB break the hot extension's adaptive sizing (2,271 MiB instead of ~4,250; 2.7 GiB left free):
rejected. A cache-policy change is not worth trying: round-2 spec 02's replay found the best online rule −0.2 to −1.5%
bytes, against −35% for a clairvoyant cache (`improvement-specs-round2-2026-11-11/SUMMARY-01-06-2026-11-12.md`).

## 29. IQ2_XS round 4: 4-token drafts on four seeds (13 Nov 11:15-11:35, batch I6); served since 11:37

| Config | s7 decode / thinking / code | s13 | s11 | s19 | **Mean decode / thinking / code** |
| --- | --- | --- | --- | --- | --- |
| `xI4sh` (3-token drafts) | 33.00 / 27.82 / 33.77 | 33.31 / 27.95 / 33.66 | 33.21 / 28.62 / 34.13 | 35.14 / 29.42 / 36.00 | 33.67 / 28.45 / 34.39 |
| **`xI5s4`** = `xI4sh` + `--spec 4 --draft-cap 4` | 33.49 / 28.33 / 34.25 | 34.06 / 26.11 / 34.65 | 33.67 / 28.21 / 34.81 | 35.63 / 29.88 / 36.50 | **34.21 / 28.13 / 35.05** |
| `xI6s4p7` = `xI5s4` + `--spec-min-p 0.7` | 33.53 / 27.19 / 34.53 | 33.97 / 26.35 / 34.53 | 33.80 / 28.24 / 34.96 | 35.53 / 29.56 / 36.43 | 34.21 / 27.84 / 35.11 |
| `xI6s4b10` = `xI5s4` + `STRATA_PS5_BONUS_AHEAD=10` | 33.49 / 28.34 / 34.26 | 33.94 / 26.09 / 34.53 | 33.78 / 28.24 / 34.94 | 35.60 / 29.77 / 36.48 | 34.20 / 28.11 / 35.05 |

All 16 answers equal the references (s7 `38645699`, s13 `820be4d6`, s11 `1052b9e3`, s19 `c37415d5`). Bytes per token
(`xI5s4`): 138.8 / 138.2 / 131.2 / 122.9 MB. **4-token drafts: +1.6% decode, +1.9% code, −1.1% thinking** (s13's
thinking part, 56 tokens, is 6.6% slower in both batches; the others are within ±2%). The threshold 0.7 and 10 layer-0
reads change nothing. **`xI5s4` serves the LAN since 11:37.**

**Since the first IQ2_XS run (section 25):** decode 31.68 → 34.21 (+8.0%), code 32.35 → 35.05 (+8.3%), thinking 26.79
→ 28.13 (+5.0%), four seeds each. Left to 39 t/s code: +11%. A window is now ~85-97 ms: SSD wait 47-58 ms, GPU-reach
wait ~30.5, draft ~4.8. The GPU part is a long tail of medium kernels at ~200-300 GB/s (attention 12 ms, hyper-connection
reads 6.7, misses + combine 4.3, router 1.7, head 1.4 a window at T≈2.3); the SSD part is the bytes.
