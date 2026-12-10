# Native PS5 Strata: getting to Linux speed (handover)

Written 10 November 2026 for the next coding agent. Everything below was
measured on the console (`<ps5-ip>`) with the build and probe named
beside it, unless it is marked **estimate** or **idea**. The full measurement
record is `results/perf-2026-11-10/README.md`.

## 0. Read this first

- **Goal:** the native title should decode as fast as Linux Strata on the same
  console. Linux, same model, full top-10 routing, 2K code prompt:
  **18.2 decode t/s, 211 prefill t/s**. Approximate Linux preset: 39.9 t/s.
- **Model:** the downloaded **ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO IQ2_XS**
  only (68,026,093,024 bytes, `/data/strata/models/qwen38-iq2-xs/`). Do not
  switch model or quantization. `experts.pack` is a derived copy of the same
  expert bytes, not another model.
- **User's working rule:** speed checks must take **at most about 2 minutes**.
  Use `tools/deploy/decode_pair.py`. Do not run 1,000-token or multi-run
  qualifications until decode is near 18 t/s.
- **Never touch `PPSA99000` (ProsperoStore).** The title is `PPSA99584`.
- **New behaviour is opt-in** (an `engine.conf` key, off by default); the
  default path must stay unchanged. Say how you checked.
- **No invented numbers.** A number without a console receipt is an estimate
  and must be labelled so.
- **`ps5-native/` is not under git.** Ask the user before committing; if you
  do, commit source only (not `build*/`, `.cache/`, `results/`, `mtp-bf16/`).
- Do not commit or push anything without the user asking.

## 1. Where we are

Decode on the 46-token probe prompt, 32 decode tokens after a fresh start
(`decode_pair.py` method), exact routing, answer text unchanged throughout:

| Step | Decode t/s | Probe |
| --- | ---: | --- |
| Start of 10 Nov (old source) | 0.64 | p01 |
| Head/ple_key stay resident (were re-read every token) | 0.94 | p04 |
| Expert cache sized from free memory (3 GB) | 1.37 | p08 |
| 4 GB cache with a 384 MiB reserve | 1.82 | d6 |
| Expert pack: one read per expert, one reader | 2.99 | e1 |
| One-token GPU kernels for BF16 / IQ4_XS | 3.59 | f1 |
| ... and for the expert formats IQ2_S / IQ2_XXS / Q2_0 | 3.73 | f2 |
| Next-layer prefetch in idle reader time | 4.01 | g10 |
| Batched submissions (1,014 -> 554 per token) | 4.33 | h1 |
| Second reader: M.2 copy through a read broker | **4.47** | i2 |

Prefill: 46-token prompt 1.7 -> 5.2 t/s; 1,781-token prompt 683 s -> 252 s
(before the kernel/pack work; not re-measured since).

Last deployed build: `b757df10cc8f608e` with
`conf/recommended-exact.conf`.
The current source is one step newer (eboot `a4f29021...`, adds
`expert_pack_build`, section 5) and **has not been deployed**: the console went
offline (no ping) at the end of the session.

### Where one decode token goes now (probe i2, 223.9 ms)

| Stage (wall ms per token) | ms |
| --- | ---: |
| Waiting for expert reads (`moe.wait_s`) | 99.8 |
| HC mixers (`trunk.hc_s`, includes their GPU waits) | 35.4 |
| Expert GPU work (`moe.experts_s`) | 30.2 |
| MoE CPU work (`moe.cpu_s`: routing, admission, sums) | 26.8 |
| GDN layers (`trunk.gdn_s`) | 22.2 |
| QSA layers (`trunk.qsa_s`) | 9.6 |
| Output head | 2.8 |
| GPU busy in total (`gpu.busy_s`) / CPU waiting on fences | 60.4 / 65.3 |

Per token: 480 expert demands (10 of 512 x 48 layers), 397 cache hits, 83
misses, 116 predicted reads of which 55 were used, 554 GPU submissions,
2,897 dispatches.

## 2. Why native is slower than Linux

Linux receipt (IQ2_XS, full routing, 2K code, 1,000 outputs): 55,040 ms of
decode, 710 drafts, 665 accepted. So about 335 model passes for 1,000 tokens.

| | Linux | Native (i2) |
| --- | ---: | ---: |
| Tokens per model pass | ~3 (DFlash2) | 1 |
| Time per pass | ~164 ms | 224 ms |
| Time per output token | 55 ms | 224 ms |

1. **No speculative decoding** (about 3x of the gap). Linux verifies ~3
   tokens per pass with DFlash2 at 94% acceptance.
2. **Storage path.** Linux reads the M.2 NVMe through its own driver with 16
   stager threads (~4-5 GB/s). Native must use the PS5 filesystem: ~1.0-1.4
   GB/s for one reader, and a second reader on the same device collapses.
3. **RAM as cache.** Linux maps the experts (`--mmap-experts`: the page cache
   uses all free RAM), pins 3 GiB of the most-used experts from a usage profile
   (`--resident-budget-gib 3.0 --expert-profile`), plus a 2 GiB cache and a 768
   MiB decode hot tier. Native: one 4.29 GB LRU tier (2,843 experts, 8% of
   24,576) in a 12.28 GB pool; Linux sees ~14.1 GiB.
4. **GPU code.** Linux: tuned HIP kernels, async. Native: simple Vulkan
   kernels at ~56 GB/s effective (3.4 GB of dense weights per token in ~60 ms;
   the GPU's peak is 448 GB/s) and 554 synchronous submit-and-wait round trips
   per token.
5. **CPU work.** Native still does HC mixing, QSA attention, routing and the
   MoE sums on the CPU (~70-90 ms per token across stages).

Linux's full configuration is in
`results/linux-parity-investigation-2026-11-10/linux-digest.json`
(`iq2-t5-full-2k-code-1000b`: `config.args` and `config.env`).

## 3. Console facts and measured limits

| Fact | Value | Evidence |
| --- | --- | --- |
| Title direct-memory pool | 12,280,922,112 bytes | `/health` `live_direct_total_bytes` |
| Flexible memory | 470 MB configured, 392 MB free | `live_flexible_*` |
| Logical CPUs | 16 (8 Zen 2 cores) | `live_cpus` |
| Free pool after load (default 1.5 GiB reserve) | 1.69-1.85 GB | d1/d2 |
| Free pool after load (384 MiB reserve, 4 GiB tier) | ~389 MB | d5/d6 |
| `/data` real free / title's view | 385.9 GB / 16 GiB (sandbox cap) | `statfs.elf` |
| M.2 `/mnt/ext1` free | 932 GB (title cannot see it) | `statfs.elf` |
| Payload write speed | /data 0.22 GB/s, M.2 0.54 GB/s | `wbench.elf`, pack builds |
| Title (sandbox) write speed | a few MB/s, then stalls | in-title pack build |
| Loopback TCP | 2.82 GB/s, 0.51 ms per 1.44 MB | `loopback.elf` |
| GPU timestamps | supported, 10 ns | `/health` |

Random reads of the model files (`readbench-*`, `readbench3`):

| Pattern | Internal SSD | M.2 |
| --- | ---: | ---: |
| 1 reader, 1.44 MB | 0.70 GB/s | 0.96 GB/s |
| 1 reader, 64 MB | 1.44 GB/s | 1.73 GB/s |
| 2 readers, 1.44-16 MB | 0.26-0.31 GB/s | 0.28-0.36 GB/s |
| kernel AIO, 16 in flight, 1.44 MB | 0.87 GB/s | 0.88 GB/s |
| POSIX AIO, 8+ in flight | 0.08 GB/s | - |
| 1 reader on each device at once | 1.21 GB/s (1.44 MB), 2.10 GB/s (16 MB) | |

In the title with the pack, one expert (1.44 MB) takes ~1.4 ms at the median.

## 4. How to work

### Build and test on the PC

```sh
cd ps5-native
B=build-perf   # any new directory
cmake -S . -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DPS5_NATIVE_VULKAN_OPERATORS=ON \
      -DVulkan_INCLUDE_DIR=$PWD/build-deps/Vulkan-Headers/include -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build $B -j"$(nproc)" && ctest --test-dir $B -j8          # 41 suites must pass
# sanitizers: add -DCMAKE_BUILD_TYPE=Debug -DPS5_NATIVE_SANITIZERS=ON in another directory
```

`-DPS5_NATIVE_VULKAN_INCLUDE_DIR` is read only by the PS5 target build; the
host needs `Vulkan_INCLUDE_DIR`. Three tests need numpy in the chosen Python.

### Build and deploy the title (about 1 minute)

```sh
bash app/strata/build_engine.sh                 # eboot in .cache/engine-build/kit/dist/PPSA99584
python3 tools/deploy/deploy.py backup results/<new-dir>   # once, before the first upload
python3 tools/deploy/deploy.py upload
python3 tools/deploy/deploy.py conf results/perf-2026-11-10/conf/recommended-exact.conf
python3 tools/deploy/deploy.py relaunch         # prints "check"/"payload reported failure" even when it worked
python3 tools/deploy/deploy.py wait
```

FTP (port 2121) is `tools/deploy/ftpsrv.elf`, started through elfldr (9021);
the elfldr call times out by design while the server keeps running. After a
console reboot, start in this order: `ftpsrv.elf`, `read-broker.elf`, then the
title (relaunch payload or the home screen).

### Measure (about 1-2 minutes)

```sh
python3 tools/deploy/deploy.py relaunch; python3 tools/deploy/deploy.py wait
python3 tools/deploy/decode_pair.py --label my-change
```

It prints decode t/s, ms per token, the stage split, hit rate, misses and
predictions per token, submissions per token, and the first words of the
answer. For an exact-routing change the answer must not change. The engine log
is `/data/strata/engine.log` (FTP). `/health` has `live_*` memory/CPU fields.

### Payload tools

`bash tools/deploy/build_payload_tools.sh` (after the title build) builds them
into `build-ps5-readbench/`; see the header of that script for each tool.
Run one with `console.run_elf(host, 9021, path, timeout)`.

- `build-pack.elf` / `build-pack-m2.elf`: write `experts.pack` next to the
  model on `/data` (192 s) and on the M.2 (66 s). The layout table comes from
  the title's own log: start the title once with `expert_pack` set, then
  `python3 tools/deploy/make_pack_layers.py`, then rebuild the payloads.
  Rebuild packs after any change to the model, `expert_stage_bytes`,
  `offsets()` or `src/expert_pack.cpp`.
- `read-broker.elf`: serves the M.2 pack on 127.0.0.1:29138, read-only, until
  a client sends the stop request (`RangeRequest{~0ULL, 0, kRangeMagic}`).

## 5. What exists now (all opt-in except the bug fixes)

`engine.conf` keys added on 10 Nov (parser: `src/title_config.cpp`; wiring:
`app/strata/engine_thread.cpp`):

| Key | What it does | Code |
| --- | --- | --- |
| `io_workers` | expert readers (was silently overwritten to 4; fixed) | engine_thread.cpp |
| `io_depth` | batch N role reads per reader via kernel AIO (slower; leave 0) | expert_stream.cpp, replay.cpp |
| `expert_staging_mib` (<= 8192) | requested expert tier; plan grants what fits | memory_plan.cpp |
| `memory_reserve_mib` | plan reserve (default 1536) | memory_plan.cpp |
| `expert_cache_policy = global` | one LRU (needed by layer-major prefill) | expert_stream.cpp |
| `prefill_layer_major = N` | prompt chunk runs layer by layer | qwen4exp_session.cpp |
| `expert_group = 1` | ready experts share one GPU submission | moe_compute.cpp, expert_compute.cpp |
| `cpu_workers = N` | thread pool for QSA heads and HC token loops | task_pool.cpp, qsa_state.cpp, hc_compute.cpp |
| `expert_pack = path` | one read per expert from the pack | expert_pack.cpp, expert_stream.cpp |
| `expert_pack_build = 1` | build a missing pack inside the title (very slow; off) | qwen4exp_session.cpp |
| `expert_pack_remote = host:port` | second pack reader through the broker; falls back to local | range_server.cpp |
| `fast_gemv = 1` | one-token kernel `shaders/quant_gemv.comp` (types 30, 23, 22, 16, 42) | vulkan_compute.cpp |
| `expert_predict = N` | prefetch next layer's top-N experts, demand first, stale hints cancelled | moe_compute.cpp, expert_stream.cpp |

Always on now (bug fixes): the dense ledger's per-pending-matrix floor (head
was streamed), 64 MiB per-matrix bound (ple_key was streamed), the route
counter, batched dense submissions when matrices are resident
(`DenseCompute::call`), the race in grouped admission (HTTP 500), and the
Vulkan non-coherent fix (`make_buffer` flushes its zero fill).

Responses carry the stage timers (`profile.intervals`: `trunk.*_s`,
`moe.*_s`), `cache_prediction_submitted/hits`, `cache_read_batches`.

## 6. Tried and not worth repeating

| Idea | Result | Probe |
| --- | --- | --- |
| Kernel AIO batches of 30 reads | 0.37 vs 0.94 t/s | p05 |
| More readers on one device with the pack | 1.93 vs 2.99 t/s | e2 |
| 1 reader without the pack | 0.73 vs 0.94 (4 readers) | p06 |
| Trim the 4 GiB dense budget to the weight bytes | engine failed: ~1 GB of per-matrix activation buffers live in that budget | log |
| Build the pack inside the title | sandbox writes stall at ~2 MB/s | log |
| MTP drafts (old build, cap 20) | 1.72-1.77 vs 2.21 t/s: each draft read ~100 MB of MTP experts; multi-token kernels slow | p11 |
| Prefetch without demand priority | 3.46 vs 3.73 t/s (reader saturated by wrong guesses) | g1 |
| Prefetch 4 instead of 10 | 3.91 vs 4.01 | g4 |
| Partitioned cache with layer-major prefill | each layer keeps ~42 experts; use `global` | - |

## 7. Plan, in order

Gains are **estimates** unless a probe is named. Check each step with
`decode_pair.py` and keep the answer text unchanged for exact changes.

### P1. Speculative decoding (largest lever; Linux's ~3 tokens per pass)

1. **Multi-token fast kernels.** `quant_gemv.comp` handles `tokens == 1`
   only; verify windows (2-5 tokens) fall back to `quant_rows`/
   `quant_rows_tiled`. Extend it to 2..8 tokens: decode each weight group
   once, keep one accumulator per token, `x[t * width + col]`,
   `y[t * out_rows + out_row_offset + row]`; relax `gemv_shape()`
   (vulkan_compute.cpp) to `tokens <= 8`. Add nt 2..8 cases to `gemv_cases`
   in tests/test_vulkan_operators.cpp.
2. **MTP with resident experts.** The pack `/data/strata/mtp-native.gguf`
   (822 MB, 28 tensors, Q2_0 experts) is read through the drafter's own small
   ExpertStream (`src/mtp_drafter.cpp`, `MtpDrafter::Config`), ~100 MB of
   reads per draft (p11, `mtp_read_bytes`). Keep all 512 MTP experts resident
   (~700 MB **estimate**): take it from `expert_staging_mib` or free memory
   with P3 first. Measured acceptance on the old build: 37/51 (draft 2),
   44/73 (draft 4). Request: `{"speculation":{"kind":"mtp","max_draft_tokens":2}}`.
3. **Suffix speculation** (already implemented, free drafts on repetitive
   text): measure it with the new kernels.
4. **DFlash2 port** (Linux's choice, 94% acceptance on code). Linux assets:
   `--draft-model .../dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack`,
   `--mtp-draft-vocab .../draft_vocab.bin` under `/data/models/q38-speed-assets/`
   on the Linux system. Find where they physically live and their Strata
   source (`grep -rn dflash ../src ../include`). Large job.
5. With speculation, consider the Linux verify trick `verify_entry_cap = 20`
   + `verify_rank_fold = 1` (approximate; already implemented).

### P2. GPU kernels (~60 ms GPU per token)

- `quant_gemv` reaches ~56 GB/s. Ideas: `subgroupAdd` instead of the shared
  memory tree; `uvec2`/`uvec4` loads; several rows per lane group sharing x
  loads; x in shared memory for short rows (HC up: 320 columns).
- Experts: one dispatch for all ready experts of a layer (index the slots),
  or fuse gate+up+SiLU (one pass over x).
- Measure per kernel: GPU timestamps work (10 ns); per-call query slots would
  need a larger query pool in `vulkan_compute.cpp`.

### P3. More cache in the same memory (83 misses per token)

- **QSA KV cache:** FP32 and preallocated for 32K tokens (1,668,354,096 bytes)
  even for short prompts. FP16 halves it, K8V4 (Linux) cuts ~5x. Freed memory
  goes to `expert_staging_mib` (~580 experts per 0.8 GB). Opt-in flag; it
  changes numerics slightly.
- **Dense activation buffers:** every `DenseCompute` owns input/output
  buffers sized for 32 tokens; ~1 GB together. Shared scratch (one input per
  input width, one output per layer) would free most of it. Then the 4 GiB
  dense budget can shrink (see section 6 for why it cannot today).
- **Smarter eviction:** Linux uses `cycle-frequency` plus a usage-profile
  pinned set. Record routes (`"route_trace": N` request field) and replay
  policies offline (`results/console-2026-11-10/replay_routes.cpp`).
- **OS file cache (idea, untested):** check whether reading the same 1 GB
  twice is faster the second time. If the PS5 OS caches file data outside the
  title pool, it is free extra cache.

### P4. CPU work and synchronisation (~90 ms per token outside GPU busy)

- `moe.cpu_s` is 26.8 ms per token. `try_submit` and `predict` scan all 2,843
  slots and iterate the whole cache map to find a free slot or the LRU victim,
  for every miss and every prediction. Keep a free list and an LRU list
  (O(1)).
- 554 submissions per token remain. Record more of a layer into one command
  buffer: needs CPU steps on the GPU (HC low-rank SiLU and combine: the
  `gpu_hc` shaders exist; routing top-k; QSA attention: `gpu_preset` stages
  exist but duplicate the KV cache).
- Overlap: a second command buffer and fence (or timeline semaphores) so the
  CPU prepares the next stage while the GPU runs.

### P5. Storage

- **PS5 hardware I/O (research, the only route to Linux-class reads):**
  libkernel exports `sceKernelAprSubmitCommandBuffer`,
  `sceKernelAprResolveFilepathsToIds*`, `sceKernelAprGetFileSize`; the payload
  SDK has no `libSceAmpr` command-buffer library. Possible paths: load the
  system module from the title, or reconstruct the command format.
- **Broker:** one request at a time (read, then send: ~2 ms per expert).
  Pipeline it (several requests in flight on one device: read the next while
  sending), or use shared memory instead of TCP.
- **O_DIRECT on the pack** (records are 4 KiB aligned): untested in the title.

### P6. Prefill

- With the pack, 2 readers on one device are better for prefill (5.34 vs 4.03
  t/s, e2 vs e1) but worse for decode: make the reader limit depend on the
  phase (prefill N, decode 1 per device).
- At 2K tokens, QSA attention was 61 s and HC 41 s of 252 s on the CPU (p16):
  GPU attention for prefill, and the multi-token kernels from P1.
- Larger `prefill_layer_major` chunks (42 MB of CPU memory per 1,024 tokens).

### P7. Approximate modes (opt-in, need a quality check)

`route_tail_rank = 5` measured 2.21 vs 1.37 t/s on an older build (p09); not
re-measured with the pack and kernels. Linux's 39.9 t/s preset uses tail skip
5 + verify entry cap 20 + DFlash2. Label any result as approximate.

## 8. Linux tricks and their native status

| Linux (`config.args` / `config.env`) | Native |
| --- | --- |
| `--pack contiguous-pack` | done: `experts.pack` |
| `--mmap-experts` (page cache = free RAM) | no; see P3 OS file cache |
| `--resident-budget-gib 3.0`, `--expert-profile` | no; LRU only (P3) |
| `--expert-cache 2`, `STRATA_PS5_DECODE_HOT_MIB=768` | one 4.29 GB tier |
| `STRATA_PS5_DEMAND_POLICY=cycle-frequency`, `DEMAND_BESTFIT` | LRU, best-fit slots |
| `STRATA_PS5_DEMAND_DIRECT_IO`, `STRATA_STAGER_THREADS=16` | not possible on the PS5 filesystem; 1 reader per device |
| `STRATA_PS5_DEMAND_OVERLAP` | grouped experts compute as reads finish |
| `--draft dflash2 --spec 4 --draft-conf 0.7 --draft-cap 4` | missing (P1) |
| `--kv k8v4 --kv-resident 9216` | FP32 KV (P3) |
| `STRATA_PREFILL_LAYER_MAJOR`, `LM_TOKENS=8192`, `PREFILL_MMQ` | layer-major 1024, no MMQ |
| `STRATA_ROUTE_TAIL_SKIP`, `STRATA_PS5_VERIFY_ECAP`, `ECAP_RANK_FOLD` | implemented: `route_tail_rank`, `verify_entry_cap`, `verify_rank_fold` |

## 9. Known issues and risks

- The broker is a payload: lost on reboot. Without it the title logs
  `expert pack: no remote reader` and runs at ~4.33 t/s.
- `deploy.py relaunch` reports a failure even when the relaunch worked (the
  payload's `still_running` check); always follow it with `deploy.py wait`.
- ftplib raises on DELE because ftpsrv answers 226; the delete still happens.
- A missing/stale pack now falls back to role reads with a log line (source
  newer than the deployed build). Do not set `expert_pack_build = 1` on the
  console: the sandbox cannot write 35 GB in reasonable time.
- The memory plan leaves ~20-60 MB of GPU headroom at a 4 GiB tier. A new GPU
  allocation can fail with "Vulkan allocation exceeds the configured memory
  limit"; lower `expert_staging_mib` or raise `memory_reserve_mib`.
- `build-ps5-readbench/` is matched by the repository's `build*/` ignore
  rule; payload sources live in `src/native_*` and `tools/deploy/payloads/`.

## 10. File map

| Path | What |
| --- | --- |
| `results/perf-2026-11-10/README.md` | every measurement of 10 Nov |
| `results/perf-2026-11-10/conf/` | settings used per probe; `recommended-*.conf` |
| `results/perf-2026-11-10/*.json` | raw probe responses (profile, counters) |
| `tools/deploy/` | deploy, probe, decode_pair, payload build, pack layout generator |
| `shaders/quant_gemv.comp` | one-token kernels |
| `src/expert_pack.cpp`, `src/range_server.cpp` | pack format, broker protocol |
| `src/native_build_pack.cpp`, `src/native_read_broker.cpp`, `src/native_readbench*.cpp` | payloads |
| `LINUX_PARITY_PERFORMANCE_REQUIREMENTS_2026-11-10.md` | earlier requirement list (R01-R18) |
| `../ps5/` | Linux-on-PS5 tuning records |

## 11. Implementation log (this session)

Console was **not** contacted: it is in use by another session. Everything below
is host work with host tests. No speed number is claimed.

### 11.1 Multi-token `quant_gemv` (P1.1)

`shaders/quant_gemv.comp` now serves **1..8 tokens** for BF16 (30), IQ4_XS (23),
IQ2_S (22), IQ2_XXS (16) and Q2_0 (42). Each lane keeps one accumulator per
token, so a weight group is decoded **once for the whole verify window** instead
of once per row. Output keeps the `quant_rows` layout (`out_rows` stride,
`out_row_offset`); the reduction is a tree per token.

`gemv_shape()` accepts `tokens <= 8`, and both dispatch entry points map
`quant_rows` **and** `quant_rows_tiled` onto it, so a 2..8-row window reaches the
fast kernel whichever operator the caller picked. A window wider than 8 falls
back to the row kernel rather than being clamped.

New `VulkanStats::fast_gemv_calls` / `fast_gemv_multi_token_calls`, so a receipt
can prove the kernel ran instead of inferring it from speed.

Tests (`vulkan-operators`): the sweep now covers `tokens = 1, 2, 3, 5, 8` on four
representative shapes and `1, 8` on the rest, each against an independent FP64
reference per token, through both the single dispatch and the batch recorder;
plus a selection probe that fails if a 5-token window does not reach the fast
path or if a 9-token window is reported as one. 663 cases, 5,360,501
comparisons, worst scaled error `2.38418579e-6`.

Time cost: the operator suite went from ~56 s to ~190 s. Its CTest timeout was
raised from 180 s to 900 s for that reason.

### 11.2 O(1) expert-slot selection (P4)

`SlotIndex` (`include/ps5_native/slot_index.hpp`, `src/slot_index.cpp`): free
lists per size class, one global LRU list, one LRU list per layer, and pinning.
`ExpertStream` now uses it for admission, hits, eviction, prediction and release
instead of scanning every slot and the whole `std::map` cache. `ExpertStream::
validate()` cross-checks the index against the map and the slot flags.

Host microbenchmark of one admission decision at 2,978 slots (a 4 GiB tier of
1.44 MB expert images), 2,880 demands: **~2.09 µs (scan) vs ~164 ns (index),
ratio ~12.7x**. That is a mechanism measurement on this workstation, not a
console result; on the console the same scan also crosses 2,843 `std::map`
nodes, which the benchmark does model but the PS5 CPU is slower than this one.

Test (`slot-index`): best-fit class selection, LRU order and pinning, per-layer
order with one layer's eviction not disturbing another, structural validation
rejects a double pin/resident/evicted-while-pinned slot, and — the point — the
number of comparisons for 20 evictions is **identical at 64 and 2,048 slots**
(60 steps each), so the work cannot grow with the cache.

`strata.cache_selection_steps` reports the work per request.

Eviction had the same problem from the other side: finding which key a victim
slot held meant scanning the whole cache map. `ExpertStreamState::slot_key` now
records the key next to the slot, so eviction is O(1) too, and
`ExpertStream::validate()` cross-checks it against the map both ways.

### 11.3 Capability report says what the kernels now are

`R08` is no longer hard-coded `not_implemented`: it reports `partial` when the
fast kernel is enabled, names the formats, distinguishes a one-token kernel from
a 1..8 token window, and always refuses the claim "a measured per-kernel head or
expert kernel profile" because no such measurement exists. `capabilities` test
covers absent / one-token / window, so the report cannot drift from the build.

### 11.4 What is still open from the plan

- P1.2 MTP with resident experts, P1.4 DFlash2, P2 kernels, P3 KV compression and
  shared activation scratch, P5 PS5 hardware I/O: untouched.
- No console measurement of 11.1 or 11.2. Both need `decode_pair.py` on the
  console before any speed claim.
- The verify-window speedup from 11.1 depends on speculation: without drafts a
  decode token is still a 1-token window, which uses the same kernel as before.
  The gain is real only together with P1.2/P1.4.
