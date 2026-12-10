# Qwen3.6-35B-A3B on the PS5: 128K context, faster decode, Strata only

Date: 2026-11-01
Engine: Strata 0.1.55 plus upstream q36 PRs #3903/#3904/#3905 and local patches
Hardware: PS5, gfx1013 (RDNA2, 36 CUs, wave32), 14.1 GiB visible RAM, 7.05 GiB GTT, 1 TB M.2 at `/data`

## Result

**Qwen3.6-35B-A3B now runs with a 131,072-token context on the 14 GB console,
and the server is live.**

- Model: `Qwen3.6-35B-A3B-UD-IQ2_M.gguf`, 11,882,969,376 bytes
- SHA-256: `b989da14b63b29bd469cb1fab5bd16b422ab921787569b4b2bb4fd61e26129b8` (verified)
- Expert sidecar: `Qwen3.6-35B-A3B-UD-IQ2_M.experts.bin`, 9.27 GiB
  (9,949,536,256 bytes); bytes verified against the GGUF for sampled
  layers/experts
- Server: `http://<ps5-ip>:8081/`, `max_context: 131072`
- KV cache: **k8v4** (int8 keys + rotated q4_0 values), ~9.5 KB/token
- Attention: grouped-query decode attention (one KV read per KV head, not per
  query head)

| Test | Result |
| --- | ---: |
| 128K decode, cache filled to 131,060 cells | **28.6 tok/s** |
| 128K, fp16 KV (fallback) | 19.6 tok/s |
| 128K, stock fp32 KV | fails: `cudaMalloc ... out of memory` |
| 64K, fp32 + grouped-query attention | 18.8–19.1 tok/s |
| 64K, fp32 release attention | 7.7 tok/s |
| 8K, 12 CPU workers | 33.7 tok/s |
| 128K, 12 CPU workers | 19.6 tok/s (fp16), 28.6 (k8v4) |
| 128K, 16 CPU workers | 15.0–15.9 tok/s |
| Prompt read at 128K, 1,024-token chunk | **50–54 tok/s** (`--prefill 1024`) |
| Prompt read at 128K, 256-token chunk | 36–40 tok/s |
| Real 1,585-token needle | correct `ZX-9174`, 50.8 prompt tok/s |
| Real code answer, 104 tokens | 15–31 tok/s (median 21.8) |
| `2+2`, thinking off | `4`; ~1.0–1.6 s |
| Capital of France | `Paris` |
| Bat/ball | `$0.05` |

Memory while serving 128K: ~5.8 GiB used, 8.4 GiB page cache, 8.3 GiB
available; GTT 4.78/7.05 GiB used. No OOM.

## The 128K arithmetic

Qwen3.6-35B-A3B has 10 full-attention layers, 2 KV heads, head_dim 256.

```
fp32:  10 * 2 * 256 * 2 * 4 = 40,960 B/token -> 5.00 GiB at 128K
fp16:  20,480 B/token                          -> 2.50 GiB
k8v4:   9.5 KB/token                           -> ~1.25 GiB
```

Stock fp32 at 128K needs 5.00 GiB of KV plus 1.71 GiB dense weights, the
attention buffers and the prompt buffers, above the 7.05 GiB GTT. It fails in
`cudaMalloc` before the model starts. fp16 fits with 1.80 GiB free; k8v4 fits
with 2.70 GiB free and leaves more room for the expert page cache.

The grouped-query attention is the second half of the fix: the release kernel
reads each KV cell once per query head (16 reads for 16 query heads on 2 KV
heads); the grouped kernel reads each cell once per KV head (2 reads). At 64K
that alone moved decode from 7.7 to 18.8–19.1 tok/s.

## Upstream work used

The q36 engine work is from the upstream stack by `xyehya`, merged 3-way onto
this checkout:

- **#3903** `qwen35: decode attention that holds up at long context`
  (`--kv fp16|int8|k8v4`, `--gqa-attn`, `--attn-mma`). This is the core fix.
- **#3699** `q36-01-q4k-down` (the Q4_K down format instance; harmless for this
  IQ2_M pack, which uses IQ3_XXS/IQ4_XS/IQ2_S downs).
- **#3904** `faster prompt reads at long context`: integrated, but its
  `--fused-prompt-attn` and `--chunked-gdn` are **CUDA-only**; the HIP build
  disables them.
- **#3905** `faster decode chain`: integrated; measured **neutral** here
  (19.5 vs 19.6 tok/s at 128K), so no speed claim is made for it.

Local changes kept on top:

1. `STRATA_Q36_EXPERTS_FILE`: the 9.27 GiB sidecar as a read-only mmap on
   `/data`, so the kernel can evict cold experts instead of holding an
   anonymous 9.27 GiB arena. This is the low-RAM tier.
2. `STRATA_Q36_NO_MTP_LAYER=1`: skip the MTP block (its experts are Q2_K/Q3_K;
   the native kernels do not take them). No speculative drafts.
3. `STRATA_D_FMTS` adds IQ3_XXS (18), IQ2_S (22) and Q4_K (12) downs; UD-IQ2_M
   needs the IQ3_XXS and IQ2_S instances.
4. `STRATA_Q36_FILL_CTX=N`: test-only benchmark hook that fills the KV cache to
   N cells and measures decode without a long prompt. Default off.
5. `STRATA_Q36_PAGEABLE`: allocate the expert arena pageable instead of pinned.

## Configuration

`/data/models/q36-iq2m-server.json`:

```
--native /data/models/Qwen3.6-35B-A3B-UD-IQ2_M.gguf
--max-context 131072 --prefill 1024 --expert-vram 0 --cpu-threads 12
--kv k8v4 --gqa-attn
```

- **12 CPU workers** (13 threads with the host) is the measured balance on the
  8-core/16-thread Zen 2. 16 workers lose 25–35%.
- **`--expert-vram 0`** is the best balance: the GPU runs dense weights and the
  grouped-query attention; the CPU runs the experts from the page cache. 0.5 GiB
  of GPU expert slots adds no speed, and 1.0/1.5 GiB stalls in pageable slot
  placement.
- **`--prefill 1024`** raises prompt reads at 128K from 36–40 to 50–54 tok/s
  and does not hurt decode. `--prefill 2048` adds ~0.4 GiB and 14 s startup for
  no real gain.
- **k8v4** is the speed default. The **fp16 fallback** config is
  `/data/models/q36-iq2m-server.fp16.json` (same context and threads, `--kv
  fp16`). Copy it over the server config and restart to switch.
- int8 at 128K timed out once before the model log; it was not pursued.

## Quality checks

With k8v4: `2+2 -> 4`, `Paris`, `$0.05`, the farmer/sheep `9`, the
machines/widgets `5`, the three-boxes `Apples+Oranges`, correct Fibonacci code,
and a 1,585-token needle answered `ZX-9174`. The same prompts are correct with
fp16. k8v4's V is q4_0 after a Hadamard rotation; it is more aggressive than
fp16, so fp16 remains the fallback if a long-context task shows retrieval loss.

## Limits

- A **single cold 128K prompt** is still expensive: ~50 tok/s at the 1K-chunk
  level, and the attention cost grows with prompt length. 128K is practical for
  long conversations with prefix reuse, not for one 128K-token cold read.
- No MTP drafts (Q2_K/Q3_K MTP block).
- The long-prompt wins in #3904 (`--fused-prompt-attn`, `--chunked-gdn`) need
  CUDA sm_80; this gfx1013 HIP build compiles them out.
- The server has **no API key** and listens on `0.0.0.0:8081`. Keep it on a
  trusted network, or add `"api_key"` and restart.
- The M.2 remains a normal data disk; nothing was formatted or repartitioned.

## Files

- Model: `/data/models/Qwen3.6-35B-A3B-UD-IQ2_M.gguf`
- Expert sidecar: `/data/models/Qwen3.6-35B-A3B-UD-IQ2_M.experts.bin`
- Tokenizer: `/data/models/qwen36-iq2m-tokenizer/tokenizer`
- Server config: `/data/models/q36-iq2m-server.json`
- fp16 fallback: `/data/models/q36-iq2m-server.fp16.json`
- Start/stop: `/data/models/start-q36-iq2m-server.sh`,
  `/data/models/stop-q36-iq2m-server.sh`
- Direct chat: `/data/models/q36-chat.py`
- Fill/context benchmark: `/data/models/run-q36-kv.sh`,
  `/data/models/run-q36-pp.sh`
- Engine source backup: `/data/build/kv128-src/`
- Final binary: `/data/build/strata.k8v4-final`
- Full investigation log: `<original-checkout>/GOAL_128K_SPEED.md`

## Speed ceiling: why 50 tok/s is a 32 GB result

The 50–75 tok/s community numbers for Qwen3.6-35B-A3B use **32 GB RAM**:

- PolyStrata: 73–75 tok/s on an 8 GB card + 32 GB RAM, MTP 84–93%.
- cyber-on-strata: 57.7–63.5 tok/s on an RTX 4080S 8 GB + 32 GB RAM, 18.33 GiB
  experts pinned, 4.2 GiB GPU cache, 78% hit rate, CPU pool 5.4 ms/token.
  It reports MTP as net-negative (acceptance 0.55–0.58).

This PS5 has 14.1 GB. Its expert arena is 9.27 GiB; the IQ2/IQ3 CPU kernels are
codebook-bound at ~5.2 GB/s, while Q4_K/Q2_K nibble kernels run ~21.7 GB/s. The
Q4_K arena (18.33 GiB) does not fit, and UD-Q2_K_XL's main experts are IQ2_XS/
IQ3_XXS, not Q2_K, so it does not get the faster kernel.

Measured here:

| Configuration | Decode |
| --- | ---: |
| 128K, k8v4, 0 slots, 12 workers | **21.8–27.9 tok/s** (104-token code), 28.6 fill |
| 8K, k8v4, 0 slots | 22.8 tok/s |
| 8K, k8v4, 1.0 GiB slots | 26.0 tok/s (+14%, 27.4% GPU hit) |
| 8K, k8v4, 1.5/2.0 GiB slots | 8.8 / 11.0 tok/s (page-cache eviction, swaps) |
| 128K, k8v4, 1.0 GiB slots | 7.5 tok/s (sidecar evicted) |
| MTP 2 drafts, CPU Q2_K/Q3_K | 8.6 tok/s at 80% acceptance (3-row verify) |
| Prompt read at 128K, prefill 1024 | 50–54 tok/s |

So **50+ tok/s is a prompt/short-answer number on this PS5**, not a 35B
128K decode number. A 35B model at 128K on 14 GB is bound by the CPU expert
kernel and the missing 18 GB host bank. The only route to 40–50 decode here is
new kernel work: a Q2_K/Q4_K expert pack with GPU Q2_K kernels and a larger hot
cache, or a 32 GB machine; a smaller model is the immediate 50+ option.

## Router top-k test

`STRATA_Q36_TOPK` is a test switch on the same 8K coding prompt:

| top-k | decode | quality |
| ---: | ---: | --- |
| **8** | **23.5 tok/s** | correct Fibonacci |
| 6 | 17.8 | code, slower |
| 4 | 21.0 | degraded/thinking |
| 2 | 32.2 | broken text |

Fewer experts did not reduce the CPU pool time proportionally; the per-layer
pool barrier and changed working set dominate. Top-2 is fast but unusable.
The default stays 8.

## 64K result and the GPU-aperture experiment

The boot test raised the amdgpu/TTM GTT to **12.89 GiB**, but the HIP/KFD
compute aperture stayed **7.049 GiB**. The extra 6.8 GiB cannot be used by HIP,
so all-in-VRAM at 64K failed. The best 64K configuration is the sidecar-backed
one: CPU experts from the page cache, 0 GPU slots, k8v4, prefill 1024,
12 workers.

| 64K test | Result |
| --- | ---: |
| `2+2` first request (cold) | 4, 11.2 tok/s |
| 104-token code, cold | 11.2 tok/s |
| 104-token code, warm | **36.9 tok/s** |
| Page cache | 4.2 GiB |
| HIP total | 7.049 GiB |

This is better than the 128K warm result (27.9 tok/s). The first request after
start is cold; the second is steady state. The boot command line is backed up
at `/boot/efi/cmdline.txt.before-gtt13`; the 64K config is
`/data/models/q36-iq2m-server.64k-sidecar.json`.

## The 50 tok/s result: 8K, 1 GiB slots, 8 workers

The key was the **CPU worker count**, not another quant. Twelve workers on
eight physical cores oversubscribe the pool. With **8 workers** plus the
**1.0 GiB GPU expert cache**, the same 104-token code request reaches:

| Request | tok/s |
|---:|---:|
| first (cold) | 10.8 |
| 2–6 | 25–43 |
| 7–12 | **48–53.8** |
| last-8 median | **50.8–51.0** |

That is the 50+ tok/s class the user expected. The server is at 8K with:

```text
--max-context 8192 --prefill 1024
--expert-vram 1.0 --cpu-threads 8
--kv k8v4 --gqa-attn
```

At 64K the same machine is stable at **35.9 tok/s** with 0 slots and 8 workers.
The 64K + 1.0 GiB slot configuration cannot start because the slot copy is
attempted with too little free RAM; it hung in the HIP runtime and was killed.

### The 13 tok/s report is cold start

The first request after a restart is 7–11 tok/s, the second ~25–29, and it
takes 6–7 requests to reach 50+. A warmup helper is installed at
`/data/models/warmup-q36.py`; run it after every server start. This is not a
new model or a new quant, it is the same model properly warmed.

## Important correction: 50 tok/s is prompt-specific

The 50.8 tok/s result is real but uses the 1 GiB GPU slot cache, which holds
only 27 of 256 experts per layer. It specializes to a repeated prompt. With
mixed prompts the same config measured **11.6 tok/s** median, worse than
0 slots at **20.8 tok/s** (8 workers) or 17.2 (12 workers).

The live server is therefore the general-purpose config:

```text
8K, 0 GPU expert slots, 8 CPU workers, k8v4, prefill 1024
```

Measured general mixed prompts: **17–21 tok/s**. Repeated same code prompt
with 1.0 GiB slots: **40–52 tok/s** after 6–7 warm requests. The first request
after a start is still 7–11 tok/s.

Use `/data/models/q36-iq2m-server.8k-best.json` if you want the benchmark
config; use `/data/models/q36-iq2m-server.8k-general-best.json` for normal
varied use.

### Final live state

The live server is 8K, **0 slots, 8 workers**. First code request after a
start: 12.3 tok/s. After `/data/models/warmup-q36.py`, the same 104-token code
answer is **35.6 tok/s** (warmup runs 2–8 were 35.6 each). Mixed new prompts
are 17–21 tok/s. The 1.0 GiB-slot benchmark config reaches 40–52 on a repeated
prompt but only 11.6 on mixed prompts, so it is kept as an optional config.

The server is left running and warm at `http://<ps5-ip>:8081/`.

## 2026-11-05 continuation: 7 workers, and why 59 was misleading

The saved logs contain `59.0–59.9 tok/s` lines, but they are mostly **prompt
reads** for a 35-token prompt. The best sustained short-output sample in those
logs is `58.4 tok/s` for 15 generated tokens. The sustained 104-token code
decode was `53.8–54.1` with 12 workers.

The current best safe configuration is:

```text
top-4 routing, 7 CPU workers, 128K context, prefill 128,
no GPU expert slots, no CPU pinning, k8v4, GQA, file-backed experts
```

Measured on 2026-11-05 with the rebuilt engine:

| Test | Result |
| --- | ---: |
| Mixed prompts, steady median | **56.7 tok/s** |
| Mixed prompts, peak | **58.7 tok/s** |
| 104-token code prompt, median | **56.4 tok/s** |
| Quality gate | 10/10 reference, 6/6 hard probes |

Worker sweep at top-4/128K: 12 `53.95`, 10 `48.95`, 8 `51.7`, 7 `56.25`,
6 `53.1` mixed. Prefill 64/128/256 measured `56.0 / 56.25 / 50.05`. 64K context
measured `56.45`, effectively tied but with lower GTT. Pinning to physical cores
was worse (`54.7`), and 0.5 GiB GPU expert slots collapsed mixed prompts to
`40.55` and code to `17.5`.

Top-3 routing is much faster at **63.75 mixed / 63.2 code**, but it failed
arithmetic: `34*19 -> 686` and `123+456 -> 600` (6/8). It is saved as an
experimental config, not the default.

Config: `/data/models/q36-iq2m-server.128k-TOPK4-7w.json`.
Launcher: `/data/models/start-q36-fast.sh`.
Top-3 experiment: `/data/models/q36-iq2m-server.128k-TOPK3-7w.json`.
The rebuilt engine adds opt-in top-3 support; the top-4 path was rechecked.

## 2026-11-05 scheduler pass: prompt tasks

The CPU pool's default is about 24 row tasks. For a prompt chunk, 48 tasks
improved load balance without changing decode: direct `--bench-pp` measured
**132.4 tok/s at 2K** and **130.5 tok/s at 8K**, against **120.7 / 125.6** for
the control. The live server stayed at **56.5 mixed / 56.2 code**, with 10/10
reference and 6/6 hard probes. 96 tasks was worse on decode; host-core sibling
and physical-core pinning were neutral or worse. The production config is
`q36-iq2m-server.128k-TOPK4-7w-pre48.json` and the launcher copies it.

## 2026-11-05 chunking investigation: 128 remains the safe maximum

The next pass tested larger prompt chunks while keeping them on the CPU pool:
`--prefill 256 --hybrid-rows 256`, and a 192-token variant. Both are faster for
short prompts, and both are **rejected** because decode collapses after an 8K
prompt on this 14 GB box.

| Test | 128 chunk / 48 tasks | 256 chunk / 128 tasks | 192 chunk / 128 tasks |
| --- | ---: | ---: | ---: |
| 2K prompt, best observed | 135.8-137.0 tok/s | **144.6-148.5** | not run |
| 8K prompt | 126.9-132.3 tok/s | 118.9-128.2 | **139.8** |
| Decode after 8K prompt | 47.3-55.5 tok/s | **8.4-44.0** | **21.4-51.2** |

GTT rose only 46 MiB at 256 (4148 -> 4194 MiB), so this is a page-cache margin
cliff, not raw VRAM exhaustion. Do not use 192/256 chunks for long prompts.

Other negative results in the same pass:

- Workers: 7 `136.0`, 8 `133.0`, 10 `133.4`, 12 `121.9` 2K pp median. Seven is
  best for both prefill and decode; a separate 12-worker prefill pool is not
  useful here.
- Prompt tasks at the safe 128 chunk: 48 `136.0`, 80 `128.6`, 128 `133.4`, 192
  `130.3` 2K pp median. Keep 48.
- CPU i-quant switches (`STRATA_IQ256_GATHER=0/1`, `STRATA_IQ_MT_MIN=1`) were
  neutral or worse (127.1-134.7 pp, 56.1-56.5 decode).
- Generalizing the fused top-4 router/shared-gate path was bitwise correct but
  speed-neutral (55.4-56.3 vs 55.6-56.5 code). Source reverted.

The `59 tok/s` lines in older logs are mostly prompt reads for a 35-token
prompt; the best short 15-token sample was 58.4. The honest sustained
104-token code decode is **56.2-56.5 tok/s**. Final live audit: code median
56.2, mixed median 56.4 (peak 58.5), 10/10 reference, 6/6 hard probes, GTT
4.05 GiB, available RAM 9.41 GB, no GPU faults. Config SHA-256
`a013e1ba94034aa62634644734878381c2e736defb381073b54b9cfe16f6a9cc`; engine
SHA-256 `3f856a830932de169bccf97a53a8f08e6bd5becfd6b213844e5072319a4b9142`.
Evidence: `ps5/results/q36-next-20261105/chunking-20261105/`.

After a restart or a long idle, the first 5-8 requests can sit at 49.9 tok/s
and then move to 56.2-56.3 with no config change. Warm the server before
measuring; do not compare a cold 49.9 with a warm 56.
