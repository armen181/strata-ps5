# Ornith-1.5-9B Q5_K_M on the PS5 (13 Nov 2026)

How fast AtomicChat's Q5_K_M build of Ornith-1.5-9B runs on the PS5, under Linux and natively in the PS5 OS
(through PS5LM, [below](#native-ps5-os-ps5lm)). Everything here was measured on the console (<ps5-ip>, gfx1013
GPU, 14.4 GB RAM) on 13 Nov 2026; the Linux runs with the Strata LAN server stopped.

## Result

| What | Prefill (8,192-token prompt) | Decode (1,000 tokens, thinking on) |
| --- | --- | --- |
| **Best: llama.cpp Vulkan, 32K context, top-k before the repeat penalty** | **369 t/s** | **49.1 t/s** (49.05-49.12, seeds 7, 13, 11, 19) |
| Same, llama.cpp's default sampler order | 369 t/s | 44.0 t/s |

Without sampling (llama-bench), decode is 53.7 t/s on an empty context and 51.4 t/s after an 8K prompt.

The whole model sits in GPU memory, so nothing is read from the SSD while decoding (unlike Qwen3.8). Each token
reads about 5.4 GiB of weights; at the GPU's measured ~410 GB/s that caps decode at about 70 t/s. llama.cpp's
Vulkan backend reaches about 300 GB/s (5.76 GB x 53.7 t/s).

## Native PS5 OS (PS5LM)

Same file, same 8K request, on the same console booted into the PS5 OS (firmware 13.590.001, etaHEN, ShadowMountPlus,
elfldr). Strata's native title (`ps5-native/`, PPSA99584) cannot load this model (its engine reads only `qwen4exp`),
so this used [PS5LM](https://github.com/cobanov/PS5LM) v0.11.0: llama.cpp's llama-server with ggml-vulkan on the
PS5_Vulkan RADV port, as a title (PPSA99575). Its llama.cpp reports build `b220-970b51c` (the release notes say
upstream b11827); Linux used 3cf03257. The GPU shows as "PlayStation 5 GPU (RADV NAVI21)" with a 12.0 GiB pool.
The request sends `min_p 0.05` explicitly, because PS5LM's server default is 0 and llama.cpp's (used on Linux) is 0.05.

**The 8K test** (8,192-token prompt, 1,000 tokens, thinking on):

| Setting | Prefill t/s | Decode t/s | Seeds, note |
| --- | --- | --- | --- |
| PS5LM's own plan: 64K, q8_0 KV, FA on, `-ub 64 -b 256`, default sampler order | 377.7, 386.2 | 44.28, 44.16 | 7, 13 |
| Same, top-k first | 385.9, 388.4 | 48.20, 48.20 | 7, 13; answers identical to the default order |
| **Linux's best settings: 32K, FP16 KV, FA on, `-ub 512 -b 2048`, top-k first** | **455.6-459.9** | **49.16-49.39** | 7, 13, 11, 19 |
| Same, default sampler order | 459.7 | 45.13 | 7 |
| 128K, FP16 KV, FA on, `-ub 512`, top-k first | 458.6, 457.1 | 49.42, 48.49 | 7, 13; same answers as at 32K |
| Linux, for comparison: 32K, FP16 KV, top-k first | 369.2-369.7 | 49.05-49.12 | 7, 13, 11, 19 |

- **Decode is the same as on Linux** (+0.5% at equal settings). **Prefill is 24% faster** (459 against 369 t/s);
  the cause is not established (different llama.cpp build and driver stack).
- The answers differ from Linux's for the same seed (different build, so different rounding); they read normally:
  reasoning, then the game.
- **More memory:** the pool is 12.0 GiB, and 128K with an FP16 KV cache loads (0.49 GiB left). Linux maps at most
  7,218 MiB, so 32K FP16 or 64K q8_0 is its limit.

**A 32K-token prompt** (256 tokens, top-k first, seed 7) shows that decode slows down a lot deep into the context:

| Setting | Prefill t/s | Decode t/s | Pool free when loaded |
| --- | --- | --- | --- |
| 128K, FP16 KV, FA on | 362.1 | 9.29 | 0.49 GiB |
| 40K, FP16 KV, FA on | 381.7 | 19.01 | 3.41 GiB |
| 40K, FP16 KV, FA off | 341.4 | 13.98 | 2.05 GiB |

The 128K and 40K runs computed the same answer, so the allocation size alone halves decode at this depth; why is open
(a nearly full pool is one candidate). Linux was not measured at 32K depth: its 32K FP16 limit cannot hold the prompt
and the answer. Measuring that (64K q8_0 on Linux) would show whether the slowdown is native-only.

How it was run, from the PC (scripts in `native/`, results in `native/checks/`):

1. The release zip (`ps5lm-app-v0.11.0.zip`, sha256 `5421748f...b42b`, matches GitHub's digest) unpacked and its
   `PPSA99575` folder copied to `/data/homebrew` over etaHEN's FTP (1337); ShadowMountPlus registered it after a
   scan request to its API (`POST :10101/api/v1/scan`). `/data/PS5LM/models` created with mode 777.
2. Started with `lnc.c` (a payload sent to elfldr on 9021 that calls `sceLncUtilLaunchApp` only when no app runs; it
   never kills anything).
3. The model copied to `/data/PS5LM/models` through `ftpsrv.elf` on 2121 (`ps5-native/tools/deploy/`): 858 s, about
   8 MB/s over this network. etaHEN's FTP managed about 5 MB/s.
4. `ps5lm_ctl.py` drives the app through its request files, as PS5LM's `scripts/bench-ubatch.py` does: `load` loads
   with PS5LM's planner; `args` writes `/data/PS5LM/app-args.txt` (llama-server arguments that replace the planner's
   at every start) and restarts the app. Each load took 81-113 s. `app-args.txt` was removed at the end, so the app
   is back on its own plan.
5. `ornith_p8k_native.py` is `ornith_p8k.py` with a `--min-p` option.

PS5LM serves on port 8081 on all addresses with no API key by default.

## The model

- File: `Ornith-1.5-9B-Q5_K_M.gguf` from [AtomicChat/Ornith-1.5-9B-GGUF](https://huggingface.co/AtomicChat/Ornith-1.5-9B-GGUF),
  revision `d44214b125a40e4236807591982e7ef94c3552ae`, 6,467,969,792 bytes, sha256
  `5eeeb520f26656f04960e5d4cfd1a9dbd493fcdfd9d66fa39ebf4dccf6ab88ae` (matches the repo's LFS hash). MIT license.
  On the console: `/data/models/ornith-1.5-9b/`.
- Architecture `qwen35` (Qwen3.5 dense, hybrid): 32 layers, of which 8 are full attention (every fourth) and 24 are
  Gated DeltaNet; hidden size 4,096, FFN 12,288, 16 query heads, 4 KV heads of 256, vocabulary 248,320.
- Weights: Q5_K 4,400 MiB and Q6_K 1,754 MiB. The output head (Q6_K, 796 MiB) is read for every token; the token
  embedding (Q5_K, 667 MiB) stays in host memory.
- The file has no MTP (multi-token prediction) layers, so llama.cpp's `draft-mtp` cannot be used.
- `gguf_info.py FILE` prints all of this.

## Why llama.cpp and not Strata

Strata's engine has no path for dense `qwen35` (it runs Qwen3.8 and Qwen3.6-35B-A3B, `qwen35moe`). The llama.cpp
checkout already on the console (`/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d`, 20 Sep 2026) supports
it. `build_llama.sh` builds it out of tree in `/data/build/ornith`: `llama-vk` (Vulkan, Mesa RADV GFX1013) and
`llama-hip` (ROCm 7.2.4, gfx1013). Both builds together took 10 minutes with the LAN server stopped.

## All measurements

The test is the `q38_quick_check.py` p8k request (the app's system prompt, the archive records and the Snake-game
task, 8,192 prompt tokens with this model's own tokenizer and template, thinking on), 1,000 tokens, temperature 0.6,
top_p 0.95, top_k 40, repeat penalty 1.05, min_p 0.05 (server default). Prompt cache off. Client:
`ornith_p8k.py`; server runner: `run_srv.sh`. Speeds are llama-server's own timings.

**llama-bench, Vulkan** (idle console, 3 repetitions, t/s):

| Flash attention | pp512 | tg128 | pp512 after 8K | tg128 after 8K |
| --- | --- | --- | --- | --- |
| off | 415.1 | 53.70 | 383.9 | 48.55 |
| on | 414.6 | 53.72 | 309.8 | 51.39 |

**The 8K test on llama-server:**

| Setting | Backend | Prefill t/s | Decode t/s | Note |
| --- | --- | --- | --- | --- |
| FA on, 32K, `--samplers top_k;penalties;...` | Vulkan | 369.2-369.7 | 49.05-49.12 | 4 seeds; s7 and s13 answers identical to the default order |
| FA on, 16K, default sampler order | Vulkan | 369.2, 369.3 | 44.01, 44.01 | |
| FA on, 16K, repeat penalty 1.0 | Vulkan | 369.0 | 48.81, 48.79 | Qwen's recommended value for Qwen3.5 |
| FA off, 16K | Vulkan | 396.7, 396.8 | 41.18, 41.15 | faster prefill, slower decode |
| FA on, ubatch 1024 | Vulkan | 365.0 | 44.04 | |
| FA on, ubatch 2048 | Vulkan | 349.1 | 44.08 | |
| FA on, 32K | Vulkan | 366.3 | 43.91 | GPU memory 6,969-6,987 MiB |
| FA on, 64K, KV cache q8_0 | Vulkan | 395.4 | 43.14 | GPU memory 7,148 MiB |
| 128K, KV cache q8_0 or q4_0 | Vulkan | 14 | 0.17 | does not fit: thrashes |
| FA off | ROCm | 190.4 | 29.72 | |
| FA on | ROCm | 164.5 | 39.73 | **wrong output** ("The?????...") |

**Self-speculation from n-grams** (Vulkan, FA on, 16K, default sampler order; control 44.01 t/s). None helps on
this test: the drafts are rarely right in new code and reasoning.

| `--spec-type` | Decode s7 / s13 | Drafts accepted |
| --- | --- | --- |
| ngram-mod | 43.22 / 40.91 | 0 of 64 / 49 of 315 |
| ngram-simple | 42.41 / 42.86 | 15 of 162 / 14 of 144 |
| ngram-map-k | 43.88 / 43.66 | 12 of 48 / 18 of 96 |
| ngram-cache | 23.94 / 25.89 | 83 of 1,088 / 44 of 869 |

`--spec-draft-n-max 8` gave about the same numbers as the defaults (ngram-mod 43.20 / 41.35, ngram-simple 42.67 / 42.97).

## Why the default sampler order costs 10%

llama.cpp runs the repeat penalty before top-k by default. The penalty step looks up every candidate token in a hash
map (`llama_sampler_penalties_apply` in `src/llama-sampler.cpp`), so with this model's 248,320-token vocabulary it
costs about 2.3 ms of each 22.7 ms token on the PS5's CPU. Running top-k first leaves 40 candidates. Either fix
gives 48.8-49.1 t/s: `--samplers "top_k;penalties;dry;top_n_sigma;typ_p;top_p;min_p;xtc;temperature"` (keeps the
penalty; the outputs only differ if a penalised token would have dropped out of the top 40), or repeat penalty 1.0.

## Limits on this console

- The GPU can map at most **7,218 MiB** of system memory (`/sys/module/ttm/parameters/pages_limit` = 1,847,858
  pages, the kernel's default of half the RAM). Not changed.
- The model with a 32K context (FP16 KV cache) uses 6,969-6,993 MiB; 64K needs the q8_0 KV cache (7,148 MiB). **128K
  does not fit** with any KV cache type: the run thrashes (prefill 14 t/s, decode 0.17 t/s).
- Only one model fits at a time: stop the Strata LAN server before starting this one.

## Running it

```sh
# on the console; stop the Strata server first (cd /data/build/q38-iq3s-rebuild-20261110 && python3 q38_serve_v2.py stop)
LD_LIBRARY_PATH=/home/ps5/compat /data/build/ornith/llama-vk/bin/llama-server \
  -m /data/models/ornith-1.5-9b/Ornith-1.5-9B-Q5_K_M.gguf -ngl 99 -fa on -c 32768 -np 1 --cache-ram 0 \
  --samplers "top_k;penalties;dry;top_n_sigma;typ_p;top_p;min_p;xtc;temperature" --host 127.0.0.1 --port 8090
```

For the LAN, use `--host 0.0.0.0` with `--api-key-file`. The ROCm build only starts with the Strata engine's
environment, given to that one command and never to the whole shell (plain C programs crash with this preload):
`env LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib LD_PRELOAD=/opt/rocm/lib/librocroller.so.1 HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1`.
Without the preload it segfaults inside `librocroller.so.1` while loading. No GPU faults appeared in the kernel log.

## What could make it faster (not measured)

| Option | Expected | What it needs |
| --- | --- | --- |
| A small draft model with the same vocabulary (for example a Qwen3.5-0.8B GGUF) | the main lever for decode; depends on how often drafts match this fine-tune | a download (about 0.5 GB), and a 16K context to leave room in the 7,218 MiB |
| `AD-Q5_K-Q4_K` from the same repo (5.93 GB; the model card gives it a lower KL divergence than Q5_K_M: 0.0255 vs 0.0299) | about +8% decode (9% fewer bytes per token) | a download; the user chose Q5_K_M |
| A Strata engine path for dense `qwen35` on HIP | Strata's kernels read at ~410 GB/s here against Vulkan's ~300 GB/s | a large engine job |

## Files

`hf_get.py` (download with sha256 check), `build_llama.sh`, `gguf_info.py`, `ornith_p8k.py`, `run_srv.sh`,
`bench1.sh` (llama-bench), `bench2.sh` (both backends), `bench34.sh` = `bench4.sh` (sampling, context) +
`bench3.sh` (n-grams), `bench5.sh` (ROCm). Logs and per-run JSON are on the console in `/data/build/ornith`
(`checks/`, `srv-*.log`, `bench*.log`). Native PS5 OS: `native/` (`ps5ftp.py`, `ps5lm_ctl.py`, `lnc.c`,
`ornith_p8k_native.py`) and its per-run JSON in `native/checks/`.
