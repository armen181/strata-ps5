# 12. Results

All numbers were measured on one PS5 under Linux (36 CUs, 14.4 GiB visible, 1 TB DRAM-less M.2), with the engine and
config named beside them. "Exact" means every routed expert of every token is computed. Speed shortcuts that skip
experts change the answers, and this project stopped using them on 12 Nov 2026.

## Current: exact mode (13 Nov 2026)

8,192-token prompt (`p8k`), 1,000 output tokens, thinking on, 128K context, four seeds on fresh servers.

| Model | Engine / config | Decode | Thinking | Code | Prefill 8K | SSD per token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 Flash-Next IQ2_XS | `r41` / `xI5s4` | **34.21** | 28.13 | **35.05** | 366 | 133 MB |
| Qwen3.8 Flash-Next IQ3_S | `r39` / `xXm` | **19.43** | 17.28 | 19.70 | 381 | 273 MB |

Long prompts take the layer-major prefill path: 64K and 120K prompts on IQ3_S at about 400 t/s. Source:
`console/n12-exact/RESULTS.md` §16-29 and `console/n12-exact/SETUP.md`.

How the IQ3_S exact decode got from 15.6 to 19.4 t/s (each step kept only if the answers stayed the same): read-ahead
of the next layer's predicted experts, a dense memory arena, a larger RAM expert cache, a lossless 12-bit form of the
hyper-connection weights (1,200 → 930 MiB), a lazily copied K/V cache, a drafter that keeps only its 256 most used
experts, and reading the bonus token's first-layer experts during the draft. Each is a patch in
`console/n12-exact/exact_patch.py`.

## Earlier: with expert skipping (7-8 Nov 2026)

These configs computed fewer experts per token: IQ3_S with an entry cap of 16 and tail skip 6, IQ2_XS with an entry
cap of 20 and tail skip 5
([background/QWEN38_IQ2_XS_TUNE1_2026-11-07.md](background/QWEN38_IQ2_XS_TUNE1_2026-11-07.md) §3). That is faster but
changes the answers: the IQ3_S setting measured a teacher-forced KL of 0.36 nats/token against exact, with 75% top-1
agreement (`console/n12-exact/RESULTS.md` §1).

| Model | Decode | Thinking | Code | Prefill 32K | Prompt |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.8 Flash-Next IQ2_XS | 39.7 | 28.9 | 41.7 | 266.4 | 2K code |
| Qwen3.8 Flash-Next IQ3_S | 25.5 | 19.4 | 26.3 | 187.1 | 2K |
| Qwen3.6-35B-A3B (top-4 of 8 experts) | 56.5 thinking off / 17.4 thinking on | 16.1 | 24.0 | 88.8 | mixed / game |

## What did not work

| Idea | Result |
| --- | --- |
| 256K context | starts, but cannot decode: too few expert cache slots are left |
| 204K context | works, slower than 128K |
| `amdgpu.gttsize=13200` to get more GPU memory | the HIP limit stayed at about 7.0 GiB |
| a cheap 64 GB USB SSD as expert storage | 38-90 MB/s |
| a second read-ahead thread, deeper queues, 12+3 read-ahead | slower or no change |
| skipping experts | faster, but changes the answers: dropped |

## Where the time goes now

IQ2_XS: a draft-and-verify window takes 85-97 ms: 47-58 ms waiting for the SSD, about 30 ms of GPU, about 5 ms of
drafting. IQ3_S: about 100 of 135 ms is SSD wait. The SSD reads about 5.3 GB/s during decode, close to what this drive
can do. The next steps (estimates, not measured):

| Step | Expected | Needs |
| --- | --- | --- |
| A copy of `experts.bin` on a fast USB SSD, read beside the M.2 (`mirror-read`, already in `r41`) | IQ2_XS +8-12% | a 1 TB NVMe in a 10 Gb/s enclosure |
| An M.2 with its own DRAM cache | IQ3_S about 15.5 → 20-21 t/s (estimate made at 15.5) | a new drive |
| Faster attention and hyper-connection kernels (they reach about 200-300 of ~410 GB/s) | 3-5% | engine work |
