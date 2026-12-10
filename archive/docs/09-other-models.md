# 9. Other models

## 9.1 Qwen3.6-35B-A3B (Unsloth UD-IQ2_M), Strata

Smaller expert files (9.27 GiB sidecar) and only 3B active parameters, so it is fast. Measured 3-5 Nov 2026 on
engine 0.1.55 with a local 128K patch.

| Setting | Result |
| --- | --- |
| Thinking **off**, mixed prompts, top-4 routing, 7 CPU workers | 56.5 t/s median (58.5 peak) |
| Thinking **on**, a game prompt (6,016 tokens of thinking, 7,712 output tokens) | 17.4 t/s overall, 16.1 thinking, 24.0 code |
| Prefill, 2K / 8K prompt | 132 / 130 t/s |

**Caution: top-4 routing computes 4 of the model's 8 routed experts per token.** It is a speed shortcut that changes
the answers, the kind of shortcut the Qwen3.8 setup above does not use. Remove `STRATA_Q36_TOPK` from the config for
the model's own top-8.

Files: `other-models/qwen36/`. To rebuild the engine, apply `ps5-q36-128k-on-0.2.10.patch` to upstream Strata
`v0.2.10` (6 files: the gfx1013 CMake gate, the HIP intrinsics, two kernels and the Qwen3.6 128K / file-backed-expert
path). The measured engine was 0.1.55 with an earlier form of this patch, so a rebuild reproduces the setup, not
necessarily every number. Build it as in
[docs/background/PS5_GFX1013_PORT.md](background/PS5_GFX1013_PORT.md) §5.4 into `/home/ps5/Strata/build-hip-gfx1013`.
`install-q36-fast.sh` writes the measured config and a start/stop set in `/data/models`. The model, the sidecar and
every setting are described in [background/PS5_QWEN36_IQ2M.md](background/PS5_QWEN36_IQ2M.md) and
`other-models/qwen36/Q36_NEXT_EXPERIMENT.md`.

**Not re-checked since the 10 Nov M.2 loss:** this path was not rebuilt after the drive was formatted.

## 9.2 Ornith-1.5-9B (Q5_K_M), llama.cpp Vulkan

A dense 9B model that fits completely in GPU memory: nothing is read from the SSD while it decodes. This uses
llama.cpp's Vulkan backend, not Strata. Measured 13 Nov 2026, 8K prompt, 1,000 tokens, thinking on, four seeds:

| Where | Prefill | Decode |
| --- | ---: | ---: |
| Linux, llama.cpp Vulkan, 32K context, top-k before the repeat penalty | 369 t/s | 49.1 t/s |
| PS5 OS, [PS5LM](https://github.com/cobanov/PS5LM) v0.11.0 (native app), same settings | 456-460 t/s | 49.2-49.4 t/s |

Scripts and the full write-up: `other-models/ornith-1.5-9b/` (`build_llama.sh`, `run_srv.sh`, `README.md`).

## 9.3 Qwen3.5-9B (Q4_K_M), llama.cpp Vulkan

The first model that ran on this console (1 Nov 2026), with the `TechMakesArt/llama.cpp-bc250` fork (branch
`vulkan-fused-gate-up`, commit `82fac30`): `llama-bench` pp64 341 t/s, tg16 57.5 t/s. See
[background/PS5_GFX1013_PORT.md](background/PS5_GFX1013_PORT.md) §13.
