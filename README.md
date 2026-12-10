# Strata on the PS5: Qwen4-35B-A3B with a 256K context

A 35-billion-parameter mixture-of-experts model (Qwen4-35B-A3B, about 3 billion active per token) served from a
PlayStation 5 running Linux, with a 256K-token context window and picture input. The engine is
[Strata](https://github.com/Niko1221/Strata) v0.2.29 with a patch for the PS5's GPU (gfx1013). The model's experts do
not fit in the console's 14 GB of RAM: they live in three tiers (GPU memory, page-locked RAM, the internal M.2 SSD) and
move between them while the model runs.

> **Lab setup, not a product.** Not affiliated with Sony, AMD, Alibaba (Qwen) or ISTA. This repository contains no
> jailbreak, no PS5 firmware, no keys and no model weights. You need a PS5 that already boots Linux with the
> [ps5-linux](https://github.com/ps5-linux) project.

## What it does

Measured on one PS5 (standard model, 36 GPU compute units, 14.4 GiB RAM visible to Linux, 1 TB M.2), 10 Dec 2026:

| | Result |
| --- | --- |
| Model | ISTA-DASLab Qwen4-35B-A3B GSQ-RCO **IQ3_XXS** GGUF, Qwen's MTP draft layer (3 tokens drafted per step) |
| Context | **256K tokens** (262,144); K/V cache **int8**, grown in steps as the conversation grows |
| Answer speed (server, warm) | code **~75 tok/s**, prose **~60 tok/s**, math **~67 tok/s** |
| Prompt reading | ~600-640 tok/s for an 8K prompt; **~515 tok/s for a 250K prompt** (needle found) |
| Pictures | on demand: the GPU picture reader starts with the first picture (~8 s), then 4-8 s per picture answer |
| Free RAM | lowest 1.2 GiB during a 250K-token prompt; the OS itself uses ~600 MiB |
| API | OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) compatible, web chat UI on port 8095 |

Quality: since 9 Dec 2026 every speed change was accepted only if the model's output stayed **bit-identical**
(greedy reference hashes, and 60,842 teacher-forced positions compared logit by logit). Some earlier changes (the
prompt GEMM, grouped expert products, the 3-token draft window) change rounding, which flips near-tie tokens; the lab
notes record each one. The K/V cache format is the main quality choice: int8 against an fp16 cache gives top-1
agreement 0.852 and KL 0.272 (two fp16 runs that differ only in rounding: 0.858 and 0.257; the older q4_0 cache:
0.824 and 0.360). Details: [docs/09-how-it-works.md](docs/09-how-it-works.md).

## Start here

You start with a PS5 that boots the ps5-linux Ubuntu image from a USB drive, an M.2 SSD in the PS5's expansion slot,
a USB SSD of 32 GB or more for the new system (64 GB here), and a Linux PC with Docker on the same network.

| Step | Page | Where | Time |
| --- | --- | --- | --- |
| 1 | [What you need, and the plan](docs/01-what-you-need.md) | - | read |
| 2 | [The M.2 SSD as Linux storage (`/data`)](docs/02-m2-ssd.md) | PS5 | 10 min |
| 3 | [Build the kernel and the minimal Linux on the USB SSD](docs/03-linux-ssd.md) | PC, then PS5 | 1 h |
| 4 | [ROCm libraries and the gfx1013 rocBLAS](docs/04-rocm.md) | PS5 | 1 h |
| 5 | [Build the engine and the picture reader](docs/05-engine.md) | PS5 | 30 min |
| 6 | [Download and prepare the model](docs/06-model.md) | PS5 | 1-3 h (downloads) |
| 7 | [Start the server, as a service at boot](docs/07-service.md) | PS5 | 5 min |
| 8 | [Check speed, long context, pictures and exact output](docs/08-tests.md) | PS5 | 30 min |

More: [how it works and what was tried](docs/09-how-it-works.md), [troubleshooting](docs/10-troubleshooting.md).

## Rules that protect your work

1. **Never accept a PS5 OS prompt to format the M.2.** It erases everything Linux keeps on it.
2. **Never unload or reset `amdgpu` on a running system.** After a GPU fault, power the console off and on.
3. **One model server at a time.** Stop the service (`sudo systemctl stop qwen4`) before running the engine by hand.
4. `--lan-open` means **no API key**: anyone on your network can use the model. Use `--lan` for a key
   ([docs/07](docs/07-service.md)).

## Folder layout

| Folder | What it holds |
| --- | --- |
| `docs/` | the guide (steps 1-8) and the background pages |
| `linux/kernel/` | Linux 7.3.3 for the PS5: download, check, patch, build (Docker), install |
| `linux/ssd-os/` | the minimal Ubuntu 26.04 for the USB SSD: package list, settings, `build-ssd.sh` |
| `linux/m2/` | `prepare-m2.sh`: the M.2 layout the PS5 OS leaves alone |
| `linux/rocm/` | the ROCm apt source and pin, a rocBLAS check program |
| `qwen4/ps5-qwen4-strata-v0229.patch` | all engine and server changes, for `git apply` on Strata v0.2.29 |
| `qwen4/config/` | `q4-default.json`: the server configuration (engine, switches, picture reader) |
| `qwen4/scripts/` | `q4serve.sh` (start/stop), the picture reader wrapper, build and model scripts |
| `qwen4/tests/` | speed benchmark, 250K needle test, picture tests, exact-output proof, quality proof |
| `qwen4/notes/` | the lab notes of how the setup was reached, with all measurements |
| `archive/` | the earlier Qwen3.8 Flash-Next stack, the native PS5 app and other models (November 2026, not maintained) |
| `tools/check-publish.sh` | scans the repository for addresses, keys and large files before a push |

The scripts use the console paths of this setup: user `ps5`, models in `/data/models`, builds in `/data/build/q4`.
Keep those and the scripts work unchanged.

## Credits and licenses

Strata is by Niko1221 and the Strata contributors (MIT). Linux on the PS5 is the ps5-linux project's work. The model
is Qwen4-35B-A3B by Qwen (Alibaba); the GSQ-RCO quantization is by ISTA-DASLab. The gfx1013 rocBLAS comes from
boondocklabs' ROCm PR #8838; the runlist idea from the BC-250 work of GabriWar and akandr. Full list:
[THIRD_PARTY.md](THIRD_PARTY.md). This repository uses Strata's license unchanged: MIT ([LICENSE](LICENSE)).
