# Strata on the PS5: Qwen4-35B-A3B with a 256K context

A 35-billion-parameter mixture-of-experts model (Qwen4-35B-A3B, about 3 billion active per token) served from a
PlayStation 5 running Linux, with a 256K-token context window and picture input. The engine is
[Strata](https://github.com/Niko1221/Strata) v0.2.29 with a patch for the PS5's GPU (gfx1013). The model's experts do
not fit in the console's 14 GB of RAM: they live in three tiers (GPU memory, page-locked RAM, the internal M.2 SSD) and
move between them while the model runs.

> **Lab setup, not a product.** Not affiliated with Sony, AMD, Alibaba (Qwen) or ISTA. This repository contains no
> jailbreak, no PS5 firmware, no keys and no model weights. You need a PS5 that already boots Linux with the
> [ps5-linux](https://github.com/ps5-linux) project.

## Updates

**17 Dec 2026, second update** ([how to get it](docs/05-engine.md#54-update-an-older-build), no rebuild if you already have
the first one):

- **Three model sizes to choose from** ([below](#choose-a-model-size)). IQ3_XXS stays the default.
- **The full-precision n-gram table** (BF16, 41 GB) is the new default download. It is as fast as the 21.8 GB one, which stays
  available.
- **Fixed: the picture reader kept its RAM as long as requests followed each other without a pause.** A picture,
  some long chats and then a 250K-token prompt left only 251 MiB free. Now the reader stops before a long prompt: 927 MiB in the
  same order.
- **Fixed: the SSD build stopped with "has no ps5_autoloader/"** ([issue #1](https://github.com/armen181/strata-ps5/issues/1)).
  The ps5-linux image has no such folder, and it is not needed. [Step 3.2](docs/03-linux-ssd.md#32-the-ps5-boot-files) now explains it.
- **Corrected advice:** this guide told people who could not rebuild to set `STRATA_VERIFY_DEVICE_PLAN` to `0`. Do not: the old
  engine had GPU page faults in two of three test runs with it. [Update](docs/05-engine.md#54-update-an-older-build) instead.
- **Tested for crashes:** 2 h 40 min of mixed use over the three models, without one ([how](docs/08-tests.md#mixed-use-does-it-stay-up)).

**17 Dec 2026: please rebuild the engine** ([how](docs/05-engine.md#54-update-an-older-build), about 25 minutes).

Fixed:

- **The engine stopped during normal chats** ("no progress for 60 s", then `SIGABRT`,
  [issue #2](https://github.com/armen181/strata-ps5/issues/2)): a deadlock in the code that grows the read-buffer pool.
- **Slightly wrong results now and then**, mostly after long prompts: the GPU sometimes used the n-gram data of the previous
  words. Of 29 identical 8.7K-token requests to the old engine, 9 gave results that were not bit-identical (small
  differences that can change a word now and then); with the new one 0 of 29.
- **Pictures in a long conversation could end the service**: here it once ran out of RAM that way. The server now checks the
  RAM first. We could not make the old version fail a second time, so this is a protection, not a proven cure.

Faster prompt reading, with bit-identical results (text prompts):

| Prompt | Before | Now |
| --- | --- | --- |
| 8K tokens | 581 tok/s | **674 tok/s** |
| 35K tokens | 629 tok/s | **762 tok/s** |
| 144K tokens | 575 tok/s | **765 tok/s** |

Causes and details: [Problems found and fixed](docs/09-how-it-works.md#problems-found-and-fixed).

## What it does

Measured on one PS5 (standard model, 36 GPU compute units, 14.4 GiB RAM visible to Linux, 1 TB M.2), 10 Dec 2026:

| | Result |
| --- | --- |
| Model | ISTA-DASLab Qwen4-35B-A3B GSQ-RCO **IQ3_XXS** GGUF, Qwen's MTP draft layer (3 tokens drafted per step) |
| Context | **256K tokens** (262,144); K/V cache **int8**, grown in steps as the conversation grows |
| Answer speed (server, warm) | code **~75 tok/s**, prose **~60 tok/s**, math **~67 tok/s** |
| Prompt reading (17 Dec 2026) | ~670 tok/s for an 8K prompt, ~760 for 35K to 144K, **~735 tok/s for a 250K prompt** (needle found) |
| Pictures | on demand: the GPU picture reader starts with the first picture (~8 s), then 4-8 s per picture answer (9-16 s in conversations of about 100K tokens and more) |
| Free RAM | lowest 1.2 GiB during a 250K-token prompt, ~600 MiB in mixed use with pictures and long chats; the OS itself uses ~600 MiB |
| API | OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) compatible, web chat UI on port 8095 |

Quality: since 9 Dec 2026 every speed change was accepted only if the model's output stayed **bit-identical**
(greedy reference hashes, and 60,842 teacher-forced positions compared logit by logit). One of them still had a timing
bug that these checks missed (fixed on 17 Dec, see above), so the same request is now also checked many times in a row.
That check also shows a small difference between repeated requests of about 110K tokens, in the old and the new engine
alike; its cause is not found yet ([docs/08](docs/08-tests.md#the-same-request-again-and-again)).
Some earlier changes (the prompt GEMM, grouped expert products, the 3-token draft window) change rounding, which flips
near-tie tokens; the lab notes record each one. The K/V cache format is the main quality choice: int8 against an fp16 cache gives top-1
agreement 0.852 and KL 0.272 (two fp16 runs that differ only in rounding: 0.858 and 0.257; the older q4_0 cache:
0.824 and 0.360). Details: [docs/09-how-it-works.md](docs/09-how-it-works.md).

## Choose a model size

The same model in three sizes, each with its own configuration, all with the 256K context and pictures. Measured on the same
console on 17 Dec 2026:

| | IQ2_S (smallest) | **IQ3_XXS (default)** | Q4_K_S (largest) |
| --- | --- | --- | --- |
| Configuration | `q4-iq2s.json` | `q4-default.json` | `q4-q4ks.json` |
| Download / experts | 13.4 GB / 10.1 GB | 15.5 GB / 12.1 GB | 20.9 GB / 16.9 GB |
| Answer speed: code / prose | 84 / 69 tok/s | **74 / 62 tok/s** | 55 / 51 tok/s |
| Prompt reading: 8K / 35K / 144K | 706 / 767 / 770 tok/s | 683 / 766 / 766 tok/s | 685 / 758 / 760 tok/s |
| 250K-token prompt right after a picture | needle found, 1.3 GiB RAM free | needle found, 1.4 GiB RAM free | needle found, 1.8 GiB RAM free |
| Same 8.7K-token request six times | bit-identical | bit-identical | bit-identical |
| [Mixed-use crash test](docs/08-tests.md#mixed-use-does-it-stay-up) | 31 min, no crash, at least 583 MiB RAM free | 80 min, no crash, at least 599 MiB RAM free | 50 min, no crash, at least 860 MiB RAM free |
| Quality: average of four benchmarks, measured by the model's authors (original model: 79.4) | 76.1 (95.8 %) | 79.4 (99.9 %) | 79.9 (100.6 %) |

Prompts are read equally fast because the calculation is the same. Answers are slower with a larger model because fewer of its
experts fit in the console's RAM and the rest comes from the M.2 for every word (Q4_K_S: about 50 MB per token). The
benchmarks (AIME25, GPQA-Diamond, LiveCodeBench v6, DeepSWE 1.1) are from the
[model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), not from this console; the authors call differences
like the one between IQ3_XXS and Q4_K_S noise. How to install another size: [docs/06](docs/06-model.md#another-model-size).

All three use the same **n-gram table**, which the engine reads from the M.2. The default is the full-precision one (BF16, 41 GB);
`NGRAM=q8 get-model.sh` gets the Q8_0 version (21.8 GB) instead. With 21 answers per setup no model was measurably slower with
the large table (differences up to 1.2 %, less than the measurement error), once the engine's row cache holds half as many of the
larger rows (`--ple-row-cache 524288`, set in all three configurations; the results are bit-identical with either cache size). We
have not measured whether the larger table gives better answers.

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
| `qwen4/config/` | the server configurations (engine, switches, picture reader): `q4-default.json`, and one for each other model size |
| `qwen4/scripts/` | `q4serve.sh` (start/stop), the picture reader wrapper, build and model scripts |
| `qwen4/tests/` | speed benchmark, 250K needle test, mixed-use crash test, picture tests, exact-output proof, quality proof |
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
