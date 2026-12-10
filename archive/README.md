# Strata on the PS5

> **Archive (November 2026).** This folder is the earlier Qwen3.8 Flash-Next stack, kept as it was: the guide in
> `docs/`, the engine variants in `console/` and `engine/`, the native PS5 app in `native/`, other models in
> `other-models/` and the Linux 7.2.3 kit in `linux/`. It is not maintained. The current setup (Qwen4-35B-A3B,
> Linux 7.3.3) is described in the [main README](../README.md). Paths below are relative to this `archive/` folder.

Large language models served from a PlayStation 5 running Linux. The engine is a gfx1013 (PS5 GPU) build of
[Strata](https://github.com/Niko1221/Strata). The 47 GB to 50 GB expert files of Qwen3.8 Flash-Next stream from the
PS5's M.2 SSD. The console has only about 14 GB of usable memory.

> **Work in progress, lab setup.** This is not a product and not affiliated with Sony or AMD. It contains no
> jailbreak, no firmware, no keys and no model weights. You need a PS5 that already boots Linux.

## What it does today

Measured on one PS5 (36 CUs, 14.4 GiB visible to Linux, 1 TB DRAM-less M.2). Thinking on, 128K context, 8K-token
prompt, 1,000 output tokens, mean of four seeds. Every routed expert is computed: no expert skipping ("exact mode").

| Model | Decode | Thinking | Code answer | Prefill (8K prompt) | Engine / config |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.8 Flash-Next **IQ2_XS** | **34.2 t/s** | 28.1 t/s | **35.1 t/s** | 366 t/s | `r41` / `xI5s4.json` |
| Qwen3.8 Flash-Next **IQ3_S** | **19.4 t/s** | 17.3 t/s | 19.7 t/s | 381 t/s | `r39` / `xXm.json` |

Measured on 13 Nov 2026. Details and older numbers are in [docs/12-results.md](docs/12-results.md).

## Start here

You start from a PS5 that already boots Ubuntu from a USB stick (the [ps5-linux](https://github.com/ps5-linux)
image), with SSH access from a PC. Then follow the steps in order:

| Step | Page | Time |
| --- | --- | --- |
| 1 | [What you need](docs/01-hardware.md) | read |
| 2 | [The M.2 SSD as Linux storage, without the PS5 formatting it again](docs/02-m2-ssd.md) | 10 min |
| 3 | [The GPU driver fix (gfx1013 runlist)](docs/03-gpu-driver.md) | 30 min + restart |
| 4 | [ROCm 7.2.4 and a gfx1013 rocBLAS](docs/04-rocm-rocblas.md) | 1 h |
| 5 | [Build the engine (`r39` / `r41`)](docs/05-engine.md) | 30 min |
| 6 | [Download the models and build the packs](docs/06-models.md) | hours (downloads) |
| 7 | [Start the server](docs/07-serve.md) | 1 min |
| 8 | [Measure it](docs/08-benchmark.md) | 5 min |

More:

- [Other models: Qwen3.6-35B-A3B and a 9B model through llama.cpp Vulkan](docs/09-other-models.md)
- [The native PS5 app (no Linux, experimental, 3-4 t/s)](docs/10-native-ps5-app.md)
- [An optional small Linux image](docs/11-minimal-image.md)
- [Troubleshooting](docs/13-troubleshooting.md)
- [What was checked, and what was not](docs/14-what-is-verified.md)

## The three rules that protect your work

1. **Never accept a PS5 OS prompt to format the M.2.** It erases all Linux data on it. This happened twice during
   this project (see [docs/02-m2-ssd.md](docs/02-m2-ssd.md)).
2. **Never unload or reset `amdgpu` on a running system.** After a GPU fault, power the console off and on.
3. **Run one model server at a time.** Two do not fit in 14 GB.

## Folder layout

| Folder | What it holds | Where it goes on the PS5 |
| --- | --- | --- |
| `docs/` | the guide; `docs/background/` has the original reports | - |
| `linux/m2/` | `prepare-m2.sh`: M.2 layout, fstab | run once |
| `linux/driver/` | the gfx1013 `amdgpu` patches and the build/install scripts | `/data/build/ps5-driver/` |
| `linux/rocm/` | apt source, pin, rocBLAS check | `/etc/apt/...` |
| `linux/image/` | build kit for an optional small Ubuntu image | your PC |
| `engine/reconstruct-base/` | everything needed to rebuild the base engine from Strata `ffa80d7` | `/data/build/engine-reconstruct` |
| `engine/tools/` | `check_patch_chain.py`: checks the patch list on a PC | your PC |
| `console/` | the engine variant builder and its 54 patches, configs, server and benchmark scripts; `console/15-upstream/` holds 16 newer patches (variant `r42`), not yet built or measured | `/data/build/q38-iq3s-rebuild-20261110` |
| `native/` | the native PS5 app (homebrew, Vulkan) | your PC, inside a Strata checkout as `ps5-native/` |
| `other-models/` | Qwen3.6 and Ornith 9B scripts | see [docs/09](docs/09-other-models.md) |
| `../tools/` | `check-publish.sh`: scans the repository for addresses, paths and large files | your PC |

The scripts keep the absolute paths the console used (`/data/...`, `/home/ps5/...`). Use the user name `ps5` and the
folders shown above, and the scripts work unchanged.

## Credits and licenses

Strata is by Niko1221 and the Strata contributors (MIT). The PS5 Linux kernel and image are from the ps5-linux
project. The gfx1013 rocBLAS comes from boondocklabs' ROCm PR #8838. The runlist driver idea comes from the BC-250
work of GabriWar and akandr. The models are by ISTA-DASLab (Qwen3.8 Flash-Next GSQ-RCO quantizations) and Unsloth
(Qwen3.6). Full list: [THIRD_PARTY.md](../THIRD_PARTY.md).

This repository uses Strata's license unchanged: MIT, copyright Niko1221 and the Strata contributors
([LICENSE](../LICENSE)).
