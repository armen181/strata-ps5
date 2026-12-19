# Third-party work and licenses

This repository is under Strata's MIT license (`LICENSE`). It contains scripts, patches, configuration, documentation
and a few small data files made during this project. Everything below is either downloaded by the steps in `docs/`
from its own source, or (where marked) partly contained here as a patch.

## The current setup

| Component | Use | License | Where |
| --- | --- | --- | --- |
| [Strata](https://github.com/Niko1221/Strata) v0.2.29 by Niko1221 and contributors | engine, server, picture reader, model tools; `qwen4/ps5-qwen4-strata-v0229.patch` modifies it | MIT | patch contained, source downloaded |
| [ps5-linux](https://github.com/ps5-linux) (ps5-linux-patches `da36fbe`, the loader, the Ubuntu image) | Linux on the PS5 | GPL-2.0 (kernel), per package | downloaded / copied from your own boot drive |
| Linux kernel 7.3.3 | `linux/kernel/gfx1013-runlist-flush.patch` changes its `amdgpu` driver; the patched kernel stays GPL-2.0 | GPL-2.0 | patch contained, source downloaded |
| [VivaLaVent/ps5-bazzite-deck](https://github.com/VivaLaVent/ps5-bazzite-deck) at `e6361c1` | `linux/kernel/ps5-tmr-reclaim.patch` adds TMR-aware memory reclaim to the kernel's ps5 platform code (Option B builds, firmware > 7.x, only) | GPL-2.0-only | patch contained |
| Ubuntu 26.04 packages, `linux-firmware` | the SSD system (`linux/ssd-os/packages.txt`) | per package | downloaded |
| [ROCm](https://rocm.docs.amd.com/) 7.2.4 (AMD) | HIP runtime, compilers, rocBLAS, hipBLASLt | AMD's licenses (mostly MIT) | downloaded |
| [boondocklabs/rocm-libraries](https://github.com/boondocklabs/rocm-libraries), branch `gfx1013-cyanskillfish` (ROCm PR #8838) | rocBLAS for gfx1013 | MIT | downloaded |
| BC-250 community: [GabriWar/bc250-rocm-working](https://github.com/GabriWar/bc250-rocm-working), [akandr/bc250-rocm](https://github.com/akandr/bc250-rocm) | the runlist-rebuild idea behind the driver patch | see their repositories | referenced |
| Ubuntu 24.04 `libxml2` 2.9.14, `libicu74` | `~/compat` for ROCm's linker | MIT / ICU | downloaded |

## Models (not included)

| Model | Publisher | Where |
| --- | --- | --- |
| Qwen4-35B-A3B | Qwen (Alibaba) | the base model |
| Qwen4-35B-A3B GSQ-RCO IQ3_XXS GGUF, n-gram table, mmproj (picture tower) | ISTA-DASLab | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| tokenizer files | strata-engine | [strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) |

Each model keeps its publisher's license. Accept it before you download.

## Data files in this repository

- `qwen4/model/profile-strp-perbyte.bin`: the order in which experts start in GPU memory, computed
  (`qwen4/scripts/make-profile.py`) from the expert-usage table in strata-engine's `Qwen4-35B-A3B-Compact.strata` and the
  expert sizes of the IQ3_XXS pack.
- `qwen4/tests/exact/prompts/`: token ids of three test prompts made during this project.
- `archive/`: see below.

## The archive (November 2026)

| Component | Use | License | Where |
| --- | --- | --- | --- |
| Strata at `ffa80d7` and later | `archive/engine/reconstruct-base/` contains modified Strata sources | MIT | contained (modified files) |
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) at `3cf03257` | ggml, linked into that engine | MIT | downloaded |
| Linux kernel 7.2.3 | `archive/linux/driver/*.patch` | GPL-2.0 | patches contained |
| [ps5-payload-sdk](https://github.com/ps5-payload-dev/sdk) v0.42 | toolchain of the native app | see its repository | downloaded by `archive/native/tools/setup_sdk.py` |
| [ftpsrv](https://github.com/ps5-payload-dev/ftpsrv) | file transfer to the console (native app) | see its repository | not included |
| [PS5_Mesa](https://github.com/mihawk-99/PS5_Mesa) (RADV for the PS5 OS) | Vulkan driver of the native app | MIT (Mesa) | downloaded by `archive/native/tools/setup_radv.py` |
| [PS5LM](https://github.com/cobanov/PS5LM) | native llama.cpp app used for a comparison | see its repository | referenced |
| KytyPS5 / KytyPlus | function names for an I/O probe in `archive/native/` (facts only, no code copied) | GPL | referenced |
| Qwen3.8 Flash-Next GSQ-RCO IQ3_S, IQ2_XS (ISTA-DASLab); Qwen3.6-35B-A3B UD-IQ2_M (Unsloth); Ornith-1.5-9B Q5_K_M (AtomicChat) | the models of the archive | their publishers' | not included |

`archive/console/draft_vocab_en32.bin` is a list of 33,088 token ids of the Qwen3.8 tokenizer (a drafter's shortlist),
and `archive/console/n12-exact/mtp_keep_mix256.txt` and `archive/console/n12-exact/profiles/` are expert-use counts,
all made during this project.

## Trademarks

PlayStation and PS5 are trademarks of Sony Interactive Entertainment. This project is not affiliated with or endorsed
by Sony Interactive Entertainment, AMD, Alibaba (Qwen), ISTA, strata-engine or Unsloth.
