# Strata on PS5 — Analysis and Validation Report

Date: 2026-11-01
PS5 Linux: Ubuntu 26.04.1, kernel 7.2.3, GNOME/Wayland
Strata: v0.2.9, engine 0.1.55 (GitHub `Niko1221/Strata`)

## 1. Executive summary

**Strata cannot run its supported models on this PS5 as-is, and making it work is not a
small customization.** There are three independent blockers:

1. **Model memory.** Strata's smallest supported model needs ~32 GB of RAM; the PS5 has
   ~14 GB usable. The flagship Qwen3.8-Flash-Next needs 37.6–55 GB. DeepSeek needs
   46–64 GB RAM and 239–274 GB of disk.
2. **GPU backend.** Strata's AMD engine is HIP/ROCm for gfx1030/gfx1031 (RDNA2) and newer.
   The PS5 GPU is **gfx1013 (BC-250/PS5, "Cyan Skillfish")**, which is not supported by
   Strata or by ROCm's userspace libraries. rocBLAS has no gfx1013 kernels.
3. **No Vulkan LLM backend.** Mesa RADV Vulkan works on the PS5, but Strata's language
   engine has CUDA, HIP, SYCL (Intel) and Metal backends only. Vulkan in Strata is used
   for the image encoder, not for LLM inference.

The PS5 *can* run small LLMs today through **llama.cpp's Vulkan backend** on RADV.
That is the practical validation path and the recommended first milestone.

## 2. What Strata is

Strata is a C++ inference engine plus a Python server and desktop/terminal apps.

| Part | Role |
|---|---|
| `src/`, `include/` | C++ engine: MoE expert cache, KV cache, MTP speculative decoding, CPU expert pool, CUDA/HIP/SYCL/Metal kernels |
| `serve/` | Python OpenAI/Anthropic-compatible API server |
| `strata_cli/`, `strata_control/` | Terminal launcher, model setup, monitoring |
| `apps/desktop`, `apps/host` | Tauri desktop app and Node/web UI |

Model families:

- **Qwen3.8-Flash-Next** (24,576 experts): Q2_0 needs ~37.6 GB RAM+VRAM; IQ3_S ~54.8 GB;
  Coder ~29.6 GB shard 1; Gyro-S ~27.6 GB; Unsloth 4–8 bit 72–136 GB.
- **Qwen3.6-35B-A3B** (35B total, 3B active): 32–52 GB RAM.
- **DeepSeek V4.1-Flash**: 46–64 GB RAM, 239–274 GB disk, 12 GB+ VRAM.

Strata's design assumes the **experts live in system RAM** and the GPU holds attention,
mixers, KV cache and a hot expert cache. Low-RAM mode maps experts from SSD, but the
documented floor is ~32 GB RAM with a 12–24 GB GPU. A 14 GB APU is below that floor.

## 3. What the PS5 actually provides

| Item | Value |
|---|---|
| APU | AMD Custom Zen 2 "Oberon" |
| CPU | 8 cores / 16 threads, AVX2, FMA, F16C, SHA-NI; **no AVX-512** |
| GPU | **GFX1013 / BC-250 / PS5**, 36 CUs (2 SE × 2 SH × 10 CU), RDNA1.5-class hybrid |
| GPU driver | `amdgpu` 3.64.0, KFD device `1002:13fc`, `/dev/kfd` present |
| Kernel compute support | `CONFIG_HSA_AMD=y`, `CONFIG_HSA_AMD_SVM=y`, `CONFIG_HMM_MIRROR=y`, `CONFIG_DEVICE_PRIVATE=y`, `CONFIG_DRM_AMDGPU_USERPTR=y` |
| System RAM | 14 GiB visible (16 GiB GDDR6 shared), 7 GiB zram swap |
| VRAM carve-out | `vram.txt` = `0x20000000` (512 MiB), dynamic allocation |
| Vulkan | Mesa RADV 26.0.8, Vulkan 1.4.335, device `AMD Custom Zen 2 (Oberon) (RADV GFX1013)` |
| Vulkan memory | Heap 0: 2.52 GiB, Heap 1: 5.03 GiB device-local (≈7.55 GiB total) |
| OpenCL | **0 platforms** (no ICD) |
| ROCm/HIP | **not installed**; no `/opt/rocm`, `rocminfo`, `hipcc`, `hipBLAS`, `rocBLAS` |
| Storage | 28.4 GB ext4 root, 23 GB free (USB); 256 GB M.2 not installed |
| Build tools | `g++`, `git` present; `cmake`, `ninja`, `glslc`, Vulkan headers missing |

The GPU is not a standard RDNA2 `gfx1030`. It is the same `gfx1013` family used by the
AMD BC-250 mining board. Mesa RADV supports it well; ROCm does not officially support it.

## 4. Validation results

### 4.1 Vulkan — works

`vulkaninfo --summary`:

```
GPU0: AMD Custom Zen 2 (Oberon) (RADV GFX1013)
      apiVersion 1.4.335, driverName radv, Mesa 26.0.8
      deviceType INTEGRATED_GPU
```

Memory heaps:

```
heap 0: 2.52 GiB
heap 1: 5.03 GiB (DEVICE_LOCAL)
```

This is enough for a 3B–7B 4-bit LLM with a modest context. Vulkan compute is the
only working GPU compute path found on this PS5.

### 4.2 OpenCL — unavailable

`clinfo` reports **0 platforms**. No Mesa Rusticl or other ICD is installed.
OpenCL is not a usable path without installing and validating Rusticl.

### 4.3 ROCm/HIP — unsupported as shipped

- No ROCm/HIP runtime or libraries on the PS5.
- Strata's AMD backend requires ROCm 7.x, HIP, hipBLAS and (optionally) hipBLASLt.
- ROCm/TheRock tracks `gfx1010`, `gfx1011`, `gfx1012`, `gfx103X`, `gfx11XX`, `gfx12XX`;
  **gfx1013 is absent**.
- rocBLAS/Tensile has no precompiled gfx1013 kernels. Community reports show ROCm on
  BC-250/gfx1013 is possible only with kernel/firmware patches and a native rocBLAS
  build; it is experimental and can freeze the GPU (`ROCm/ROCm#6313`).
- `HSA_OVERRIDE_GFX_VERSION=10.3.0` is not safe: gfx1013 is not gfx1030 and silent
  compute errors are possible.

### 4.4 CPU — usable but model memory is the limit

16 Zen 2 threads with AVX2 are fine for llama.cpp CPU inference on a 3B–7B quantized
model. Strata's engine, however, is GPU-backend based; its CPU path is for expert rows,
not a standalone LLM runtime.

## 5. Why Strata is blocked

| Requirement | Strata | PS5 | Result |
|---|---|---|---|
| Smallest model RAM | Qwen3.6-35B-A3B 32–52 GB | 14 GB | **No** |
| Flagship model | Qwen3.8 Q2_0 37.6 GB | 14 GB | **No** |
| Disk for flagship | 66–76 GB model + 28.8 GB PLE table | 23 GB free USB | **No** (M.2 needed) |
| AMD GPU target | gfx1030/gfx1031, gfx11XX, gfx12XX | gfx1013 | **No** |
| AMD runtime | ROCm 7 + hipBLAS/rocBLAS | none; gfx1013 unsupported | **No** |
| Vulkan LLM backend | none (Vulkan only for image encoder) | RADV works | **Missing in Strata** |
| CPU-only LLM build | engine requires CUDA/HIP/SYCL/Metal | AVX2 CPU only | **No supported build** |

The `strata_core` runtime library is built **only** when `STRATA_ENABLE_CUDA` or
`STRATA_ENABLE_HIP` is on. The SYCL and Metal builds are separate backends. There is no
`STRATA_ENABLE_CPU` LLM target, and the supported model catalog assumes 32 GB+ RAM.

## 6. What customizing Strata would actually require

### Option A — HIP/gfx1013 port (highest risk)

1. Get a working ROCm 7.x runtime for gfx1013 on the PS5 kernel (community BC-250
   patches, SDMA firmware substitution, kernel fixes).
2. Build rocBLAS/Tensile natively for gfx1013 (no precompiled kernels).
3. Add `gfx1013` to Strata's HIP architecture list and kernel compile guards.
4. Validate every kernel group (GEMM, attention, MoE, router, KV, quantized dots)
   against CPU references and check for silent ISA differences.
5. Then face the model-memory problem: even a working GPU backend does not make a
   37 GB model fit in 14 GB RAM.

This is a multi-month research project with a real risk of GPU hangs/data corruption.
The BC-250 community has partial ROCm results but no stable, documented general path.

### Option B — Vulkan backend (largest code change)

Strata's LLM kernels are CUDA/HIP C++ with custom MoE/quantization paths. A Vulkan port
would need compute shaders or a Vulkan compute framework for GEMM, attention, MoE,
routing, KV cache and quantization, plus a new memory planner. This is effectively a
new engine backend, not a patch.

### Option C — CPU-only small-model fork

Add a CPU execution path and a small dense model family. That is also a new engine
path, and it abandons Strata's expert-offload design. llama.cpp already does this well.

## 7. Recommended path

**Do not start with Strata.** Start with the working GPU path, then decide whether a
Strata port is worth it.

### Phase 1 — Prove LLM inference on the PS5 (recommended now)

1. Install build dependencies: `cmake`, `ninja-build`, `glslc`, `libvulkan-dev`,
   `pkg-config`.
2. Build llama.cpp with `-DGGML_VULKAN=ON` on the PS5.
3. Run a 3B Q4 model first (fits the 5 GiB device-local heap), then try a 7B Q4.
4. Measure prompt processing and decode tokens/s, temperatures and stability.
5. Optionally install the 256 GB M.2 and move the Linux root to it before downloading
   multiple models; 23 GB USB free is enough for one 3B/7B model only.

Expected: a working local LLM chat on the PS5 GPU via RADV/Vulkan, with no ROCm.

### Phase 2 — Decide on Strata

Only after Phase 1:

- If small-model Vulkan performance is good, the useful customization is a **Vulkan
  compute backend for Strata** (large) or a **new small-model engine**.
- If you insist on Strata's exact models, the first research spike is **ROCm/gfx1013
  bring-up** on the PS5 kernel, before touching Strata. If `rocminfo`, `hipInfo` and a
  rocBLAS gfx1013 GEMM cannot pass reliably, the Strata HIP port is dead.
- The model-memory gap remains even then; a 256 GB M.2 and SSD expert streaming would
  be mandatory, and 14 GB RAM is below Strata's documented low-RAM floor.

## 8. Ecosystem check: existing gfx1013 support

### Strata forks

**No Strata fork supports gfx1013.** Checked on 2026-11-01:

- GitHub issue/PR search in `Niko1221/Strata`: **0 results** for `gfx1013`, `BC-250`, or `PS5`.
- Candidate forks `softwarewrighter/Strata-fork`, `bodhi37/strata`, and `Cudila/Strata`
  still list only `gfx1012` / `gfx1030` / `gfx1031` / `gfx11XX` / `gfx12XX`.
- GitHub-wide repository/code search found no Strata fork with gfx1013 support.

### The missing ROCm piece is in an open PR

`ROCm/rocm-libraries` PR **#8838**, "Add gfx1013 cyan skillfish support to rocBLAS and
Tensile" (opened 2026-06-26, still open):

- Adds gfx1013 to rocBLAS/Tensile target lists, processor enums, lazy-loading, and
  architecture metadata.
- Tested by the author on a BC-250 with ROCm 7.2.4: gfx1013 detected, `rocblas-bench`
  completed a `gemm_batched_ex` case at 371 GFLOP/s.
- Branch: `boondocklabs/rocm-libraries`, branch `gfx1013-cyanskillfish`.
- Not merged, but it is the first credible route to a native gfx1013 rocBLAS.

This makes a HIP spike more plausible than before, but it is still a from-source
ROCm build plus kernel/firmware work, and it does not solve the 14 GB model-memory gap.

### Existing gfx1013 LLM projects (no Strata)

| Project | What it is | Measured on PS5/BC-250 |
|---|---|---|
| **`cobanov/PS5LM`** | Native PS5 homebrew app; llama.cpp Vulkan; OpenAI/Anthropic API; 11.4 GB shared memory budget | Qwen 3.5 9B Q4: **55 tok/s**; Qwen 3.8 27B UD-Q2: **~20 tok/s** at 64K; 0.8B: **207 tok/s** |
| **`quatrixone/ProsperoAI`** | Native PS5 Vulkan app; text, image, audio, speech; HTTP API | Mistral 7B Q4: **72.5 tok/s**; Qwen 3.8 9B Q4: **53.1 tok/s** |
| **`TechMakesArt/llama.cpp-bc250`** | Linux llama.cpp Vulkan fork optimized for gfx1013 | Qwen 3.5 9B Q4: **55 tok/s** decode, **~306 tok/s** prefill on BC-250 |
| `mpereiraesaa/ps5-vulkan` | Native PS5 Vulkan SDK, not Linux userspace | experimental |

`PS5LM` and `ProsperoAI` are native PS5 apps (require a jailbroken PS5 OS, not PS5
Linux). `llama.cpp-bc250` is a Linux binary and can run inside the PS5 Linux install
you already have.

## 9. HIP/gfx1013 spike results (2026-11-01)

**The backend spike succeeded.**

- Installed ROCm 7.2.4 userland + HIP compiler on the PS5 (7.6 GB), without replacing
  the PS5 kernel driver or firmware.
- Built **rocBLAS 5.8.0 / Tensile natively for gfx1013** from ROCm PR #8838
  (`boondocklabs/rocm-libraries`, branch `gfx1013-cyanskillfish`).
- 128×128 and 512×512 SGEMMs returned correct results on the PS5 GPU; no GPU errors
  in `dmesg`.
- Patched Strata:
  - added `gfx1013` to `cmake/hip_backend.cmake`;
  - added `__gfx1013__` to the RDNA1 SDWA dot path in
    `include/strata/hip_compat/intrinsics.hpp`;
  - configured with `-DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1013` against
    the new rocBLAS.
- The full engine built successfully (131/131 targets), and:
  ```
  strata-device --list-devices
    device 0: AMD Custom Zen 2 (Oberon)
      arch gfx1013, 7.0 GiB, wave32
  strata --version
    strata 0.1.55
  ```

**Remaining blocker: model memory, not the backend.**

- `src/qwen35` is the Qwen3.6-35B-A3B path. It supports Q4_K/Q6_K/Q8_0 expert formats;
  the smallest real pack is ~20 GB and the documented RAM requirement is 32–52 GB.
- The Qwen3.8-Flash-Next path starts at ~37.6 GB RAM+VRAM; DeepSeek needs 46–64 GB
  RAM and 239–274 GB of disk.
- The PS5 has **14 GB RAM** and **11 GB free storage** (the 256 GB M.2 is not installed).
- Therefore no supported Strata model can be loaded, even though the HIP/rocBLAS
  backend now works.

Possible next steps:

1. **Use llama.cpp Vulkan / PS5LM** for actual inference on this hardware (a 9B Q4 model
   runs at ~55 tok/s); keep the Strata gfx1013 port as a research result.
2. Install the 256 GB M.2, then attempt a **custom Q2/Q3 quantization of
   Qwen3.6-35B-A3B** and add that format to `src/qwen35` (quality and support risk;
   still needs the 14 GB RAM to hold weights plus KV/workspace).
3. Fork Strata to add a **small dense model path** (e.g. Qwen3.5 9B); this is a new
   engine front-end, not a backend change.

## 10. Bottom line

- **HIP/gfx1013 backend port: done and validated at the GEMM + device + engine-build
  level.**
- **Strata's own models: still cannot run on a 14 GB PS5**; the smallest supported
  model needs ~20 GB of weights and ~32 GB of RAM.
- For actual local inference on this PS5, **llama.cpp Vulkan (or PS5LM) remains the
  practical path**. The Strata gfx1013 port is now a working base for a smaller-model
  fork if that is still the goal.
