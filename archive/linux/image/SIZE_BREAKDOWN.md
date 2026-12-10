# Why the first image was 4.4 GB, and what the minimal image changes

The first build was **4,625,163,404 bytes compressed (4.31 GiB)** and
**12.72 GiB used** on a 20 GiB root.  That is not a small OS: most of it was
ROCm payload that the gfx1013 HIP path does not use, plus the full desktop
base that the purge left behind.

## Measured breakdown of the first image

| Part | Size | What it was |
| --- | ---: | --- |
| `/opt/rocm-7.2.4/lib/llvm` | **2.2 GiB** | ROCm's clang/LLVM compiler tree.  The engine is a prebuilt binary; it never uses `clang`. |
| `/opt/rocm-7.2.4/lib/hipblaslt` | **4.5 GiB** | Tensile kernel databases for gfx908/90a/942/950/1100/1101/1102/1150/1151/1200/1201.  **No gfx1013 files.** |
| `/opt/rocm-7.2.4/lib/rocblas` | **665 MiB** | Stock rocBLAS kernel databases.  The working gfx1013 build is the 32 MiB community rocBLAS at `/home/ps5/opt/rocblas-gfx1013`. |
| `/opt/rocm-7.2.4/lib/librocsolver` | **828 MiB** | LAPACK solver library.  `libhipblas.so.3` lists it as `NEEDED`, but the engine imports no `rocsolver_*` symbol. |
| `/opt/rocm-7.2.4/lib/libamd_comgr` | 153 MiB | ROCm code-object manager; kept. |
| `/opt/rocm-7.2.4/lib/librocroller` | 79 MiB | Required by the `LD_PRELOAD` workaround; kept. |
| `/opt/rocm-7.2.4/lib/libamdhip64` | 26 MiB | HIP runtime; kept. |
| `/opt/rocm-7.2.4/lib/libhipblaslt` | 8.4 MiB | The hipBLASLt shared object; kept for the `NEEDED` entry. |
| `/opt/rocm-7.2.4/lib/libhipblas` | 0.9 MiB | hipBLAS shared object; kept. |
| `linux-firmware-*` (non-AMD) | **~640 MiB** | NVIDIA, Intel, Qualcomm, Mellanox, Marvell, MediaTek, Netronome, QLogic, Broadcom and SOF audio firmware.  The PS5 uses the Sony `mts` Ethernet (no firmware), the AMD GPU firmware and the NXP IW620 firmware from the ESP. |
| Mesa / Vulkan | **~290 MiB** | `mesa-vulkan-drivers`, `libllvm21`, `libgl`, `libegl`, `libgbm`, `libvulkan1`.  The Strata engine is HIP-only. |
| Compiler / module build tools | **~200 MiB** | `gcc`, `binutils`, `make`, `libc6-dev`, `libssl-dev`, `libelf-dev`, `bison`, `flex`, `bc`, `dwarves`, `pahole`, etc.  Not needed to run the model. |
| Desktop/base leftovers | **~2 GiB** | GNOME, snapd, LibreOffice, fonts, docs, locales, etc.  The first purge already removed most, but the base libraries remained. |

The 4.4 GB compressed figure was dominated by the two Tensile databases and
LLVM; those files are dense binaries and do not compress much.

## What the minimal image does

- Installs **only the ROCm HIP runtime**: `comgr`, `hip-runtime-amd`,
  `hsa-rocr`, `hipblas`, `hipblaslt`, `rocblas`, `rocsolver`, `rocm-core`,
  `rocm-device-libs`, `rocminfo`, `rocprofiler-register`, `roctracer`.
- **Does not install** `rocm-llvm`, `openmp-extras-runtime`,
  `rocm-language-runtime` or `rocm-hip-runtime` (the metas).  The actual
  runtime libraries do not depend on them.
- Deletes the hipBLASLt Tensile databases (no gfx1013 kernels) and the stock
  rocBLAS databases, then points `/opt/rocm/lib/librocblas.so.5` at the
  community gfx1013 build.
- Purges the unused firmware packages, Mesa/Vulkan and the compiler stack.
- Keeps the PS5 kernel, modules, headers, IW620 firmware, AMD GPU firmware,
  the patched `amdgpu.ko`, NetworkManager/Wi-Fi tools, SSH and the Strata
  Python server.
- Uses a **6 GiB raw image** instead of 20 GiB; `grow-rootfs` expands it to
  the 28.4 GiB USB on first boot.

## Measured result of the minimal tree

| Part | Size |
| --- | ---: |
| Installed packages | **843** |
| `/usr` | 2.57 GB |
| `/opt` | 1.15 GB |
| `/var` | 22 MB |
| `/home` | 85 MB |
| `/boot` | 48 MB |
| **Total tree** | **~3.6 GiB** |
| `/opt/rocm-7.2.4` | 1.1 GiB |
| `/lib/firmware` | 31 MiB |
| Kernel modules | 266 MiB |

**Final artifact: 1,672,469,388 bytes (1.56 GiB) compressed, 6,442,450,944
bytes (6 GiB) raw.**  The previous image was 4,625,163,404 bytes (4.31 GiB)
compressed / 12.72 GiB used.

The remaining `rocsolver` 828 MiB is the largest single avoidable file.  The
engine imports no `rocsolver_*` symbols and `libhipblas.so.3` uses lazy
binding, so a stub `librocsolver.so.0` is the next 0.8 GiB experiment.  It was
not done in this build because it has not been exercised with a real GEMM on
the console; the current image keeps the real library.

The remaining `/usr` size is mostly the PS5 kernel modules (266 MiB), the
kernel/initrd (48 MiB), the Python runtime/server stack, systemd,
NetworkManager, SSH, glibc and package documentation/locales.  Removing
documentation, man pages, locales and kernel headers could save roughly
another 300-400 MiB, at the cost of `dpkg --verify` cleanliness and the ability
to rebuild kernel modules in place.

## Validation of the minimal trim

- `strata --version` prints `strata 0.1.55` with the trimmed runtime; every
  ROCm library resolves through `/home/ps5/compat`,
  `/home/ps5/opt/rocblas-gfx1013/lib` and `/opt/rocm/lib`.
- `ldd` shows `librocblas.so.5` resolving to
  `/home/ps5/opt/rocblas-gfx1013/lib/librocblas.so.5`, not the stock library.
- `import serve.server` passes; the server's Python dependencies are intact.
- `rocminfo`, `sshd -t`, `systemd-analyze verify strata.service` and the
  package audit pass.
- The kernel module tree, IW620 firmware, AMD GPU firmware and the patched
  `amdgpu.ko` are present.
- The image still needs a PS5 boot and the three-boot RAM/speed protocol; the
  trim is a file/package change, not a hardware measurement.
