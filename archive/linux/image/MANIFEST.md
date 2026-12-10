# Release manifest — minimal Strata PS5 image (6 GiB)

Generated: 2026-11-06
Builder host: CachyOS, Linux 7.2.6-1-cachyos, x86_64
Build method: Route A from the recorded Ubuntu 26.04 PS5 image, then a
runtime-only ROCm trim.  The previous 20 GiB / 4.31 GiB image is described in
`MANIFEST-FULL-20G.md`; this file supersedes it.

## Source

| Item | Value |
| --- | --- |
| Source image | `~/Downloads/ps5-ubuntu2604-current.img.xz` |
| Source SHA-256 | `06abb74e5f79a9544b90885ed424e2f59a1e1023af6575bc1c217a12e4590932` |
| Source size | 2,044,929,156 bytes |
| Uncompressed source | 12,582,912,000 bytes |
| Source GPT | p1 root, p2 ESP, disk GUID `6aae1637-16c8-459f-85f7-dc6c22e7faca` |
| Source root label / UUID | `ubuntu2604` / `3ec35dde-c387-4e5a-b814-18556300989b` |
| Source ESP label / serial | `boot` / `BBB3-C28F` |

The source root partition and ESP were verified byte-for-byte against the
compressed image.  Source ESP SHA-256:
`f73f081b1a88b99201fc0cbb3b82f4ea8025a2e95dea152bf9892d9a467dbadf`;
source root partition SHA-256:
`060643141449f56b2e6909470ac18ce12019f13907bbb51e0d3f8c5604308f29`.

## Output layout

| Item | Value |
| --- | --- |
| Raw image | **6,442,450,944 bytes (6.00 GiB)** |
| p2 ESP | 1 MiB offset, 523,239,424 bytes (499 MiB), label `boot` |
| p1 root | 500 MiB offset, 5,918,146,048 bytes (5.51 GiB) |
| Root filesystem | ext4, 1,444,859 blocks of 4096 bytes, UUID `3ec35dde-...` |
| Used / free | 1,024,462 / 420,397 blocks (**3.91 GiB used**, 1.60 GiB free) |
| Boot cmdline | `root=LABEL=ubuntu2604 rw rootwait console=ttyTitania0 console=tty0 video=DP-1:1920x1080@60 mitigations=off idle=halt preempt=full amdgpu.gttsize=13200` |
| ESP bzImage | 13,116,416 bytes, SHA-256 `7076f1d43d5943d76747ceeff813c60f5126896130cf571ec2599b8720912895` |
| ESP initrd.img | 28,234,328 bytes, SHA-256 `6d8edc57ab04409e7dfc0c53ce023e3f34d13c2700c66c9206a072473e4fc537` |
| Root `/boot` | same known-good kernel and initrd bytes as the ESP |
| Output ESP SHA-256 | `b43eb64694fc961e2884279dbff170bef180d9854acb58d9e9cec2e876fa9b71` (source ESP `f73f...`, only `cmdline.txt` changed) |

`grow-rootfs.service` expands p1 and the ext4 filesystem to the 28.4 GiB USB on
first boot.  The source GPT GUIDs and the ESP contents are preserved.  **The
M.2 is not touched:** `/data` is mounted by `LABEL=ps5-data`, never formatted
or repartitioned.

## Software

| Part | Version |
| --- | --- |
| Ubuntu | 26.04.1 LTS |
| Kernel | `linux-ps5` 7.2.3, vermagic `7.2.3 SMP preempt mod_unload modversions` |
| Installed packages | **843** |
| Actual tree size | **~3.6 GiB** (`/usr` 2.40 GiB, `/opt` 1.08 GiB) |
| ROCm runtime | 7.2.4, runtime only |
| rocBLAS | community gfx1013 build 5.8 (32 MiB) at `/home/ps5/opt/rocblas-gfx1013` |
| hipBLASLt | 1.2.2.70204 shared object only (8.4 MiB); Tensile databases removed |
| rocSOLVER | 3.32.0.70204 (828 MiB), kept because `libhipblas.so.3` lists it as `NEEDED` |
| comgr | 3.0.0.70204 (153 MiB), kept |
| rocroller | 82,804,696 bytes, kept for `LD_PRELOAD` |
| HIP runtime | `libamdhip64.so.7.2.70204` (26 MiB) |
| GPU driver | patched `amdgpu.ko` from 2026-11-04, `ps5_gfx1013_runlist_flush=3` |
| Firmware | AMD GPU + NXP IW620 + wireless regulatory; 31 MiB total |
| Python | 3.14.4 |
| Strata server | `serve`, `strata_control`, `strata_cli`, `tools` from the working console tree |
| Engine | **not included**; tested in the image as 0.1.55, SHA-256 `3f856a830932de169bccf97a53a8f08e6bd5becfd6b213844e5072319a4b9142`, then removed |
| Model | **not included** |

### Deliberately absent

- `rocm-llvm` (2.2 GiB compiler tree), `openmp-extras-runtime`,
  `rocm-language-runtime`, `rocm-hip-runtime` metas.
- hipBLASLt Tensile databases (4.5 GiB, no gfx1013 files) and stock rocBLAS
  databases (665 MiB).  `/opt/rocm/lib/librocblas.so.5` points at the
  community gfx1013 build.
- Mesa/Vulkan (`mesa-vulkan-drivers`, `libllvm21`, `libvulkan1`,
  `vulkan-tools`), because this is a HIP-only image.
- Compiler/toolchain (`gcc`, `binutils`, `make`, `libc6-dev`, `libssl-dev`,
  `libelf-dev`, `bison`, `flex`, `bc`, `dwarves`, `pahole`).
- Non-PS5 firmware packages (NVIDIA, Intel, Qualcomm, Mellanox, Marvell,
  MediaTek, Netronome, QLogic, Broadcom, SOF audio).
- Desktop, GNOME, GDM, snapd, cloud-init, CUPS, Avahi, Bluetooth,
  ModemManager, fwupd, PackageKit, apport, unattended upgrades, Ubuntu
  Advantage, SSSD, OpenVPN, Samba, audio/pipewire and the X server.

## Package accounting

| Item | Value |
| --- | --- |
| Source installed packages | 1,597 |
| Final installed packages | **843** |
| Total removed | 754 |
| Explicit purge entries | `purge.list` 520, `purge-extra.list` 36, `minimal-purge.list` 69 (some entries overlap/not installed) |
| Final `Installed-Size` (dpkg metadata) | 8,628.8 MiB — **not** the disk use; the metadata still counts the deliberately removed hipBLASLt/rocBLAS payloads |
| Actual tree | ~3.6 GiB |
| Root filesystem used | 3.91 GiB |

The exact lists are `manifest/purge.list`, `manifest/purge-extra.list`,
`manifest/minimal-purge.list`, `manifest/keep-minimal.list`,
`manifest/minimal-final-packages.tsv` and
`manifest/minimal-final-manual.list`.

## Runtime checksums

The custom gfx1013 runtime is unchanged from the previous build:

| File | SHA-256 |
| --- | --- |
| `home/ps5/opt/rocblas-gfx1013/lib/librocblas.so.5.8` | `1e9d4ddb422056cfd67edb5ef6b6f6d005717ede5a2dabba5b7b016c602e1873` |
| `.../rocblas/library/gfx1013/Kernels.so-000-gfx1013.hsaco` | `7678825da158f5c3aba648d52acdc1c65bfe451405d815cfaafb4a0ebc008c36` |
| `.../rocblas/library/gfx1013/TensileLibrary_gfx1013.dat` | `b9270e890e92b8c0539a4407b202726f97dbeaf676d844e77e576818915da3a7` |
| `lib/modules/7.2.3/updates/ps5-q38/amdgpu.ko` | `314817fc5549eb5d7ebe5191784aa17f3558b08286039d68237373b722cdcb0b` |
| `lib/firmware/nxp/pcieuartiw620_combo_v1.bin` | `e2bfa2816fec792b60f574c96a1971cbe14a2edc88fb74eccda3a58861baec1a` |

The full `runtime/` checksum list is in `manifest/runtime-checksums.txt`.

## Validation

- `e2fsck -fn`: clean, 55,723 inodes, 0.1% non-contiguous.
- GPT primary/backup headers, CRCs, entry array and partition bounds: PASS.
- ESP FAT, `bzImage`, `initrd.img`, `cmdline.txt`, `vram.txt`, `kexec.sh`,
  root label and `amdgpu.gttsize=13200`: PASS.
- Embedded root matches the built ext4; root partition tail is zero.
- Setuid/setgid modes restored and verified: `04755` on `sudo`, `passwd`,
  `mount`, `umount`, `su`; `04754` on the D-Bus launch helper; `02755` on
  `ssh-agent`, `chage`, `expiry`, `unix_chkpwd`; `/var/crash` is `1777`
  root:root.
- `validation/validate_runtime.sh`: PASS on the minimal tree.
- Engine smoke test: `ldd` resolves every ROCm library through
  `/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib`;
  `strata --version` prints `strata 0.1.55`.  The engine was then removed.
- `import serve.server` passes without `python3-numpy`.
- `sshd -t` and `systemd-analyze verify strata.service` pass.
- `dpkg --audit` and `apt-get check` pass.

### Caveats

- The image was **not booted on the PS5**.  The GPT, ESP, kernel, initrd and
  module set are the source image's unchanged pieces; the first console boot
  and the three-boot RAM/speed protocol remain.
- `hipblaslt/library` and the stock `rocblas` payload were removed at file
  level, so `dpkg --verify` will report those files missing.  `dpkg --audit`
  and `apt-get check` pass.  The engine has no hipBLASLt tuning table, so
  `create_hipblaslt_state` returns null and the HIP path uses plain hipBLAS /
  the custom rocBLAS; the 4.5 GiB Tensile database contained no gfx1013
  kernels.
- `rocsolver` is kept (828 MiB).  The engine imports no `rocsolver_*` symbols
  and `libhipblas` uses lazy binding, but a stub has not been exercised with
  a real GEMM on the console.  It is the next 0.8 GiB experiment.
- The 2026-11-04 `amdgpu` module is a candidate, not a fully qualified
  driver.  Rollback: remove `updates/ps5-q38/` and
  `/etc/modprobe.d/ps5-q38-runlist.conf`, then `depmod -a 7.2.3`.
- Top-4 routing remains an opt-in test switch, not a fully qualified default.
- The image is **private**: it contains the build host's public key and the
  a known password.  It must not be published as-is.

## Artifact hashes

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `strata-ps5-minimal.img` (raw, 6 GiB) | 6,442,450,944 | `e45eba87d6d5af62a1adef6b74119ca24add2bc35b7bb185a5a8655b3f9b7c1b` |
| `strata-ps5-minimal.img.xz` | 1,672,469,388 bytes (1.56 GiB) | `5a0c8e1b086a0bc001e697423d83a4ed874531e3bbb88806fcee4ecf68f457b6` |

The compressed file is tested with `xz -t`; decompressing it reproduces the
raw image hash exactly.

## Flashing

```sh
xz -dc strata-ps5-minimal.img.xz | sudo dd of=/dev/sdX bs=4M status=progress conv=fsync
```

Double-check `/dev/sdX` before writing.  The image keeps the ESP at p2 and the
root at p1; the existing PS5 loader reads the same layout.  On first boot
`grow-rootfs` expands the root to the stick's full size.
