# Current PS5 state vs. the minimal image

Checked 2026-11-06 on the console over SSH (`ps5@<ps5-ip>`), read-only.
Nothing was changed on the console.

## Current console

| Item | Measured value |
| --- | --- |
| OS | Ubuntu 26.04.1 LTS, desktop image |
| Kernel | 7.2.3, command line includes `amdgpu.gttsize=13200` |
| Root | `/dev/sda1` (USB), 28.4 GiB ext4, 21 GiB used, 7.5 GiB free |
| ESP | `/dev/sda2`, 499 MiB, label `boot` |
| Data | `/dev/nvme0n1p1` (M.2), 916 GiB ext4, label `ps5-data`, 388 GiB used at `/data` |
| Installed packages | 1,671 |
| ROCm | 7.2.4 at `/opt/rocm-7.2.4`, 8.5 GiB on disk |
| GPU | gfx1013, 7.049 GiB HIP aperture, amdgpu runlist candidate loaded (`ps5_gfx1013_runlist_flush=3`) |
| Wi-Fi | NXP IW620 modules loaded, interface `wlp64s0f7` down |
| Ethernet | `enp64s0f2`, DHCP `<ps5-ip>/24`, this is the active path |
| Default target | `graphical.target` (GNOME/GDM still installed) |
| Running model | Qwen3.8 IQ3_S at `:8080`, `strata` PID 322678, RSS 5.51 GiB (5.77 GB) |
| Memory in use | 12.64 GiB used of 14.10 GiB total (13.57 GB of 15.14 GB), 1.46 GiB available; zram 7.05 GiB with about 0.45 GiB compressed data |
| Qwen3.6 result | 56.7 tok/s mixed, 56.2 code, 10/10 reference + 6/6 hard probes, 128K top-4, 7 workers, 9.27 GiB sidecar on `/data` |

The console is running the Qwen3.8 research configuration.  Its 13.57 GiB used
is the **model** working set, not the OS: even an empty OS leaves the same
14.1 GiB unified-memory pool.  A minimal OS cannot make Qwen3.8-Flash-Next
fit; that is why the image targets the measured Qwen3.6-35B-A3B IQ2_M result.

## Minimal image

| Item | Value |
| --- | --- |
| OS | Ubuntu 26.04.1 LTS, headless `multi-user.target` |
| Kernel | same `linux-ps5` 7.2.3 + same patched `amdgpu.ko` + same IW620 firmware |
| Installed packages | **843** (source 1,597; 754 removed) |
| Actual tree / root use | **~3.6 GiB tree**, 3.91 GiB ext4 used |
| Root filesystem | **6 GiB raw image**, 3.91 GiB used, 1.60 GiB free; grows to the USB size on first boot |
| ROCm | 7.2.4 **runtime only** + community gfx1013 rocBLAS 5.8; no `rocm-llvm`, no Tensile databases |
| Desktop | removed: no GNOME, GDM, snapd, CUPS, Avahi, Bluetooth, ModemManager, fwupd, PackageKit, apport, unattended upgrades, SSSD, OpenVPN, Samba, audio/pipewire, X server |
| Default target | `multi-user.target` |
| Network | NetworkManager, Ethernet DHCP profile, IW620 modules/firmware kept for optional Wi-Fi |
| SSH | `ps5` user, a known password, build-host public key, root login disabled |
| Model service | `strata.service`, enabled but skipped until engine + model are present |
| Model/engine | **not included**; the engine was tested in the image and removed again |
| Size explanation | See `SIZE_BREAKDOWN.md`: 4.31 GiB compressed / 12.72 GiB used → 1.56 GiB compressed / 3.91 GiB used |

The expected RAM saving is the removal of the desktop session and background
services, provisionally **200-400 MiB** as estimated in `MINIMAL_OS_PLAN.md`.
It has not been measured on the console yet: that requires booting this image
and running the three-cold-boot protocol in the plan.  The image does not
change the model's 9.27 GiB expert sidecar or the 7.049 GiB HIP aperture.

## What was deliberately kept

- `linux-ps5` 7.2.3 kernel, modules, headers and the `zz-update-boot` hook.
- `moal`/`mlan` modules, `/etc/modprobe.d/moal.conf`, `ps5-stage-firmware`.
- `ps5-stage-gpu-firmware`, `grow-rootfs`, the GPU firmware packages.
- The 2026-11-04 patched `amdgpu.ko` with the stock module as fallback.
- NetworkManager, `wpa_supplicant`, `iw`, wireless regulatory data, SSH, sudo.
- ROCm 7.2.4 and the gfx1013 rocBLAS build; Mesa RADV and Vulkan tools.
- The kernel module build tools (`gcc`, `make`, headers, `libelf-dev`,
  `libssl-dev`, `bison`, `flex`, `bc`) so an out-of-tree Wi-Fi/GPU module can
  still be rebuilt.  This is the plan's first Route A candidate policy.

## What was not done

- The image was not booted on the PS5.  The console is the source system and
  the project rules forbid a reboot from the analysis host.
- No three-boot idle-RAM measurement or 10-reference/6-hard-probe speed run
  was made on the new image.  The engine and model were not in the image
  during the final package phase; the engine was tested separately and removed.
- The 2026-11-04 amdgpu runlist module remains a candidate, not a fully
  qualified driver.
- The image is private: it contains a personal public key and a known password.
