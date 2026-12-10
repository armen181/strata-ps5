# Minimal Strata PS5 image — build kit

This directory contains the runtime-only Ubuntu 26.04 image for the PS5
(`gfx1013`) that carries the operating-system side of a Strata HIP deployment.
**The image contains everything except the Strata engine binary and the model
files.**  Those are supplied separately; `strata.service` skips itself until
they are present.

## Artifact

```
strata-ps5-minimal.img             6,442,450,944 bytes (6 GiB raw)
strata-ps5-minimal.img.xz          1,672,469,388 bytes (1.56 GiB compressed)
strata-ps5-minimal.img.xz.sha256   5a0c8e1b086a0bc001e697423d83a4ed874531e3bbb88806fcee4ecf68f457b6
strata-ps5-minimal.img.sha256      e45eba87d6d5af62a1adef6b74119ca24add2bc35b7bb185a5a8655b3f9b7c1b
```

The 6 GiB raw image uses **3.91 GiB** (843 packages, ~3.6 GiB of files).  The
PS5's USB root is 28.4 GiB, so `grow-rootfs` expands the root partition to fill
the stick on first boot.  The image keeps the source GPT layout: p1 is the
Linux root, p2 is the 499 MiB EFI System Partition at 1 MiB, with the original
PS5 `cmdline.txt`, `vram.txt`, `kexec.sh`, `bzImage` and `initrd.img`.

## Why this is much smaller than the first 4.31 GiB image

See [SIZE_BREAKDOWN.md](SIZE_BREAKDOWN.md).  The short version: the first build
carried 2.2 GiB of ROCm LLVM, 4.5 GiB of hipBLASLt Tensile databases with no
gfx1013 kernels, and 665 MiB of stock rocBLAS databases, even though the
engine uses the 32 MiB community gfx1013 rocBLAS.  The minimal image installs
only the HIP runtime, deletes those payloads, drops Mesa/Vulkan and the
compiler stack, and uses a 6 GiB raw image instead of 20 GiB.

## What is inside

| Part | Version / source |
| --- | --- |
| OS | Ubuntu 26.04.1 LTS, `multi-user.target` |
| Kernel | `linux-ps5` 7.2.3 (image + modules + headers) |
| GPU | `amdgpu` + the 2026-11-04 gfx1013 runlist candidate (`updates/ps5-q38`) |
| Wi-Fi | NXP IW620 `moal`/`mlan`, firmware staged from the EFI partition |
| ROCm | 7.2.4 runtime: HIP, HSA, comgr, rocroller, hipBLAS, hipBLASLt, rocBLAS, rocSOLVER |
| gfx1013 rocBLAS | community 5.8 build at `/home/ps5/opt/rocblas-gfx1013` |
| Strata server | Python `serve`, `strata_control`, `strata_cli`, `tools` from the working console tree |
| Access | SSH, NetworkManager (Ethernet DHCP), Wi-Fi tools, sudo |
| Tools | `curl`, `rsync`, `nvme-cli`, `iputils-ping`, `pciutils`, `usbutils` |
| Firmware | AMD GPU + NXP IW620 + wireless regulatory (31 MiB) |

Desktop, GNOME, GDM, snapd, cloud-init, CUPS, Avahi, Bluetooth, ModemManager,
fwupd, PackageKit, apport/whoopsie, unattended upgrades, Ubuntu Advantage,
SSSD, OpenVPN, Samba, audio/pipewire, input methods and the X server are
removed.  Mesa/Vulkan and the compiler stack are also absent: this is a
Strata HIP image, not the Vulkan profile.  The exact lists are in
`manifest/purge.list`, `manifest/purge-extra.list` and
`manifest/minimal-purge.list`.

## First contact

The wired interface gets a DHCP address.  The console's current lease is
`<ps5-ip>`; a new lease may differ.

```
user     : ps5
password : <the password you set with PS5_PASSWORD>            (private image; change it after first login)
ssh      : ssh ps5@<address>
sudo     : the ps5 user is in the sudo group
```

The build host's public key is in `/home/ps5/.ssh/authorized_keys`.  This image
is **private**: personal key and known password.  Do not publish it as-is.

## Put the engine and model in place

The engine is **not** in the image.  Before overwriting the USB root, copy the
working 0.1.55 binary off the console:

```sh
scp ps5@<ps5-ip>:/home/ps5/Strata/build-hip-gfx1013/strata .
sha256sum strata   # 3f856a830932de169bccf97a53a8f08e6bd5becfd6b213844e5072319a4b9142
```

Then copy it into the image:

```sh
ssh ps5@<address> 'mkdir -p /home/ps5/Strata/build-hip-gfx1013'
scp ./strata ps5@<address>:/home/ps5/Strata/build-hip-gfx1013/strata
ssh ps5@<address> 'chmod 755 /home/ps5/Strata/build-hip-gfx1013/strata'
```

`/data` is a separate ext4 filesystem, normally the M.2 disk
(`LABEL=ps5-data`).  It is mounted by `/etc/fstab` with `nofail`; the server
will not start until it is mounted.  **The M.2 is not touched by this image:**
it is mounted by label, never formatted or repartitioned, so the existing model
files remain in place.  If you copy the model directory as root, make it
writable by the service user:

```sh
sudo chown -R ps5:ps5 /data/models
```

The expected paths are:

```
/home/ps5/Strata/build-hip-gfx1013/strata
/data/models/Qwen3.6-35B-A3B-UD-IQ2_M.gguf
/data/models/Qwen3.6-35B-A3B-UD-IQ2_M.experts.bin
/data/models/qwen36-iq2m-tokenizer/tokenizer
```

## Start, check, stop

```
sudo systemctl start strata
sudo systemctl status strata
ps5-status
curl -s http://127.0.0.1:8081/health
```

The API listens on `127.0.0.1:8081` only.  From another machine:

```
ssh -L 8081:127.0.0.1:8081 ps5@<address>
# then use http://127.0.0.1:8081/v1 locally
```

`strata.service` has `MemorySwapMax=0`, `MemoryHigh=10G`, `MemoryMax=12G`,
`OOMPolicy=stop` and `OOMScoreAdjust=200`; `sshd` has `OOMScoreAdjust=-500`.
The default config is the measured Qwen3.6-35B-A3B IQ2_M 128K top-4 / 7-worker
configuration.  Top-4 passed the recorded 10-reference and 6-hard-probe gate
but is not fully qualified; remove `STRATA_Q36_TOPK` from
`/etc/strata/q36-iq2m-server.json` for top-8.

## Logs and diagnostics

```
journalctl -u strata -b          # volatile journal, capped at 32 MiB
cat /data/models/q36-iq2m-server.log
ps5-status
rocminfo | head -40
dmesg | tail -50
```

The kernel command line is the working console line, including
`mitigations=off` and `amdgpu.gttsize=13200`.  `mitigations=off` has a security
cost; do not expose this image to an untrusted network.  APT package lists are
removed; run `sudo apt update` before installing anything.

## Build

The recorded build is in `scripts/chroot_min_install.sh` (purge + runtime
install) and `scripts/chroot_min_finish.sh` (trim, user, services, initrd).  The
wrapper `build-minimal.sh` extracts the source, runs both phases and produces
the 6 GiB image.  Host requirements: `xz`, `e2fsprogs`, `mtools`, `python3`, `unshare`,
`rsync`.  The source must have SHA-256
`06abb74e5f79a9544b90885ed424e2f59a1e1023af6575bc1c217a12e4590932`.

The older `build.sh` builds the 20 GiB full-runtime image and is kept for
history; `strata-ps5-minimal.img.xz` is the 6 GiB runtime-only artifact.

## Validation

`validation/validate_runtime.sh` checks users, packages, removed services,
kernel modules, firmware, ROCm libraries, the Strata Python import, SSH and the
systemd unit.  `validation/validate_image.sh` checks the GPT primary/backup
headers, the ESP, the ext4 UUID/label and the embedded partition hashes.
Evidence is in `validation/evidence/`.

The exact engine 0.1.55 was tested in the image: `ldd` resolved every ROCm
library through the pinned paths and `strata --version` printed
`strata 0.1.55`.  The engine was then removed.

## What is not tested

The image has **not been booted on the PS5**.  The console is the source system
and was not rebooted.  The boot chain, GPT, ESP, kernel, initrd and modules are
the source image's unchanged pieces; the first real console boot and the
three-cold-boot RAM/speed protocol remain.

`rocsolver` (828 MiB) is kept because `libhipblas.so.3` lists it as `NEEDED`;
the engine imports no `rocsolver_*` symbols, but a stub has not been exercised
with a real GEMM on the console.  It is the next 0.8 GiB experiment.

The 2026-11-04 `amdgpu` module is a candidate, not a fully qualified driver.
Rollback: remove `/lib/modules/7.2.3/updates/ps5-q38` and
`/etc/modprobe.d/ps5-q38-runlist.conf`, then `depmod -a 7.2.3`.

## Layout

```
strata-ps5-minimal.img        6 GiB raw image
strata-ps5-minimal.img.xz     compressed artifact
MANIFEST.md                   release manifest for the 6 GiB image
MANIFEST-FULL-20G.md          previous 20 GiB full-runtime manifest
SIZE_BREAKDOWN.md             measured old vs new size breakdown
CURRENT_STATE_COMPARISON.md   console state vs image
build-minimal.sh              minimal build wrapper
build.sh                      previous full-runtime build
scripts/                      chroot phases, GDT writer, user/setid helpers
overlay/                      files copied into the image
runtime/                      gfx1013 rocBLAS, compat, server, amdgpu.ko, IW620 firmware
manifest/                     package lists, source list, ROCm URIs, checksums
validation/                   validators and evidence
```
