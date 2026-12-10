# PS5 minimal Linux for LLM serving: analysis and build plan

Date: 2026-11-05
Source image: `~/Downloads/ps5-ubuntu2604-current.img.xz`
Source SHA-256: `06abb74e5f79a9544b90885ed424e2f59a1e1023af6575bc1c217a12e4590932`
Target hardware: PS5, `gfx1013`, about 14.1 GiB visible shared RAM

The source download URL and image-builder revision were not recorded with the local
file. Recover and record both before publishing a derived image. The checksum above
identifies the inspected bytes, but it does not establish their origin.

## 1. What the image is

These values were read from the image and its root filesystem, not inferred from the file name.

| Item | Measured value |
| --- | --- |
| Compressed image | 2,044,929,156 bytes (1,950.2 MiB) |
| Compressed image SHA-256 | `06abb74e5f79a9544b90885ed424e2f59a1e1023af6575bc1c217a12e4590932` |
| Uncompressed disk image | 12,582,912,000 bytes (11.7 GiB) |
| Partition layout | GPT: 499 MiB EFI FAT32 `boot`, then an 11.2 GiB Linux `ext4` root |
| Root filesystem | `LABEL=ubuntu2604`, UUID `3ec35dde-c387-4e5a-b814-18556300989b` |
| Root filesystem use | 4.981 GiB used of 12,058,575,424 bytes |
| OS | Ubuntu 26.04.1 LTS (Resolute Raccoon) |
| Kernel | 7.2.3, package `linux-ps5` 7.2.3 (image + modules + headers + libc-dev) |
| Default boot target | `graphical.target` |
| Display manager | `gdm3.service` |
| Installed packages | 1,596 |
| Dpkg `Installed-Size` total | 4,172.0 MiB |
| Boot command line | `root=LABEL=ubuntu2604 rw rootwait console=ttyTitania0 console=tty0 video=DP-1:1920x1080@60 mitigations=off idle=halt preempt=full` |
| ZRAM | `zram-size = ram / 2`, zstd |

The image is a full Ubuntu desktop, not a server or cloud image. It includes GNOME,
GDM, snapd, cloud-init, CUPS, Avahi, Bluetooth, fwupd, PackageKit, ModemManager,
SSSD, OpenVPN, unattended upgrades and the Ubuntu desktop/office/font packages.

The image has no configured user account and no SSH authorized keys. It relies on
cloud-init or first-boot setup for that.

## 2. The model limit comes before the OS limit

The PS5 is a unified-memory APU. The CPU and GPU share one pool of about 14.1 GiB.
Giving memory to the GPU takes it from the CPU, and the other way around.

Qwen3.8-Flash-Next cannot fit on this console, even with an empty operating system.
The project's own size table gives these model-only figures:

| Qwen3.8-Flash-Next size | RAM + VRAM for the model |
| --- | ---: |
| Q2_0 | 37.6 GB |
| IQ2_XS | 39.2 GB |
| IQ3_XXS | 47.0 GB |
| IQ3_S | 54.8 GB |

The smallest Qwen3.8-Flash size is therefore about 23 GB above the PS5's entire
memory pool. A previous measurement on this console found about **138 MiB PSS**
across 29 GNOME processes. The estimate for a headless install is **200-300 MiB**,
potentially **300-400 MiB** after removing all desktop services. That is not 23 GB.
A minimal OS does not change this.

The working PS5 target already measured in this tree is different: Qwen3.6-35B-A3B
UD-IQ2_M. It uses an 11.88 GB GGUF plus a 9.27 GiB file-backed expert sidecar on the
M.2 SSD. The latest measured result is 56.7 tokens/s on mixed prompts, with the
10-reference and 6-hard-probe quality gate passing. That is the realistic model to
optimize around.

There is also a smaller Qwen3.8-27B GSQ-RCO model. It is not Qwen3.8-Flash. Its
IQ2_XS file is 8.77 GB, but the measured Vulkan paths are not usable on this PS5:
host-memory loading ran at about 0.29 tokens/s, and device-local loading stalled in
the RADV upload path.

## 3. What a minimal OS can actually improve

The useful savings are:

- No GNOME, GDM, desktop session, desktop daemons or desktop snapd services.
- No CUPS, Avahi, Bluetooth, fwupd, PackageKit, ModemManager, apport, whoopsie,
  unattended upgrades or Ubuntu Advantage timers.
- A smaller root filesystem and fewer background writers.
- Less CPU contention while the LLM is serving.
- More RAM available for the page cache that backs the expert sidecar.

The last point matters. Qwen3.6 IQ2_M keeps a 9.27 GiB expert sidecar on the M.2 and
reads it through the page cache. Freeing desktop memory gives the kernel more room
for those pages, but it does not make the model smaller.

Idle RAM use of the current image and the stripped image must be measured on the
console. Do not treat a desktop package count or a disk-size reduction as an idle-RAM
measurement.

Use a paired baseline rather than an absolute RAM target. Before changing the image,
boot the unmodified image three times. For each boot, use the same display, network
and attached storage, run no download or model, wait 10 minutes, and save:

- `/proc/meminfo` and `free -b`, with `MemTotal - MemAvailable` as the primary total;
- summed process PSS from `ps_mem`, `smem` or an equivalent `/proc/*/smaps_rollup`
  collector;
- slab and page-cache totals;
- `zramctl --output-all`, `swapon --show --bytes` and the zram `mm_stat` files, so
  allocated compressed memory is not confused with configured zram capacity;
- `systemd-analyze time`, `systemd-analyze blame` and
  `systemd-analyze critical-chain`.

Repeat the same three-boot protocol on every candidate. Report the three values and
their median, not only the best boot.

The only measured desktop figure in this tree is from
`QWEN38_HANDOVER.md`: about **138 MiB PSS** across 29 GNOME
processes, with about 166 MiB PSS for all user processes including the downloader and
shell. The headless saving is estimated at **200-300 MiB**, and potentially
**300-400 MiB** after removing all desktop services. Treat that as an estimate until
the stripped image is measured on the console.

### 3.1 What the other services may cost

Most of the remaining services are small. The values below are planning estimates,
not measurements from this image.

| Service group | Likely idle PSS | What it does |
| --- | ---: | --- |
| GNOME, GDM and desktop helpers | **138 MiB measured** | Graphical session |
| snapd | 20-40 MiB | Snap package daemon and mounts |
| NetworkManager and wpa_supplicant | 15-30 MiB | Wi-Fi and DHCP |
| CUPS, Avahi, Bluetooth and ModemManager | 15-30 MiB | Printing, discovery, radio and mobile |
| fwupd and PackageKit | 10-30 MiB | Firmware and package update services |
| SSSD, whoopsie, apport, cron and anacron | 10-25 MiB | Directory login, crash reporting, schedules |
| resolved, timesyncd, oomd and journald tuning | 10-30 MiB | Name resolution, time, OOM and logs |
| **Combined headless saving** | **200-400 MiB** | Mostly estimated |

Many of these are D-Bus activated or run only during boot, so the lower end is more
likely than the sum of every row. Replacing NetworkManager with
`systemd-networkd`/`iwd` can save another 10-25 MiB, but it makes Wi-Fi setup less
convenient. Removing D-Bus, polkit or journald saves only a few MiB more and makes
diagnosis harder.

The provisional planning target is a headless image with roughly **250-350 MiB less
idle user memory** than the paired desktop baseline. It is not an acceptance result.
The last 50-100 MiB of possible savings has diminishing value compared with the
model's 9-38 GB working set.

## 4. Keep these PS5 and hardware pieces

This image is not a generic Ubuntu install. These pieces must survive the strip:

| Piece | Why it stays |
| --- | --- |
| `linux-ps5` 7.2.3 | Custom PS5 kernel, modules and headers. Removing it removes the kernel. |
| `/boot/vmlinuz-7.2.3`, `/boot/initrd.img-7.2.3`, `/lib/modules/7.2.3` | Boot and module set. |
| `moal.ko`, `mlan.ko`, `/etc/modprobe.d/moal.conf`, `/etc/modules-load.d/moal` | PS5 NXP IW620 Wi-Fi. |
| `ps5-stage-firmware.service` | Stages the IW620 firmware from the EFI partition. |
| `ps5-stage-gpu-firmware.service` | Stages PS5 Pro GPU firmware. Keep even on a base PS5. |
| `/usr/local/sbin/ps5-stage-firmware`, `/usr/local/sbin/ps5-stage-gpu-firmware` | Scripts for the two staging services. |
| `/etc/kernel/postinst.d/zz-update-boot` | Deploys a new kernel and initrd to the EFI partition. |
| `grow-rootfs.service` and `/usr/local/sbin/grow-rootfs` | First-boot root expansion. Keep until the image is final. |
| `linux-firmware-amd-graphics` and the `amdgpu` module | GPU firmware and kernel driver. |
| `mesa-vulkan-drivers`, `libvulkan1`, `libdrm-amdgpu1` | Keep in the first Route A candidate; needed by the Vulkan profile. |
| `NetworkManager`, `wpa_supplicant`, `iw`, wireless regulatory data | Network access for SSH. |
| `openssh-server`, `ca-certificates`, `sudo` | Remote access and administration. |
| `e2fsprogs`, `cloud-guest-utils`, `growpart` | Root filesystem growth and repair. |
| PS5 EFI files: `bzImage`, `initrd.img`, `cmdline.txt`, `vram.txt`, `kexec.sh` | Boot layout must remain compatible with the PS5 loader. |

The inspected root has no `/lib/firmware/nxp/pcieuartiw620_combo_v1.bin`, and the
inspected EFI partition has no `/lib/nxp/...` directory. The staging service expects
that file to be placed under `/boot/efi/lib/nxp/` by the PS5 loader. Preserve the
service and verify that the file is present on a real installed console before
removing anything related to Wi-Fi.

Never remove `linux-ps5`, the `moal`/`mlan` modules, or the PS5 staging services as
part of "minimalization".

Keep all kernel headers and build dependencies in the first Route A candidate. A
later immutable-runtime variant may remove headers only after proving that every
required module is already built and archiving the exact kernel packages. An
updatable image that must rebuild an out-of-tree Wi-Fi or GPU module needs the matching
headers and toolchain; it cannot also be described as compiler-free.

## 5. Recommended package policy

Start with the existing image and remove the desktop stack. Do not start by replacing
the kernel.

Remove or purge:

- `ubuntu-desktop`, `ubuntu-desktop-minimal`, `ubuntu-session`, `ubuntu-settings`
- GNOME shell, GDM, GNOME session and desktop helpers
- LibreOffice, Firefox, Thunderbird, desktop fonts, wallpapers and themes
- `snapd` and all snap state
- `cloud-init` only after a replacement private-image or publishable-image
  provisioning path has been selected and boot-tested
- `cups`, `cups-browsed`, `cups-filters`, printing packages
- `avahi-daemon`, `bluez`, `bluetooth`, `ModemManager`
- `fwupd`, `packagekit`, `apport`, `whoopsie`
- `unattended-upgrades`, Ubuntu Advantage, MOTD news, apt-daily timers
- `sssd`, `openvpn`, Samba, `restic`, crash dumps, memtest
- compilers and build tools only from a later immutable runtime variant; keep them in
  the first Route A candidate
- individually verified unused firmware packages, never a broad "non-AMD firmware"
  match; the console's Wi-Fi firmware is NXP

Keep `systemd`, udev, D-Bus, NetworkManager, SSH, `linux-ps5` and the AMD firmware.
Keep the Vulkan stack in the first Route A candidate, then retain it only in the
Vulkan profile. Keep `python3-minimal` if any system script needs it; the Strata
Terminal carries its own Python runtime.

Package-name matching is a planning aid, not a package dependency proof. Produce the
real removal list with `apt-get purge --simulate` inside the image's chroot and save
the output before changing the image.

Before the simulation, save `dpkg-query -W`, `apt-mark showmanual`,
`/var/lib/apt/extended_states`, the enabled apt sources and `systemctl list-unit-files`.
Map every file in the hardware keep-list to its owning package with `dpkg-query -S`
where possible. Mark those packages manual, simulate both purge and autoremove, and
fail the build if either simulation removes a protected package or file. Use an
explicit reviewed package list, not wildcards, for the applying run.

Removing unattended upgrades changes the security model. A benchmark image may keep
the timers disabled, but it needs a documented manual update window. Update ordinary
user-space security packages there, and test kernel or Mesa changes on a copy before
promoting them to the PS5 image.

The manual update procedure is: make a new image copy, refresh package metadata,
save the proposed upgrade list, and separate ordinary security fixes from kernel,
Mesa, ROCm and firmware changes. Apply ordinary fixes to the copy, boot it, and run
the access plus backend smoke checks. Treat kernel, Mesa, ROCm and firmware changes
as a new candidate that must pass the full profile checks. Promote only the tested
copy and record its package diff and checksum. Do this before each publication and
whenever a relevant Ubuntu security notice appears; do not update during a benchmark
run.

## 6. Service and memory policy

The first stripped image should:

- Set the default systemd target to `multi-user.target`.
- Disable and remove `gdm3`, `display-manager.service`, and desktop-only units.
- Keep the host's OOM protection and zram in the first candidate. A configured 7 GiB
  zram device does not consume 7 GiB of physical RAM when it contains no pages.
- Run the model in its own systemd service or scope with `MemorySwapMax=0`, an
  explicitly measured `MemoryMax`, and defined stop behavior for an OOM. Size
  `MemoryMax` separately for Vulkan and HIP, leaving a measured host reserve; the
  file-backed expert page cache is charged to the service and must be included.
- Give SSH and the minimal management services explicit protection from the model's
  OOM domain. Use a negative `OOMScoreAdjust` for `sshd` and, where cgroup v2 support
  has been verified, a small measured `MemoryMin` for the management slice. Use
  `OOMPolicy=stop` for the model and leave it stopped after an OOM rather than
  immediately restarting the same failing load. Keep the existing GTT and
  `MemAvailable` watchdog for HIP runs.
- A/B a smaller or disabled zram configuration only after the contained-service
  baseline. Remove it only if repeated measurements show a useful throughput or RAM
  benefit without losing SSH recovery.
- Do not add disk swap for the serving profile. If an emergency swap file exists for
  maintenance, keep `MemorySwapMax=0` on the model service.
- Set journald to volatile storage with a small runtime cap, for example 32 MiB.
- Disable MOTD news, apport and unattended upgrades in the benchmark profile. Run
  the documented manual security-update procedure before releasing an image.
- Keep the PS5 kernel command line except for `video=DP-1:1920x1080@60`, which can
  be removed only after a boot test. Keep `console=ttyTitania0`.
- Leave `vm.swappiness` and other global VM settings at their defaults until an A/B
  measurement justifies changing them; service-level `MemorySwapMax=0` is the model
  swap guarantee.
- Bind the model API to `127.0.0.1` by default. If LAN access is deliberately enabled,
  use an API key and firewall the port to the intended management network.

The inherited command line contains `mitigations=off`. Keep it for the first
performance-comparable candidate, but record the security tradeoff and do not expose
that image to an untrusted network. A hardened profile should enable the CPU
mitigations, repeat the performance tests, and report the measured difference rather
than assuming it is free.

Do not assume that disabling `systemd-oomd` preserves SSH: the kernel OOM killer can
still choose an important process. Per-service containment is the required safety
boundary. The earlier Qwen3.8 incident used `MemoryMax`, `MemorySwapMax=0` and a GTT
watchdog for exactly this reason.

These are configuration choices, not claims of measured RAM savings.

## 7. Two build routes

### Route A: strip the current working image

This is the recommended first route.

0. Run and archive the three-boot baseline protocol on the unmodified image.
1. Verify the source SHA-256 above. Copy the image; never edit the original. Refuse
   to continue if source and destination resolve to the same inode or block device.
2. Decompress the copy into a dedicated temporary directory. Record the build script
   revision, host tools, source URL and builder revision, apt sources and source-image
   checksum in a manifest.
3. Attach and mount the root and EFI partitions read-only first. Save the GPT, UUIDs,
   labels, installed package/manual-state lists, enabled units, critical-file hashes
   and filesystem usage.
4. Print the protected-file ownership map and the purge plus autoremove simulations.
   Stop if the keep-list cannot be accounted for.
5. Only with an explicit `--apply` flag, remount the copied root read-write. Bind
   `/dev`, `/proc` and `/sys` as required, but mount a private tmpfs at the chroot's
   `/run`; do not expose the host's `/run`. Save any existing `policy-rc.d`, install a
   temporary one that refuses service starts during package operations, then restore
   the original. Mount EFI read-write only for a step reviewed to require it.
6. Purge the explicit desktop and service package list. Simulate and review
   autoremove again before applying it. Remove the temporary `policy-rc.d` afterward.
7. Apply the multi-user, journald, update-timer and contained-model-service settings.
8. Provision one of the two image modes below, then validate SSH configuration before
   leaving the chroot.
9. Re-run the protected-file/package checks, `depmod` consistency check, installed
   package list, enabled-unit list and root-usage report. Fail on any missing PS5
   artifact.
10. Unmount in reverse order under an exit trap, run filesystem checks, detach the
    loop device and boot the unchanged-size candidate on the console.
11. Run the common, profile-specific and three-boot memory acceptance checks. Keep the
    unmodified source and the first bootable candidate as rollback artifacts.
12. Only after hardware validation, make another copy for filesystem and partition
    shrinking. Check with `e2fsck`, shrink ext4 before its partition, preserve a
    documented growth margin, update the GPT backup header, boot-test the smaller
    image, then compress it. Never shrink the only bootable candidate.

The two provisioning modes are:

- **Private image:** bake in the intended user's public key, generate a new machine
  ID and unique SSH host keys for that image, and mark the manifest personalized and
  non-publishable.
- **Publishable image:** bake in no personal account key or network secret. Remove
  NetworkManager connection secrets, DHCP leases, logs and shell histories; clear
  `/etc/machine-id`; remove SSH host keys and regenerate them with `ssh-keygen -A` on
  first boot. Provide a tested first-boot path that creates the administration user
  and installs its public key.

Do not publish a private image merely by deleting its `authorized_keys`; identity,
network and log state must all be sanitized.

Advantages: the custom kernel, firmware staging, Wi-Fi and EFI layout stay exactly
as they are today. This is the lowest-risk path to a bootable image.

### Route B: build a clean Ubuntu 26.04 root

This is the smaller long-term route.

1. Build a `minbase` Ubuntu 26.04 root with `mmdebstrap` or `debootstrap`.
2. Install only systemd, SSH, NetworkManager, the AMD firmware and common runtime
   packages. Add Vulkan or ROCm only in its named profile.
3. Install archived, checksum-pinned `linux-ps5` 7.2.3 packages and their exact
   dependencies so dpkg owns the kernel, modules and headers. Do not prefer an
   untracked copy of `/boot` and `/lib/modules`.
4. Install an archived package for the matching `moal`/`mlan` modules and firmware if
   one exists. Otherwise copy them only as a frozen-image fallback and record every
   file and checksum in the manifest.
5. Recreate `/etc/fstab`, the PS5 EFI files and the kernel post-install hook.
6. Run `depmod` for the exact kernel, regenerate the initramfs, run the kernel deploy
   hook, and verify that the required modules and firmware are present in both the
   root and initramfs where needed.
7. Build a new EFI partition and test the image on the console.

Route B can produce a much smaller root, but it has more ways to lose a PS5-specific
piece. Do Route A first. Use Route B only after Route A boots and the hardware checks
pass. If the exact kernel and module packages cannot be archived or reconstructed,
describe Route B as a frozen, non-updatable image and do not offer kernel updates.

## 8. Runtime profiles

Build and test three explicit artifacts or package layers:

1. **Common headless base:** PS5 boot, firmware, network, SSH and administration
   only. The first Route A candidate may retain both backends until the hardware path
   is proven.
2. **Vulkan profile:** the smaller generic llama.cpp backend.
3. **Strata HIP profile:** the measured Qwen3.6 performance target for this console.

Do not use the Vulkan artifact to claim the Strata HIP result, or require ROCm in the
common base merely because the HIP artifact needs it.

### Vulkan profile

Required user-space pieces:

- `libvulkan1`
- `mesa-vulkan-drivers` (the image has Mesa 26.0.8)
- `vulkan-tools` for `vulkaninfo`
- `libdrm-amdgpu1`, `libdrm2`
- `amdgpu` kernel module and AMD GPU firmware

Then install a checksum-pinned, known-good `llama.cpp` Vulkan build and keep the model
files on the M.2 at `/data`. This is a measured PS5 path, but it is not the backend
that produced the 56.7 tokens/s Qwen3.6 result.

### Strata HIP profile

Add:

- ROCm 7.2.4 userland packages
- A native gfx1013 rocBLAS/Tensile build
- The patched Strata engine with `gfx1013` enabled

This is the path that already runs Qwen3.6 IQ2_M on the console and is the recommended
profile for reproducing the measured Qwen3.6 result. It is much larger than the
Vulkan profile. Keep it as a separate image or package set, not as part of the
smallest base image.

The Strata engine has no Vulkan LLM backend. Choosing Strata means carrying the ROCm
stack; choosing llama.cpp Vulkan means carrying Mesa and the Vulkan loader.

### 8.1 Other PS5 Linux images

The public [ps5-linux image builder](https://github.com/ps5-linux/ps5-linux-image)
was checked on 2026-11-05. It builds the PS5 kernel and these images:

| Image | Desktop | Fit for a headless LLM host |
| --- | --- | --- |
| Ubuntu 26.04 | GNOME | Current image. Strip it, or add a headless profile to the builder. |
| Arch | Sway | Smaller base is possible, but the published profile includes Sway, Firefox, audio and Bluetooth. |
| CachyOS | Gamescope + Steam | Gaming image, heavier. |
| Fedora | GNOME | Heavier and has an extra compressed-firmware workaround. |
| Debian 12 | XFCE | WiFi is not built; the builder says to use Ethernet or a USB WiFi dongle. |
| Proxmox VE 8 | None | Headless, but carries the Proxmox service stack, not an LLM host. |
| Batocera | Emulation frontend | Gaming image, not suitable. |
| Bazzite / Bazzite-Deck | Gaming desktop | Heavier. |
| SteamOS | Steam Deck UI | Gaming image, not suitable. |

`pLinux5-NG` is a loader payload for higher firmware versions, not a Linux
distribution.

The best route is not a different distribution. It is a custom headless profile
using the same PS5 kernel as the working image. Ubuntu is the safest base because
the existing kernel, IW620 WiFi, Mesa 26.0.8 and gfx1013 ROCm work have already been
validated there. Arch could be smaller, but it would move the GPU and ROCm work to
a less-tested package set.

## 9. Acceptance checks

Do not call the image minimal until these are measured and recorded on the console.

### Boot and access

- It boots to `multi-user.target` without a graphical login.
- SSH starts after a cold boot and accepts the configured key.
- SSH still works after a reboot and after a network reconnect.
- The PS5 IW620 Wi-Fi firmware loads and the network comes up.
- No `gdm`, `gnome-shell`, `snapd`, `cupsd`, `avahi-daemon` or `packagekitd`
  process remains.
- The source and output image checksums, build-script revision, package manifest,
  apt sources, protected-file hashes, output GPT and filesystem UUIDs are archived.
- The model API listens on `127.0.0.1` unless authenticated LAN access was explicitly
  selected and firewall-checked.
- A private image is marked non-publishable and has a unique machine ID and SSH host
  keys. A publishable image contains no personal key, Wi-Fi secret, persistent
  machine ID or reused SSH host key, and its first-boot provisioning path has been
  tested on two fresh image copies.
- SSH remains usable when a deliberately memory-limited model service reaches its
  cap and is stopped or OOM-killed.

### Memory

- Run the same three-cold-boot, 10-minute-idle protocol on the source and candidate.
- Record `MemTotal - MemAvailable`, process PSS, slab, page cache, zram `mm_stat` and
  swap use for every boot.
- Report each sample, the median, and the paired delta. Keep the provisional
  250-350 MiB saving as a goal, not a pass/fail claim, until the baseline exists.
- Confirm the model service has `MemorySwapMax=0`, a recorded `MemoryMax`, and a
  measured host-reserve floor under load.
- Record `systemd-analyze blame` and `systemd-analyze critical-chain`.
- Keep the raw output with the image version and date.

### Vulkan profile

- `dmesg` has no amdgpu firmware or ring errors.
- `vulkaninfo --summary` sees `RADV GFX1013`.
- The pinned llama.cpp binary loads its selected test model from `/data`, completes a
  fixed smoke prompt, and records cold and warm timings. Do not compare this result
  with the Strata HIP 56.7 tokens/s gate.

### Strata HIP profile

- `dmesg` has no new amdgpu firmware, page-fault or ring errors.
- `rocminfo` sees `gfx1013` and `strata-device --list-devices` reports the expected
  7.049 GiB HIP aperture.
- Use engine SHA-256
  `3f856a830932de169bccf97a53a8f08e6bd5becfd6b213844e5072319a4b9142`
  and config SHA-256
  `a013e1ba94034aa62634644734878381c2e736defb381073b54b9cfe16f6a9cc`
  (`q36-iq2m-server.128k-TOPK4-7w-pre48.json`) for the first reproduction.
- Confirm 128K context, top-4, seven CPU workers, prefill 128, k8v4 KV, grouped-query
  attention, `STRATA_Q36_PREFILL_TASKS=48`, file readahead, no GPU expert slots and
  the file-backed expert sidecar. Record model and sidecar checksums too.
- Run the same mixed and code prompts, warm-up and repetition protocol as the saved
  evidence. Pass the 10-reference and 6-hard-probe gate and require the median decode
  rates to remain within 5% of 56.5 mixed and 56.2 code tokens/s. Report a miss; do
  not silently widen the tolerance.
- The expert sidecar is on `/data`, not on the USB root.
- A cold start and a warm start are recorded separately.
- Do not claim Qwen3.8-Flash support on this hardware.

Top-4 is still an opt-in production candidate, not a fully qualified default. The
available 10 + 6 quality gate passed, but the referenced 61-task suite is missing.
Preserve the top-8 fallback and do not call top-4 fully qualified until the broader
suite has run.

### Artifact size and integrity

- Record installed package size, used root-filesystem bytes, raw image bytes and
  compressed image bytes before and after stripping.
- After an optional shrink, run `e2fsck`, verify the GPT and backup header, boot the
  image twice, and repeat the boot/network/GPU smoke checks.
- Publish SHA-256 checksums for the final image, build manifest and build script.

## 10. Immediate next step

Build Route A first. The next artifact should be a reviewed script that:

1. verifies the recorded source checksum and operates only on a copy,
2. mounts it read-only first and prints the protected-file, purge and autoremove plans,
3. applies changes only with an explicit `--apply` flag and uses a private chroot
   `/run` plus `policy-rc.d`,
4. requires `--authorized-key-file` or `--publishable` and refuses ambiguous
   provisioning; it never copies a private SSH key into the image,
5. leaves the PS5 kernel, Wi-Fi modules, GPU firmware staging and EFI files intact,
6. installs the contained model-service policy without globally removing host OOM
   recovery,
7. prints and saves the final package list, protected-file hashes, root usage, service
   list, apt sources and artifact manifest,
8. performs no filesystem shrink unless a separate explicit flag names a second
   already-tested image copy.

Do not compress or publish the stripped image until it has booted on the console and
the paired memory, access, profile and integrity checks above have been recorded. Do
not publish at all until the original download URL and builder revision have also been
recovered and added to the manifest.
