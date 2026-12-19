# 3. Build the kernel and the minimal Linux on the USB SSD

The ps5-linux image is a full Ubuntu desktop. For the model, every MiB of RAM counts, so this setup boots a minimal
Ubuntu 26.04 from a USB SSD instead: the same userland and ROCm, no desktop.

| | ps5-linux image (USB flash disk) | this system (USB SSD) |
| --- | --- | --- |
| RAM used by the OS, idle | ~1,160 MiB | **~590 MiB** (13.8 GiB available) |
| Kernel | 7.2.3 | **7.3.3** + ps5-linux-patches `da36fbe` (9 Dec 2026) + the gfx1013 runlist patch |
| GPU clock under load | ~1.96 GHz | **2.23 GHz** (`ps5-gpufreq`, 85 °C limit) |
| GPU memory fixes | - | the gfx1013 TLB flush fix (ps5-linux-patches #77); the GPU may use up to 10 GiB of RAM |
| Desktop, Wi-Fi, Bluetooth, snap, cups, ... | yes | no (Ethernet + SSH only) |

Measured with the same model and settings: decode +4 to +9 % from the kernel alone (GPU clock), the same output
tokens, and the kernel's TLB flush fix covers the mechanism behind the long-answer GPU page faults seen on 7.2.3.

Everything in this step runs on your **PC** (Linux, Docker, `sudo`), until "First boot".

## 3.1 The kernel

```sh
cd ~/strata-ps5/linux/kernel
./make-kernel.sh --tmr           # Option B, firmware > 7.x  -> /var/tmp/ps5-kernel/staging  (15-40 min, ~12 GB)
./make-kernel.sh --no-tmr        # Option A, firmware <= 7.x -> same workdir, without the TMR patch
```

It downloads Linux 7.3.3 from kernel.org and `linux.patch`, `.config` and `firmware/amdgpu/ps5_vcn.bin` of
[ps5-linux-patches](https://github.com/ps5-linux/ps5-linux-patches) at commit `da36fbe`, checks each file's SHA-256
against the one this setup was built from, applies the ps5-linux patch and this folder's `gfx1013-runlist-flush.patch`
(an opt-in compute runlist rebuild), plus `ps5-tmr-reclaim.patch` (TMR-aware memory reclaim) only for `--tmr`
(Option B); see [09](09-how-it-works.md) for the firmware caveat — Option A (`--no-tmr`) is for firmware <= 7.x with
linux-loader 2.5, Option B (`--tmr`) for firmware > 7.x with a recent loader — and builds in Docker:
the kernel and modules in `debian:trixie` (gcc 14, as upstream builds it), the initrd in `ubuntu:26.04`
(initramfs-tools, `MODULES=most`, zstd, as the ps5-linux image).

The measured `MemTotal` for every firmware/loader pairing — which combination gives the full ~8 GB — is tabulated in
[linux/kernel/README.md](../linux/kernel/README.md): *Without TMR Patch - Option A* and *With TMR Patch (memory
reclaim) - Option B*.

## 3.2 The PS5 boot files

The ps5-linux loader (`ps5-linux-loader.elf`, the payload you start Linux with) reads `bzImage`, `initrd.img`,
`cmdline.txt` and `vram.txt` from the top of the USB drive's FAT partition. The new SSD gets a partition like it. Plug your
ps5-linux USB drive into the PC and copy its FAT partition. Go by the label `boot`, not by the number: it is partition 2 on
an image with one system and partition 1 on the multi-system image.

```sh
lsblk -o NAME,SIZE,FSTYPE,LABEL,MOUNTPOINTS      # the vfat partition labelled "boot", e.g. sdX2
sudo mount -o ro /dev/sdX2 /mnt                  # its device name from lsblk (if your desktop mounted it, use that path)
mkdir -p ~/ps5-bootfiles && cp -r /mnt/. ~/ps5-bootfiles/ && sudo umount /mnt
ls ~/ps5-bootfiles                               # at least bzImage, initrd.img, cmdline.txt, vram.txt
cat ~/ps5-bootfiles/cmdline.txt
```

**Is there a `ps5_autoloader/` folder?** Both answers are fine. It is not part of the ps5-linux image, and Linux does not
need it. It belongs to an autoloader on the console, for example
[WebKit Autoloader](https://github.com/itsPLK/ps5-webkit-autoloader), and tells it to start the loader by itself:

| How you start Linux today | On the new SSD |
| --- | --- |
| You send `ps5-linux-loader.elf` from a PC ([ps5-linux-loader](https://github.com/ps5-linux/ps5-linux-loader#5-send-the-payload), step 5), with a payload manager, or the folder is on the console (`/data/ps5_autoloader`) | nothing to do: start it the same way |
| An autoloader reads `ps5_autoloader/` (`autoload.txt` and `ps5-linux-loader.elf`) from the USB drive | `build-ssd.sh` copies the folder |

(Scripts from before 17 Dec 2026 stopped with "has no ps5_autoloader/" in the first case,
[issue #1](https://github.com/armen181/strata-ps5/issues/1). `git pull` gets the corrected ones.)

Compare your `cmdline.txt` with [`linux/ssd-os/cmdline.txt`](../linux/ssd-os/cmdline.txt). The new one keeps the
image's settings (`console=`, `video=DP-1:1920x1080@60`, `mitigations=off`, `idle=halt`, `preempt=full`), changes the root to
`LABEL=ps5llm` and adds the memory and clock settings explained in [3.5](#35-the-boot-line). If your image's `video=` differs (another TV mode),
edit `linux/ssd-os/cmdline.txt` before the build. Keep it one line.

## 3.3 Build the SSD

Plug the USB SSD into the PC and find its stable name:

```sh
ls -l /dev/disk/by-id/ | grep usb                # e.g. usb-Realtek_RTL9210_..._0-0:0 -> ../../sdb
```

```sh
cd ~/strata-ps5/linux/ssd-os
sudo ./build-ssd.sh --disk /dev/disk/by-id/usb-<your SSD> --boot-files ~/ps5-bootfiles \
                    --ssh-key ~/.ssh/id_ed25519.pub --timezone Europe/Berlin
```

The script **erases the whole SSD**. It refuses anything that is not a USB disk, a disk with a mounted partition, the
PC's own system disk and disks under 30 GB, prints the disk and asks you to type its device name. Then, in about
20-30 minutes (it downloads ~4 GB):

1. GPT with two partitions, like the ps5-linux drive: #2 FAT32 `PS5LLMBOOT` (499 MiB, physically first), #1 ext4
   `ps5llm` (the rest).
2. Ubuntu 26.04 `minbase` with [`packages.txt`](../linux/ssd-os/packages.txt) (mmdebstrap in Docker): systemd,
   networkd, timesyncd, OpenSSH, sudo, zram, linux-firmware, build tools, Python with the server's modules.
3. [`configure.sh`](../linux/ssd-os/configure.sh): the files in [`overlay/`](../linux/ssd-os/overlay) (Ethernet by
   DHCP, journal in RAM, 1 GiB zram swap, unused drivers off, `amdgpu ps5_gfx1013_runlist_flush=3`, apt without
   recommended packages, the ROCm apt source, `qwen4.service`), `/etc/fstab` (`/`, the FAT partition at `/boot/efi`,
   the M.2 at `/data` with `nofail`), the time zone, user **`ps5`** (uid 1000, groups `sudo`, `video`, `render`, ...)
   with your SSH key, the services (no apt timers), and **ROCm 7.2.4** from AMD's repository (the Ubuntu 24.04
   packages, pinned; no kernel driver: the PS5 kernel has `amdgpu` and KFD). DNS is static (`--dns`, default
   1.1.1.1 and 8.8.8.8): no systemd-resolved, to save RAM.
4. The password for `ps5`: it asks (or `--password-file FILE`). `sudo` needs it; SSH logins use your key.
5. The boot partition: the new kernel and initrd as `bzImage` and `initrd.img`, `cmdline.txt`, and from your boot files
   `vram.txt` (and `kexec.sh`, `lib/`, `ps5_autoloader/` if they are there).

This answers "how do I log in to a system without a screen and keyboard": the user, its password, the SSH key and the
SSH server are all set up on the PC before the first boot, and the network comes up by itself.

## 3.4 First boot

1. Power the PS5 off. **Unplug the ps5-linux drive** and plug the SSD into the same port (the rear USB-A port). With
   both plugged in, the loader takes the first drive it finds and you cannot tell which system starts.
2. Start Linux exactly as before (the same loader, started the same way). The TV shows the kernel messages and then a login prompt.
3. Find the console's address (your router's DHCP list, or log in on the TV and run `ip -br a`). The system sends the
   same DHCP client id as the ps5-linux image, so most routers hand out the address the console had before.
4. `ssh ps5@<ps5-ip>`. The new system has its own SSH host keys: if `ssh` warns that the host key changed, run
   `ssh-keygen -R <ps5-ip>` on the PC (and again whenever you switch between the two systems). Copy the repository
   onto the new system: `rsync -a ~/strata-ps5/ ps5@<ps5-ip>:/home/ps5/strata-ps5/` (from the PC). Then, on the console:

```sh
free -m                          # ~600 MiB used
systemctl --failed               # nothing
cat /proc/cmdline                # root=LABEL=ps5llm ... ttm.pages_limit=2621440 amdgpu.no_system_mem_limit=1
uname -r                         # 7.3.3
lsmod | grep amdgpu; ls -l /dev/kfd
/opt/rocm/bin/rocminfo | grep -m1 gfx1013
findmnt /data /boot/efi          # /data = the M.2 (after step 2)
swapon --show                    # /dev/zram0 1G
timedatectl                      # "System clock synchronized: yes" after a minute (Linux on the PS5 has no hardware clock: the time comes from NTP)
sudo apt update                  # once, before the first "apt install" (package lists are not kept on the SSD)
```

`qwen4.service` is enabled, but at boot it is skipped while `/data/build/q4/ps5/q4serve.sh` does not exist; step 7
puts it there and starts it.

## 3.5 The boot line

`cmdline.txt` on the SSD's FAT partition (`/boot/efi/cmdline.txt` on the running system), one line:

```
root=LABEL=ps5llm rw rootwait console=ttyTitania0 console=tty0 video=DP-1:1920x1080@60 mitigations=off idle=halt preempt=full amdgpu.gttsize=13200 cpufreq.default_governor=performance ttm.pages_limit=2621440 amdgpu.no_system_mem_limit=1
```

| Parameter | Why |
| --- | --- |
| `root=LABEL=ps5llm` | the SSD's root; the ps5-linux drive's is `ubuntu2604`, so the two are never confused |
| `amdgpu.gttsize=13200` | (our ps5-linux image had it, newer ones may not) the GPU may map up to ~12.9 GiB of system RAM |
| `cpufreq.default_governor=performance` | kernel 7.3.3 adds CPU clock scaling; this keeps every core at 3.2 GHz, as on 7.2.3 |
| `ttm.pages_limit=2621440` | lets the GPU use up to 10 GiB of RAM. The default is half the RAM (7.05 GiB): the int8 K/V at 256K was refused, and the GPU paused for seconds when the limit was near |
| `amdgpu.no_system_mem_limit=1` | the GPU compute driver's own system-memory limit (~12.4 GiB) counts the engine's page-locked RAM tier; without this the picture reader's GPU memory is refused although RAM is free |

To change it: `sudo nano /boot/efi/cmdline.txt`, keep one line, reboot (power off and on).

## 3.6 Going back, and kernel files

- **Back to the ps5-linux system:** power off, plug the ps5-linux drive back in instead of the SSD, start Linux.
  Nothing on that drive was changed. Both systems see the same `/data`.
- `install-kernel.sh` keeps the kernel that was on the FAT partition before its first run as `bzImage-prev`,
  `initrd.img-prev`, `cmdline-prev.txt` (once: later runs do not overwrite them). To boot it, rename those three to `bzImage`, `initrd.img`, `cmdline.txt` (from a PC, or from
  the running system in `/boot/efi`).
- A new kernel later: `make-kernel.sh`, then with the SSD in the PC, its root partition mounted at `/mnt/r` and the FAT
  partition at `/mnt/b`: `sudo linux/kernel/install-kernel.sh /mnt/r /mnt/b`.

## 3.7 If Linux does not find its root on the SSD

An initramfs prompt "Gave up waiting for root file system device" (on the TV) usually means the USB enclosure's UAS
mode. Put the SSD into a PC, edit `cmdline.txt` on its `PS5LLMBOOT` partition and add at the end of the line
`usb-storage.quirks=<vendor>:<product>:u` with your enclosure's USB id from `lsusb` (for the RTL9210:
`usb-storage.quirks=0bda:9210:u`).

## 3.8 Wi-Fi (off)

The system uses Ethernet. For Wi-Fi: `sudo rm /etc/modprobe.d/ps5llm-unused-hardware.conf`,
`sudo apt update && sudo apt install wpasupplicant`, write the network into
`/etc/wpa_supplicant/wpa_supplicant-wlp64s0f7.conf`, add a `.network` file for `wlp64s0f7` with `DHCP=yes` in
`/etc/systemd/network/`, `sudo systemctl enable wpa_supplicant@wlp64s0f7`, reboot. The PS5 Wi-Fi firmware
(`nxp/pcieuartiw620_combo_v1.bin`) comes with the ps5-linux image's `/lib/firmware`; copy it over if it is missing.

## What was tested

- **Kernel:** 3.1 builds this console's running kernel. `make-kernel.sh` was re-run from scratch twice on 10 Dec 2026:
  all downloads matched their SHA-256, and the result has the same `.config`, the same 519 modules and the same
  compiler as the kernel the console boots.
- **SSD system:** `build-ssd.sh` turns the commands that built this console's SSD on 9 Dec 2026 into one script, with two
  differences: ROCm comes from AMD's repository (the console's ROCm was copied from the ps5-linux system, where it had
  been installed the same way, [04](04-rocm.md)), and the user is created fresh (the console's was copied). On 10 Dec
  2026 the whole script ran onto a 40 GB disk image (a loop device) with the kernel from `make-kernel.sh`: partitions
  and labels as described, the loader, `bzImage`, `initrd.img` and `cmdline.txt` on the FAT partition, the modules, the
  user and its key, ROCm 7.2.4 with its compiler and `librocroller`, 11 GB used. The image then booted in a container
  (`systemd-nspawn`): SSH listening, the services enabled, DNS, ROCm and the server's Python modules in place (the two
  units that need real hardware, the root remount and the network wait, fail only in a container; on the console they
  run). What was not repeated: writing a real USB SSD with it and booting a PS5 from that SSD.
