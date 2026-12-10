# CRITICAL: PS5 M.2 SSD policy — Linux data storage

Date: 2026-11-01
Console: PS5, gfx1013, Ubuntu 26.04 Linux on USB

## Verified working layout

| Device | Role |
|---|---|
| `/dev/sda1` (32 GB USB, ext4 `ubuntu2604`) | Linux root — boots Linux |
| `/dev/sda2` (32 GB USB, FAT32 `boot`) | Linux boot files, kernel, initramfs, `cmdline.txt` |
| `/dev/nvme0n1p1` (1 TB M.2, ext4 `ps5-data`) | **Linux data storage mounted at `/data`** |

Verified 2026-11-01:

- `/data` is mounted read/write and writable by user `ps5`.
- The PS5 OS boots **without asking to format the M.2** with this layout.
- The M.2 has ~870 GB free.

## Absolute rules

1. **The M.2 is Linux data storage, not the Linux root.** Linux boots from the USB.
2. **Do not format, repartition, or run `m2_init`/`m2_install` on the M.2 again.**
   The current layout is the one the PS5 OS accepts.
3. **Do not accept any PS5 format prompt for the M.2.** If it appears, stop and
   report; it should not appear with this layout.
4. Do not change the USB boot cmdline away from:
   ```
   root=LABEL=ubuntu2604
   ```
5. Keep the `/data` fstab entry:
   ```
   LABEL=ps5-data /data ext4 defaults,nofail 0 2
   ```
   `nofail` keeps the USB booting even if the M.2 is absent.

## What the M.2 can and cannot do

- It **can** store Linux files, models, datasets, and build trees at `/data`.
- It **cannot** be used by the PS5 OS for games or PS5 storage; it is ext4 Linux
  data. The PS5 OS only needs to boot without prompting, which it does.
- It must **not** be used as the Linux root. The USB remains the root.

## Forbidden commands

```bash
sudo ./m2_init
sudo ./m2_install.sh ...
sudo mkfs.ext4 /dev/nvme0n1*
sudo parted /dev/nvme0n1 ...
```

Do not add any other `/dev/nvme0n1*` mount to `/etc/fstab`.

## Current model/build work

- llama.cpp Vulkan is being built in `/data/build/llama.cpp-bc250`.
- Qwen3.5 9B Q4_K_M is being downloaded to
  `/data/models/Qwen3.5-9B-Q4_K_M.gguf` (5.29 GiB).
- The 14 GB RAM limit still applies; the M.2 only solves storage, not memory.
