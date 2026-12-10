# 1. What you need

## Hardware

| Item | What was used | Notes |
| --- | --- | --- |
| PS5 | a standard PS5 with 36 GPU compute units, already booting Linux | The Linux image comes from the [ps5-linux](https://github.com/ps5-linux) project. This guide does not cover the jailbreak or the Linux install. |
| USB stick for Linux | 32 GB "Flash Disk" | Linux boots from it. Root `ext4` label `ubuntu2604`, boot FAT32 label `boot`. |
| M.2 SSD | 1 TB Phison E27T (DRAM-less), PCIe 4.0 x4 | Holds the models (about 140 GB used). **A drive with its own DRAM cache should be faster** (estimate, not measured): [background/QWEN38_IQ3_S_REBUILD_40_350_2026-11-10.md](background/QWEN38_IQ3_S_REBUILD_40_350_2026-11-10.md) and `console/n12-exact/M2_MIGRATION_PLAN.md`. |
| Network | Ethernet | The PS5 port behaved like 100 Mbit/s here: downloads ran at about 11 MB/s. A 70 GB model takes about 2 hours. |
| A PC | Linux, with SSH | for copying this repository to the console |

Not useful: a cheap 64 GB USB SSD. It measured 38-90 MB/s, far too slow for streaming experts
([background/PS5_64GB_SSD_ASSESSMENT_2026-11-08.md](background/PS5_64GB_SSD_ASSESSMENT_2026-11-08.md)).

## The console as Linux sees it

| Item | Value |
| --- | --- |
| CPU | AMD Zen 2, 8 cores / 16 threads, AVX2 (no AVX-512) |
| GPU | gfx1013 ("Cyan Skillfish", the BC-250's chip), 36 CUs, wave32, PCI ID `1002:13fc` |
| RAM seen by Linux | 14.4 GiB, shared by CPU and GPU; zram swap 7 GiB |
| GPU memory HIP can allocate | about 7.0 GiB (device limit 7,218 MiB) |
| VRAM carve-out | 512 MiB (`vram.txt` = `0x20000000` on the boot partition) |
| OS | Ubuntu 26.04.1, kernel `linux-ps5` 7.2.3 (PS5 patch snapshot `a3e68466`) |
| Kernel command line | includes `root=LABEL=ubuntu2604`, `mitigations=off`, `amdgpu.gttsize=13200` |
| M.2 link | PCIe 4.0 x4; reads up to about 5.3 GB/s on this drive |

`mitigations=off` costs security. Keep the console on a trusted network.

## Before you start

- SSH works: `ssh ps5@<ps5-ip>`. The Linux user is `ps5` in every script.
- `/data` will be the M.2 (step 2). Scripts write builds to `/data/build` and models to `/data/models`.
- Free space: about 200 GB for both Qwen3.8 models, their packs and the builds.
- Stop the desktop to give the model more RAM (until the next restart): `sudo systemctl stop gdm`.
- Have a way back: you can always power the console off and boot the PS5 OS without the USB stick.

## Get this repository onto the console

From your PC:

```sh
git clone <this repository> strata-ps5
rsync -a strata-ps5/ ps5@<ps5-ip>:/home/ps5/strata-ps5/
```

The later steps copy folders from `/home/ps5/strata-ps5` to their places under `/data/build`.
