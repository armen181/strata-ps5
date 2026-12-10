# 1. What you need, and the plan

## Hardware

| Item | What was used | Notes |
| --- | --- | --- |
| PS5 | standard PS5 (36 GPU compute units), already booting Linux | Linux comes from the [ps5-linux](https://github.com/ps5-linux) project. This guide does not cover the jailbreak or the first Linux install. |
| USB drive with the ps5-linux image | 32 GB USB flash disk | What you boot today. Steps 1-2 use it; afterwards it stays as a complete fallback. |
| USB SSD for the new system | 64 GB SATA M.2 SSD in a USB 3 enclosure (Realtek RTL9210) | Gets the minimal Linux of step 3. Any USB SSD of 32 GB or more; a flash stick works too but is slower to boot and to build on. |
| M.2 SSD in the PS5's expansion slot | 1 TB Phison E27T (DRAM-less), PCIe 4.0 | `/data`: the model (~70 GB with the converted files), the builds. The engine streams experts from it during every answer: a fast NVMe drive matters. |
| Network | Ethernet | The minimal system uses Ethernet only (Wi-Fi can be added, see step 3). |
| A PC | Linux with Docker and `sudo`, about 20 GB free | builds the kernel and the USB SSD; also your SSH client |

## The console as Linux sees it

| Item | Value |
| --- | --- |
| CPU | AMD Zen 2, 8 cores / 16 threads at 3.2 GHz |
| GPU | gfx1013 ("Cyan Skillfish", the BC-250's chip), 36 CUs, wave32, PCI ID `1002:13fc`, up to 2230 MHz with kernel 7.3.3 |
| RAM | 14.4 GiB visible to Linux, shared by CPU and GPU; 512 MiB VRAM carve-out (`vram.txt`) |
| GPU memory | about 7 GiB device memory; the rest of the model's working set is page-locked host RAM |
| M.2 | PCIe 4.0 x4, reads up to ~5.3 GB/s |

## The plan

```
 PC (Docker)                                  PS5
 ───────────                                  ───
 step 3: build Linux 7.3.3          ──────▶   boots the USB SSD: minimal Ubuntu 26.04, ROCm 7.2.4,
         build the USB SSD system              user ps5, SSH, qwen4.service
                                               /home/ps5/        ~/compat, the gfx1013 rocBLAS (step 4)
                                               /data = internal M.2 (step 2)
                                                 /data/build/q4/   engine, picture reader, scripts (steps 5, 7)
                                                 /data/models/     the model files (step 6)
```

1. **M.2 as `/data`** (step 2), from the ps5-linux system you boot today.
2. **The new system on the USB SSD** (step 3): built on the PC, booted on the PS5 in place of the ps5-linux drive.
   It is the ps5-linux userland without a desktop: ~600 MiB RAM used at idle instead of ~1.2 GiB, and the newer
   kernel 7.3.3 with a GPU address-translation fix and full GPU clocks.
3. **ROCm, engine, model, service** (steps 4-7) on the PS5, over SSH.

Everything the model needs is on the M.2; the USB SSD holds only the system. Both systems (ps5-linux drive and the
SSD) see the same `/data`, but never run the server from both: boot one drive at a time.

## Security

- The boot line has `mitigations=off` (as the ps5-linux image): keep the console on a trusted network.
- The server runs with `--lan-open` by default: no API key. Use `--lan` to require a key (step 7).
- The SSD system allows SSH logins as `ps5` with your key or its password; root logins are off.

## Get this repository onto the PC and the console

```sh
git clone <this repository> ~/strata-ps5                          # on the PC
rsync -a ~/strata-ps5/ ps5@<ps5-ip>:/home/ps5/strata-ps5/         # onto the ps5-linux system, for step 2
```

Step 3 builds a new system with its own `/home`: copy the repository again after its first boot (3.4). The steps on the
console use `~/strata-ps5` and copy what they need to `/data/build/q4`.
