# Moving `/data` to a faster M.2 (plan, 12 November 2026)

## Why

Exact decode (every expert computed) is limited by how fast the M.2 reads random 2 MB expert blobs across the whole
50 GB expert file. The current drive is a **DRAM-less Phison E27T**. Measured today (`nvme_readbench`, O_DIRECT,
random 2 MiB reads, `experts.bin`):

| Span read | 4 threads | 16 threads |
| --- | ---: | ---: |
| first 8 GB | 4.90 GB/s | 5.97 GB/s |
| whole 50 GB (the real pattern) | 4.64 GB/s | 4.63 GB/s |

Exact decode already averages 4.77 GB/s (832 MB per 174.6 ms window), i.e. all of it. Round 1's 6.64 GB/s was a
5 GiB span. The SSD sits behind the southbridge's PCIe 4.0 x4 link, which carries about 7.0 GB/s (round 1: 6.64 GB/s
is ~95% of it), so there is ~2.3 GB/s (+49%) of link left unused.

A drive with its own DRAM keeps its whole mapping table on board, so full-span random reads should stay near its
sequential speed, up to the link. Expected (estimate, to be confirmed on the new drive): **6.3-7.0 GB/s** on the
50 GB span, i.e. exact decode about **15.5 → 20-21 t/s**, with no change to the model or its arithmetic.

The internal PS5 SSD could fill the same headroom in principle (it shares the same link), but Linux has no driver for
its controller (Sony CXD90062GG, Marvell 88SS1098-based "Zao", not a standard NVMe device), it holds the encrypted PS5
system software, and the native-PS5 file path reads only 0.7-1.7 GB/s. A DRAM M.2 reaches the same link limit alone.

## 1. The drive

| Requirement | Why |
| --- | --- |
| **Has a DRAM cache** (check the spec sheet: "DRAM" / "LPDDR4" cache, not "HMB" / "DRAM-less") | the point of the change |
| PCIe 4.0 x4 NVMe, M.2 2280 | the PS5 slot; PCIe 5.0 drives work but run at 4.0 |
| Fits the PS5 slot with its heatsink (Sony: total height at most 11.25 mm) | buy the heatsink version or add a thin one |
| 1 TB or 2 TB | 138 GB used today; 1 TB is enough |

Examples with DRAM: Samsung 990 Pro, WD Black SN850X, SK hynix Platinum P41, Kingston KC3000 / Fury Renegade,
Crucial T500. **Not** these (DRAM-less): WD SN770/SN580, Samsung 990 EVO, Crucial P3/P3 Plus, Kingston NV2/NV3.

## 2. Copy the data (new drive in a USB enclosure first; the old M.2 stays untouched as the backup)

The PS5 has one M.2 slot, so the copy goes through USB. The Ugreen enclosure (10 Gb/s, UAS) works on the front
USB-C port; writes measured 223 MB/s there, so 138 GB takes about 10-15 minutes. Every step that writes runs only
after the user confirms the device name.

1. Put the new drive in the enclosure, plug it into the front USB-C, and list the drives:
   `lsblk -o NAME,SIZE,MODEL,TRAN,MOUNTPOINTS`. The new drive shows up as `sdX` with `TRAN usb` and its model name.
   **The old M.2 is `nvme0n1` and must not be touched.** Stop if the size/model does not match the new drive.
2. Partition it like the old one (GPT, one partition from sector 2048, type Linux filesystem, name `ps5-data`):
   `sudo sgdisk --zap-all /dev/sdX && sudo sgdisk -n 1:2048:0 -t 1:8300 -c 1:ps5-data /dev/sdX`
3. Make the file system with the same label: `sudo mkfs.ext4 -L ps5-data-new /dev/sdX1`
   (a temporary label, so two `ps5-data` labels never exist at once; it is renamed in step 6).
4. Copy, with the server stopped (no writes during the copy):
   `sudo mount /dev/sdX1 /mnt/new && sudo rsync -aHAX --info=progress2 /data/ /mnt/new/`
5. Check: `sudo rsync -aHAXn --checksum /data/models/ /mnt/new/models/` must list nothing, and
   `du -sx /data /mnt/new` must agree.
6. Rename the label and unmount: `sudo umount /mnt/new && sudo e2label /dev/sdX1 ps5-data`.

## 3. Swap

Power the console off fully (not rest mode), unplug the enclosure, take the old M.2 out of the slot, put the new
drive in its place. **Keep the old drive**: it is the rollback.

## 4. First boot

1. Boot Linux from the USB stick as usual. The fstab line `LABEL=ps5-data /data ext4 defaults,nofail 0 2` mounts the
   new drive at `/data` with no change.
2. `lsblk -f` and `df -h /data` show the new drive with ~138 GB used.
3. If the PS5 OS ever shows a prompt to format the M.2: **decline** (`CRITICAL_M2_PS5_STORAGE.md`). The layout is
   the same as the old drive's, which the PS5 OS accepts without a prompt.

## 5. Measure

1. `nvme_readbench /data/models/qwen38-iq3-s/contiguous-pack/experts.bin 50000000000 2097152 4 16`
   — success if ≥ 6.3 GB/s at 16 threads (old drive 4.63).
2. Exact decode, `xG.json`, `p8k`, 1,000 tokens, seeds 7 and 13 (old: 15.57 / 15.32 t/s, thinking 13.29 / 13.75).
   Same text expected (exact mode), so the speed change is clean.

## 6. Rollback

Swap the old drive back in. Nothing on it was changed.
