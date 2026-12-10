# PS5 64GB USB SSD — can it help IQ3_S 40/400?

8 November 2026. Assessment after the user connected a 64GB SSD.

## Device

| Item | Value |
| --- | --- |
| Device | `/dev/sdb`, `E2M2 64GB`, 57.6 GB |
| Link | USB 3.2 Gen2, 10 Gbps (`lsusb -t`: Bus 004, 10000M, UAS) |
| Bridge | Realtek RTL9210 M.2 NVMe adapter |
| Filesystem | none; unformatted and unmounted |
| Internal data disk | `/dev/nvme0n1`, 931.5 GB, PCIe, mounted at `/data` |

The external link is 10 Gbps, so its theoretical ceiling is ~1.25 GB/s and its
real sequential read is expected around 0.9–1.0 GB/s. The internal NVMe measured
**3.0 GB/s** direct sequential read (4 GiB in 1.435 s). The external SSD is
therefore ~3× slower than the internal data disk. Raw `/dev/sdb` reads require
root; the service user has no passwordless sudo, so the external device could
not be benchmarked directly without formatting/mounting or admin access.

## What IQ3_S needs

- 128K app-default long run: **17.40 t/s**, **227.9 MB/token**, 3.94 GB/s.
- 40 t/s at 227.9 MB/token needs **9.12 GB/s**; at the measured 3.94 GB/s it
  needs **100 MB/token**.
- The measured device ceiling is ~4.8 GB/s. The limit is bytes/token and RAM
  cache, not free disk capacity.
- 400 prefill at 128K is GTT/RAM-limited: the 16K LM buffer (1.118 GB) plus the
  5.93 GB base exceeds the 6.606 GB GTT ceiling; the 8K LM fails the additive
  RAM reserve. The SSD cannot add GTT or RAM.
- At 32K the stage-once prefill is GPU-compute-bound (271–400 t/s depending on
  the expert cap), not disk-bound; the SSD does not help.

## Verdict

The 64GB USB SSD is **not a path to 40 decode or 400 prefill** for IQ3_S:

1. It is slower than the internal NVMe, so moving the active model/pack to it
   would reduce read speed.
2. A second read stream could add at most ~1 GB/s (aggregate ~4.9 GB/s), still
   far below the 9.12 GB/s needed at 227.9 MB/token. It could help only after
   bytes/token falls to ~120 MB, which is a RAM/cache change, not disk.
3. It cannot add GTT or RAM, so it cannot fix the 128K prefill admission or the
   expert-cache limit.
4. It is useful for **capacity, backups and evidence**, not for the 40/400
   target. It is also too small for both IQ3_S shards (52 GB + 27 GB = 79 GB);
   it could hold one shard or the ~35 GB expert pack, but at lower speed.

If the user wants, the SSD can be formatted/mounted and a dual-read prototype
tested, but the measured link speed caps the expected gain well below 40/400.


---

## Measured dual-drive test (8 November, later)

The SSD was formatted ext4 and mounted at `/mnt/ssd64` (54 GB free). The
47 GB `experts.bin` copy was started to test a second read source:

- **Write speed: ~38 MB/s.** 34 GB copied in ~15 minutes; the copy was stopped.
- Raw `O_DIRECT` reads on `/dev/sdb` and on the mounted file both fail with
  `Invalid input` on this USB bridge.
- Internal NVMe: **2.9 GB/s** sequential direct read; 8 MB random reads 2.8 GB/s.
- The external device is therefore ~75x slower on writes than the internal
  NVMe, despite the 10 Gbps USB link. A full 47 GB copy would take ~20+ minutes,
  and its random read path is unverified/slower.

**Conclusion: the 64 GB SSD cannot serve as a fast second expert-read device.**
At 38 MB/s it adds at most ~0.04 GB/s, negligible against the 9.12 GB/s needed
for 40 t/s at 128K/227.9 MB per token. It also cannot add GTT/RAM for the 128K
prefill admission. It is formatted and empty at `/mnt/ssd64`; it can be used for
slow backups/evidence, not for 40/400. The IQ3_S 128K service is unchanged.
