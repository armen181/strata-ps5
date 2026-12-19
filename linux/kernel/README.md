# Linux 7.3.3 for the PS5

`make-kernel.sh` (PC, Docker) downloads Linux 7.3.3 and ps5-linux-patches `da36fbe` (`linux.patch`, `.config`,
`ps5_vcn.bin`), checks their SHA-256, applies them and `gfx1013-runlist-flush.patch`, and builds the kernel
(`build-kernel.sh` in `debian:trixie`) and the initrd (`build-initrd.sh` in `ubuntu:26.04`). It has two variants,
chosen by the console's firmware (see the TMR note below): `--tmr` (default, Option B, firmware > 7.x, adds
`ps5-tmr-reclaim.patch`) and `--no-tmr` (Option A, firmware <= 7.x, leaves it out). `install-kernel.sh` puts the
result onto the SSD. Guide: [docs/03-linux-ssd.md](../../docs/03-linux-ssd.md).

`gfx1013-runlist-flush.patch`: an opt-in rebuild of the compute runlist after every KFD/SVM map and unmap on gfx1013
(module parameter `ps5_gfx1013_runlist_flush`: 0 off, 1 unmap, 2 map, 3 both; the SSD system sets 3). Written for
7.2.3 ([archive/docs/03-gpu-driver.md](../../archive/docs/03-gpu-driver.md)), applies to 7.3.3 with offsets.

## TMR Memory Reclaim Patch

`ps5-tmr-reclaim.patch`: from [VivaLaVent/ps5-bazzite-deck](https://github.com/VivaLaVent/ps5-bazzite-deck) at `e6361c1`
(GPL-2.0-only). PS5 early-boot memory reclaim: reads the loader's preserved HPSM TMR table after the E820 import,
validates it against the known retail loader layouts and releases the reserved DRAM around the protected TMR ranges
(base/Slim: the 16 MiB-1 GiB window; Pro: the DDR5 windows) before memblock initialization. Unrecognized or invalid
tables keep the loader's conservative map. Matches the ps5-linux loader's E820 handoff (`shellcode_hv/boot_linux.c`).

**Firmware caveat — match the build to the console.** The patch only pays off on newer firmware. Measured: on
firmware <= 7.x (e.g. 5.5) with linux-loader 2.5 the unpatched kernel gives `MemTotal: 7991984 kB`, while the patched
one drops to `7053064 kB`; on firmware > 7.x (e.g. 13.x) with a recent loader it is the other way round and the patch
reclaims the window back. So build **Option A** (`--no-tmr`, no patch) for firmware <= 7.x + linux-loader 2.5, and
**Option B** (`--tmr`, default, with the patch) for firmware > 7.x + a recent loader.

### Overview

| Build | Firmware | linux-loader | `MemTotal` | Result |
| --- | --- | --- | --- | --- |
| Option A (no TMR patch) | <= 7.x | 2.5 | 7991996 kB | ✅ full ~8 GB |
| Option A (no TMR patch) | <= 7.x | recent | 7053044 kB | ⚠️ ~1 GB less |
| Option B (TMR patch) | <= 7.x | 2.5 | 7053044 kB | ⚠️ ~1 GB less |
| Option B (TMR patch) | <= 7.x | recent | 7053044 kB | ⚠️ ~1 GB less |
| Option B (TMR patch) | > 7.x | recent | 7991604 kB | ✅ full ~8 GB |

Full ~8 GB comes from **Option A on firmware <= 7.x with linux-loader 2.5**, or
**Option B on firmware > 7.x with a recent loader** (since ~22 Oct 2026)

Every other measured pairing loses ~1 GB!

ℹ️ This was tested wit Firmware 5.5 and 13.40 only! The firmware boundaries inside the table came from the linux loader release notes.

The following command was used to get the MemTotal values:

```sh
grep '^MemTotal:' /proc/meminfo
```

### Verifying the patch

The patch logs every decision at boot; check with:

```sh
dmesg | grep -i "ps5: TMR"
```

**Reclaim applied** — the HPSM table validated and the reserved window was released (full ~8 GB, `net RAM change 930 MiB`):

```
[    0.000000] ps5: TMR: table at 0x62a21000, 13 active, base/Slim
[    0.000000] ps5: TMR: protected [0x1e260000-0x20300000)
[    0.000000] ps5: TMR: protected [0x20600000-0x22610000)
[    0.000000] ps5: TMR: protected [0x1a440000-0x1b0f0000)
[    0.000000] ps5: TMR: protected [0x1d980000-0x1d990000)
[    0.000000] ps5: TMR: protected [0x64000000-0x64800000)
[    0.000000] ps5: TMR: protected [0x60000000-0x605f0000)
[    0.000000] ps5: TMR: protected [0x60800000-0x60c00000)
[    0.000000] ps5: TMR: protected [0x70000-0xa0000)
[    0.000000] ps5: TMR: protected [0x7f9d0000-0x80000000)
[    0.000000] ps5: TMR: protected [0x7f9d0000-0x7fd90000)
[    0.000000] ps5: TMR: protected [0x62fe0000-0x633e0000)
[    0.000000] ps5: TMR: protected [0x7fff0000-0x80000000)
[    0.000000] ps5: TMR: protected [0x62800000-0x64000000)
[    0.000000] ps5: TMR: reclaim: candidate release 1007 MiB, net RAM change 930 MiB
```

**Reclaim not applied** — the table was rejected and the conservative window is kept; nothing is released. On a loader that exposes the window as RAM this is ~930 MiB *less* memory (the ⚠️ rows above — match the Option and loader):

```
[    0.000000] ps5: TMR: HPSM table rejected: fixed anchor TMR missing
[    0.000000] ps5: TMR: conservative window retained
[    0.000000] ps5: TMR: reclaim: candidate release 0 MiB, net RAM change -930 MiB
```

If the command prints **nothing**, the TMR patch is not in the running kernel (an Option A build, or another kernel was booted).
