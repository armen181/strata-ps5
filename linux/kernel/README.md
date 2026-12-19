# Linux 7.3.3 for the PS5

`make-kernel.sh` (PC, Docker) downloads Linux 7.3.3 and ps5-linux-patches `da36fbe` (`linux.patch`, `.config`,
`ps5_vcn.bin`), checks their SHA-256, applies them, `gfx1013-runlist-flush.patch` and `ps5-tmr-reclaim.patch`, and
builds the kernel
(`build-kernel.sh` in `debian:trixie`) and the initrd (`build-initrd.sh` in `ubuntu:26.04`).
`install-kernel.sh` puts the result onto the SSD. Guide: [docs/03-linux-ssd.md](../../docs/03-linux-ssd.md).

`gfx1013-runlist-flush.patch`: an opt-in rebuild of the compute runlist after every KFD/SVM map and unmap on gfx1013
(module parameter `ps5_gfx1013_runlist_flush`: 0 off, 1 unmap, 2 map, 3 both; the SSD system sets 3). Written for
7.2.3 ([archive/docs/03-gpu-driver.md](../../archive/docs/03-gpu-driver.md)), applies to 7.3.3 with offsets.

`ps5-tmr-reclaim.patch`: from [VivaLaVent/ps5-bazzite-deck](https://github.com/VivaLaVent/ps5-bazzite-deck) at `e6361c1`
(GPL-2.0-only). PS5 early-boot memory reclaim: reads the loader's preserved HPSM TMR table after the E820 import,
validates it against the known retail loader layouts and releases the reserved DRAM around the protected TMR ranges
(base/Slim: the 16 MiB-1 GiB window; Pro: the DDR5 windows) before memblock initialization. Unrecognized or invalid
tables keep the loader's conservative map. Matches the ps5-linux loader's E820 handoff (`shellcode_hv/boot_linux.c`).
