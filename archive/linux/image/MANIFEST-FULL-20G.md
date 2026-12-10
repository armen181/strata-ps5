# Release manifest — Strata minimal PS5 image

Generated: 2026-11-06
Builder host: CachyOS, Linux 7.2.6-1-cachyos, x86_64
Build method: `ps5/iso/build.sh` (Route A: strip the recorded Ubuntu image)
Source image: `~/Downloads/ps5-ubuntu2604-current.img.xz`

## Source

| Item | Value |
| --- | --- |
| Compressed source | 2,044,929,156 bytes |
| Source SHA-256 | `06abb74e5f79a9544b90885ed424e2f59a1e1023af6575bc1c217a12e4590932` |
| Uncompressed | 12,582,912,000 bytes |
| GPT disk GUID | `6aae1637-16c8-459f-85f7-dc6c22e7faca` |
| p1 root | LBA 1,024,000..24,573,951, Linux filesystem, GUID `c11da9ee-8645-4e8e-9271-cd33fe54291e` |
| p2 ESP | LBA 2,048..1,023,999, EFI System, GUID `1e1f8154-deec-47bc-bebc-8b2aac50bb64` |
| Root label / UUID | `ubuntu2604` / `3ec35dde-c387-4e5a-b814-18556300989b` |
| ESP label / serial | `boot` / `BBB3-C28F` |

The source root partition and ESP were verified byte-for-byte against the
compressed image: ESP SHA-256 `f73f081b1a88b99201fc0cbb3b82f4ea8025a2e95dea152bf9892d9a467dbadf`;
root partition SHA-256 `060643141449f56b2e6909470ac18ce12019f13907bbb51e0d3f8c5604308f29`.

## Output layout

| Item | Value |
| --- | --- |
| Raw image size | 21,474,836,480 bytes (20 GiB) |
| p2 ESP | 1 MiB offset, 523,239,424 bytes (499 MiB), label `boot` |
| p1 root | 500 MiB offset, 20,950,531,584 bytes, label `ubuntu2604` |
| Root filesystem | ext4, 5,114,875 blocks of 4096 bytes, UUID `3ec35dde-c387-4e5a-b814-18556300989b` |
| Used / free | 3,334,370 / 1,780,505 blocks (12.72 GiB used, 6.79 GiB free) |
| Boot cmdline | `root=LABEL=ubuntu2604 rw rootwait console=ttyTitania0 console=tty0 video=DP-1:1920x1080@60 mitigations=off idle=halt preempt=full amdgpu.gttsize=13200` |
| ESP bzImage | 13,116,416 bytes, SHA-256 `7076f1d43d5943d76747ceeff813c60f5126896130cf571ec2599b8720912895` |
| ESP initrd.img | 28,234,328 bytes, SHA-256 `6d8edc57ab04409e7dfc0c53ce023e3f34d13c2700c66c9206a072473e4fc537` |
| Root /boot/initrd.img-7.2.3 | restored to the source image's known-good initrd, same SHA-256 as the ESP |
| Output ESP SHA-256 | `b43eb64694fc961e2884279dbff170bef180d9854acb58d9e9cec2e876fa9b71` (source ESP `f73f081b...`; only `cmdline.txt` changed) |

`grow-rootfs.service` expands p1 and the ext4 filesystem to fill the 28.4 GiB
USB on first boot.  The source GPT GUIDs and the ESP contents are preserved.
**The M.2 is not touched:** `/data` is mounted by `LABEL=ps5-data` and is never
formatted or repartitioned; the existing model files remain in place.

## Software

| Part | Version |
| --- | --- |
| Ubuntu | 26.04.1 LTS (Resolute Raccoon) |
| Kernel | `linux-ps5` 7.2.3, vermagic `7.2.3 SMP preempt mod_unload modversions` |
| ROCm | 7.2.4 (`repo.radeon.com/rocm/apt/7.2.4 noble main`) |
| rocBLAS | 5.2.0.70204-93~24.04 (distribution) + community gfx1013 5.8 build in `/home/ps5/opt/rocblas-gfx1013` |
| hipBLASLt | 1.2.2.70204-93~24.04 |
| rocSOLVER | 3.32.0.70204-93~24.04 |
| comgr | 3.0.0.70204-93~24.04 |
| rocroller | `/opt/rocm/lib/librocroller.so.1.0.0` (82,804,696 bytes) |
| Mesa / Vulkan | 26.0.8 / vulkan-tools 1.4.341.0 |
| Python | 3.14.4 |
| Strata server tree | copied from the working console `/home/ps5/Strata` (`f3ce020` tree) |
| Engine | **not included**; tested separately as 0.1.55, SHA-256 `3f856a830932de169bccf97a53a8f08e6bd5becfd6b213844e5072319a4b9142` |
| Model | **not included** |

## Package accounting

| Item | Value |
| --- | --- |
| Source installed packages | 1,597 |
| Final installed packages | 928 |
| Explicit purge entries | 520 in `purge.list` + 36 in `purge-extra.list` |
| Total removed | 669 packages (explicit entries plus the dependency cascade) |
| Final `Installed-Size` | 9,840.0 MiB |
| Root filesystem used | 12.72 GiB |

The exact lists are `manifest/source-packages.tsv`, `manifest/purge.list`,
`manifest/purge-extra.list`, `manifest/keep.list`, `manifest/final-packages.tsv`
and `manifest/final-manual.list`.

## Runtime files carried in `runtime/`

| File | SHA-256 |
| --- | --- |
| `home/ps5/opt/rocblas-gfx1013/lib/librocblas.so.5.8` | `1e9d4ddb422056cfd67edb5ef6b6f6d005717ede5a2dabba5b7b016c602e1873` |
| `.../rocblas/library/gfx1013/Kernels.so-000-gfx1013.hsaco` | `7678825da158f5c3aba648d52acdc1c65bfe451405d815cfaafb4a0ebc008c36` |
| `.../rocblas/library/gfx1013/TensileLibrary_gfx1013.dat` | `b9270e890e92b8c0539a4407b202726f97dbeaf676d844e77e576818915da3a7` |
| `lib/modules/7.2.3/updates/ps5-q38/amdgpu.ko` | `314817fc5549eb5d7ebe5191784aa17f3558b08286039d68237373b722cdcb0b` |
| `lib/firmware/nxp/pcieuartiw620_combo_v1.bin` | `e2bfa2816fec792b60f574c96a1971cbe14a2edc88fb74eccda3a58861baec1a` |
| `home/ps5/compat/libicudata.so.74.2` | `ddbb3718b8bd9cbd780e5ab08b4503c30a6c4fa0706ebe5d074ed6b596c1714e` |
| `home/ps5/compat/libicuuc.so.74.2` | `7560aadde38e5f4237a47a1ddd5891f9b36768a77a60faae30beee003ac01901` |
| `home/ps5/compat/libxml2.so.2.9.14` | `209e941be9eb2eb9ab36caaa0b81d1c6b36c8f5d7268c24f19e81039137e6485` |

The custom rocBLAS tree is 43 MiB, `compat` is 34 MiB, the patched
`amdgpu.ko` is 35.2 MiB and the IW620 firmware is 489 KiB.

## Validation

- `e2fsck -fn` on the root filesystem: clean (72,682 inodes, 0.2% non-contiguous).
- Setuid/setgid modes were restored from the live console list after the
  rootless extraction; `debugfs` confirms `04755` on `sudo`, `passwd`, `mount`,
  `02755` on `ssh-agent`, `04754` on the D-Bus launch helper, and `02775` on
  `/var/mail`.
- whoopsie's directories were normalized after its group was removed:
  `/var/crash` is `1777 root:root` and `/var/metrics` is removed.
- GPT primary header CRC, backup header, backup entry array and partition
  bounds: checked by `validation/validate_image.sh`.
- ESP FAT read with mtools; `bzImage`, `initrd.img`, `cmdline.txt`, `vram.txt`
  and `kexec.sh` present; cmdline contains `root=LABEL=ubuntu2604` and
  `console=ttyTitania0`.
- Root ext4 UUID/label and embedded partition hashes verified against the
  built files.
- `validation/validate_runtime.sh`: PASS — users, packages, removed services,
  kernel modules, firmware, ROCm libraries, Python import, sshd config and
  `strata.service` all pass.
- Engine smoke test in the built root (engine copied in temporarily, then
  removed): `ldd` resolved every ROCm library through
  `/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib`;
  `strata --version` printed `strata 0.1.55`.
- `modinfo -k 7.2.3 -n amdgpu` selects `updates/ps5-q38/amdgpu.ko`; the stock
  module remains at the kernel path as a fallback.

### Not tested

- **No boot on the PS5.** The console is the source system and was not
  rebooted.  The GPT, ESP, kernel, initrd and module set are the source
  image's unchanged pieces; the first console boot is the remaining check.
- The 2026-11-04 `amdgpu` runlist module is a candidate, not a fully
  qualified driver.  Rollback: remove `updates/ps5-q38/` and
  `/etc/modprobe.d/ps5-q38-runlist.conf`, then `depmod -a 7.2.3`.
- Top-4 routing is the measured fast configuration but is an opt-in test
  switch, not a fully qualified default.
- The image is **private**: it contains the build host's public key and the
  a known password.  It must not be published as-is.

## Artifact hashes

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `strata-ps5-minimal.img.xz` | 4,625,163,404 bytes (4.31 GiB) | `857b2a285e8f9dc3633f5cdff1430534229c58248d0734f7e5b99f0f0ca3848b` |
| `strata-ps5-minimal.img` (raw, produced by `xz -dc`) | 21,474,836,480 | `8d12ece6249f69d48d39267e283a2e71e08a02a75be397104d026db7ed2e04d0` |

The raw 20 GiB file is not stored separately because the shared `/home` volume
is nearly full.  Recreate it with `xz -dc strata-ps5-minimal.img.xz >
strata-ps5-minimal.img`; the compressed file was tested with `xz -t`, and
decompressing it and hashing the stream reproduces the raw image hash exactly.  The raw image itself was
validated by `validation/validate_image.sh` (GPT, ESP, ext4, embedded
partition hashes).  The final checks in
`validation/evidence/image-validation-final.txt`, `runtime-validation.txt` and
`engine-test.txt` all pass, and both `.sha256` files verify with
`sha256sum -c`.

## Flashing

Write the raw `.img` (or the `.xz` after `xz -dc`) to the USB stick that the
PS5 boots, for example:

```sh
xz -dc strata-ps5-minimal.img.xz | sudo dd of=/dev/sdX bs=4M status=progress conv=fsync
```

Double-check `/dev/sdX` before writing.  The image keeps the ESP at p2 and the
root at p1; the existing PS5 loader reads the same layout.  On first boot
`grow-rootfs` expands the root to the stick's full size.
