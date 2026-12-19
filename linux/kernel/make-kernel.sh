#!/bin/bash
# Build the PS5 kernel used by this setup on a Linux PC with Docker: Linux 7.3.3 + ps5-linux-patches da36fbe (its
# linux.patch, .config and ps5_vcn.bin) + gfx1013-runlist-flush.patch and ps5-tmr-reclaim.patch from this folder.
# Every download is checked against the SHA-256 it had when this setup was built (9 Dec 2026).
#
#   ./make-kernel.sh [WORKDIR]          default WORKDIR: /var/tmp/ps5-kernel  (needs ~12 GB free; 15-40 min)
#
# Result: WORKDIR/staging/boot/{vmlinuz,initrd.img,config,System.map}-7.3.3 and WORKDIR/staging/lib/modules/7.3.3.
# Install it with install-kernel.sh (on the SSD, from the PC) - see README.md.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=${1:-/var/tmp/ps5-kernel}
KVER=7.3.3
PATCHES=da36fbe45f741faad19d9878c648682883d21ae0           # github.com/ps5-linux/ps5-linux-patches, 2026-12-09
RAW=https://raw.githubusercontent.com/ps5-linux/ps5-linux-patches/$PATCHES

sha() { echo "$1  $2" | sha256sum -c --quiet - || { echo "checksum mismatch: $2" >&2; exit 1; }; }
get() { if [ ! -s "$2" ]; then curl -sfL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; fi; }

command -v docker >/dev/null || { echo "needs docker" >&2; exit 1; }
mkdir -p "$W/ps5-linux-patches/firmware/amdgpu"
cd "$W"
echo "== sources into $W"
get https://cdn.kernel.org/pub/linux/kernel/v7.x/linux-$KVER.tar.xz linux-$KVER.tar.xz
sha 79c66dde66cd96877fcde8f7d36aec946b1f423d2b97b5a7b1751b75c764f3d1 linux-$KVER.tar.xz
get $RAW/linux.patch linux.patch
sha 5071564d77d245965f3c9b6322462e957e2aca1e4a96ed5840bf103a41c24ef5 linux.patch
get $RAW/.config ps5.config
sha 21fb16d28f86ee7d95ca9d265098c07c925a23168ad47619be8a8d0d095c22cc ps5.config
get $RAW/firmware/amdgpu/ps5_vcn.bin ps5-linux-patches/firmware/amdgpu/ps5_vcn.bin
sha bbd15ab65e76178c2918e8224b6ab4ab1711f1b59d935ee131ab188a9712e596 ps5-linux-patches/firmware/amdgpu/ps5_vcn.bin

echo "== unpack and patch"
rm -rf linux-$KVER
tar xf linux-$KVER.tar.xz
# ps5-tmr-reclaim.patch: from VivaLaVent/ps5-bazzite-deck @ e6361c1 (2026-12-18),
# kernel/patches/20-platform/ps5-tmr-reclaim.patch, SHA-256
# e87373acd875ae5077a8b2961abb22b96fa659a4dbfb5120476fe5363503dded (GPL-2.0-only).
( cd linux-$KVER && patch -p1 -s < ../linux.patch && patch -p1 -s < "$HERE/gfx1013-runlist-flush.patch" && patch -p1 -s < "$HERE/ps5-tmr-reclaim.patch" )
cp "$HERE/build-kernel.sh" "$HERE/build-initrd.sh" .

echo "== build the kernel (debian:trixie, gcc 14, as upstream); log: $W/kmake.log"
docker run --rm -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -v "$W":/build debian:trixie bash /build/build-kernel.sh
echo "== build the initrd (ubuntu:26.04, the SSD's userland)"
docker run --rm -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -v "$W":/build ubuntu:26.04 bash /build/build-initrd.sh
ls -la "$W/staging/boot"
echo "done: $W/staging"
