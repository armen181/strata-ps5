#!/bin/bash
# Runs inside debian:trixie (started by make-kernel.sh): the PS5 kernel with Debian's gcc 14, as upstream builds it.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq build-essential bc flex bison libelf-dev libssl-dev libdw-dev dwarves gawk rsync cpio kmod zstd xz-utils python3 > /dev/null
gcc --version | head -1
# give every file back to the user, also when the build fails (a re-run of make-kernel.sh deletes the tree)
trap 'chown -R "${HOST_UID:-1000}:${HOST_GID:-1000}" /build/linux-7.3.3 /build/staging /build/kmake.log /build/kmods.log 2>/dev/null || true' EXIT
cd /build/linux-7.3.3
cp ../ps5.config .config
make olddefconfig > /dev/null
make -j"$(nproc)" bzImage modules > /build/kmake.log 2>&1 || { tail -30 /build/kmake.log; exit 1; }
make -s kernelrelease
rm -rf /build/staging && mkdir -p /build/staging/boot
make INSTALL_MOD_PATH=/build/staging INSTALL_MOD_STRIP=1 modules_install > /build/kmods.log 2>&1
cp arch/x86/boot/bzImage /build/staging/boot/vmlinuz-7.3.3
cp .config /build/staging/boot/config-7.3.3
cp System.map /build/staging/boot/System.map-7.3.3
du -sh /build/staging/lib/modules/7.3.3 /build/staging/boot/vmlinuz-7.3.3
echo KERNEL-BUILD-DONE
