#!/bin/bash
# Runs inside ubuntu:26.04 (started by make-kernel.sh): initramfs-tools initrd, the same settings as the ps5-linux
# image's (MODULES=most, zstd).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq initramfs-tools zstd kmod udev > /dev/null
mkdir -p /usr/lib/modules
cp -a /build/staging/lib/modules/7.3.3 /usr/lib/modules/
sed -i 's/^MODULES=.*/MODULES=most/; s/^COMPRESS=.*/COMPRESS=zstd/' /etc/initramfs-tools/initramfs.conf
mkinitramfs -o /build/staging/boot/initrd.img-7.3.3 7.3.3 > /tmp/mkinitramfs.log 2>&1 || { tail -20 /tmp/mkinitramfs.log; exit 1; }
grep -v "Possible missing firmware" /tmp/mkinitramfs.log | tail -5 || true
chown -R "${HOST_UID:-1000}:${HOST_GID:-1000}" /build/staging/boot
echo INITRD-DONE
