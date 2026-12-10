#!/bin/bash
# Put the kernel from make-kernel.sh onto the PS5 LLM SSD. Run as root on the PC with the SSD's two partitions mounted:
#
#   sudo ./install-kernel.sh ROOT_MOUNT FAT_MOUNT [STAGING]     STAGING default: /var/tmp/ps5-kernel/staging
#
# Modules go to ROOT/usr/lib/modules/7.3.3, the kernel files to ROOT/boot; bzImage and initrd.img on the FAT partition
# are replaced (a kernel already there is kept once as bzImage-prev, initrd.img-prev, cmdline-prev.txt).
set -euo pipefail
R=${1:?root mount}; B=${2:?FAT mount}; ST=${3:-/var/tmp/ps5-kernel/staging}
[ "$(id -u)" = 0 ] || { echo "run as root" >&2; exit 1; }
test -f "$ST/boot/vmlinuz-7.3.3" -a -f "$ST/boot/initrd.img-7.3.3" -a -d "$ST/lib/modules/7.3.3" \
  || { echo "no kernel in $ST (run make-kernel.sh)" >&2; exit 1; }
test -f "$R/etc/os-release" || { echo "$R is not a root file system" >&2; exit 1; }
test -d "$B/ps5_autoloader" || { echo "$B has no ps5_autoloader/: not the PS5 boot partition" >&2; exit 1; }
mkdir -p "$R/usr/lib/modules" "$R/boot"          # a fresh root (no kernel package) has neither
rsync -a --chown=root:root "$ST/lib/modules/7.3.3/" "$R/usr/lib/modules/7.3.3/"
install -o root -g root -m 0644 "$ST/boot/vmlinuz-7.3.3" "$ST/boot/config-7.3.3" "$ST/boot/System.map-7.3.3" \
  "$ST/boot/initrd.img-7.3.3" "$R/boot/"
if [ -f "$B/bzImage" ] && ! cmp -s "$B/bzImage" "$ST/boot/vmlinuz-7.3.3"; then
  [ -e "$B/bzImage-prev" ] || cp -p "$B/bzImage" "$B/bzImage-prev"
  [ -e "$B/initrd.img-prev" ] || { [ -f "$B/initrd.img" ] && cp -p "$B/initrd.img" "$B/initrd.img-prev"; } || true
  [ -e "$B/cmdline-prev.txt" ] || { [ -f "$B/cmdline.txt" ] && cp -p "$B/cmdline.txt" "$B/cmdline-prev.txt"; } || true
fi
cp "$ST/boot/vmlinuz-7.3.3" "$B/bzImage"
cp "$ST/boot/initrd.img-7.3.3" "$B/initrd.img"
sync
ls -la "$B" "$R/boot"; du -sh "$R/usr/lib/modules/7.3.3"
echo "kernel 7.3.3 installed; boot line: $B/cmdline.txt"
