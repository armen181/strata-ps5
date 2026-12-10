#!/bin/bash
# Resume the minimal build after the ROCm package installation.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

echo "== runtime payloads (respect the /lib -> usr/lib symlink) =="
for d in boot etc home; do
    [ -d "/tmp/runtime/$d" ] && cp -a "/tmp/runtime/$d" /
done
mkdir -p /usr/lib
cp -a /tmp/runtime/lib/. /usr/lib/
chmod 755 /usr/local/sbin/ps5-status 2>/dev/null || true
chmod 600 /etc/NetworkManager/system-connections/ps5-ethernet.nmconnection 2>/dev/null || true

echo "== trim the ROCm payload this GPU cannot use =="
rm -rf /opt/rocm-7.2.4/lib/hipblaslt
rm -rf /opt/rocm-7.2.4/lib/rocblas
rm -rf /opt/rocm-7.2.4/lib/roctracer
rm -rf /opt/rocm-7.2.4/lib/llvm
rm -rf /opt/rocm-7.2.4/include
rm -rf /opt/rocm-7.2.4/lib/cmake
rm -rf /opt/rocm-7.2.4/share/doc
rm -f /opt/rocm-7.2.4/lib/librocblas.so.5.2.70204
rm -f /opt/rocm-7.2.4/lib/librocblas.so.5
rm -f /opt/rocm-7.2.4/lib/librocblas.so
ln -sf /home/ps5/opt/rocblas-gfx1013/lib/librocblas.so.5.8 /opt/rocm-7.2.4/lib/librocblas.so.5
ln -sf librocblas.so.5 /opt/rocm-7.2.4/lib/librocblas.so
# Keep the empty hipBLASLt mapping directory: there are no gfx1013 kernels,
# but the loader expects the path to exist.
mkdir -p /opt/rocm-7.2.4/lib/hipblaslt/library
if [ ! -e /opt/rocm ] && [ -d /opt/rocm-7.2.4 ]; then
    ln -s /opt/rocm-7.2.4 /opt/rocm
fi
ldconfig

echo "== filesystem, user and host identity =="
grep -q 'LABEL=ps5-data' /etc/fstab || echo 'LABEL=ps5-data /data ext4 defaults,nofail 0 2' >> /etc/fstab
mkdir -p /data
bash /tmp/create_user.sh /tmp/authorized_keys

echo "== service policy =="
systemctl set-default multi-user.target
rm -f /etc/systemd/system/ps5-bt-quiet.service
rm -f /etc/systemd/system/multi-user.target.wants/ps5-bt-quiet.service
rm -f /etc/systemd/system/sysinit.target.wants/ps5-bt-quiet.service
rm -f /etc/systemd/system/display-manager.service
for u in apt-daily.timer apt-daily-upgrade.timer motd-news.timer \
         e2scrub_all.timer e2scrub_reap.service man-db.timer \
         anacron.timer anacron.service cron.service grub-initrd-fallback.service \
         grub2-common.service secureboot-db.service ps5-bt-quiet.service \
         systemd-pstore.service polkit-agent-helper.socket \
         nvmefc-boot-connections.service nvmf-autoconnect.service; do
    systemctl disable "$u" >/dev/null 2>&1 || true
    systemctl mask "$u" >/dev/null 2>&1 || true
done
for u in ssh.service ssh.socket NetworkManager.service systemd-resolved.service \
         systemd-timesyncd.service systemd-oomd.service ps5-stage-firmware.service \
         ps5-stage-gpu-firmware.service grow-rootfs.service strata.service; do
    systemctl enable "$u" >/dev/null 2>&1 || true
done

echo "== kernel metadata, setuid bits, known-good initrd =="
KVER=$(ls -1 /lib/modules | head -1)
depmod -a "$KVER"
bash /tmp/restore_setid.sh /tmp/setid.list
chmod 1777 /var/crash 2>/dev/null || true
chown root:root /var/crash 2>/dev/null || true
rmdir /var/metrics 2>/dev/null || true
if [ -f "/tmp/runtime/boot/initrd.img-$KVER" ]; then
    cp -f "/tmp/runtime/boot/initrd.img-$KVER" "/boot/initrd.img-$KVER"
    cp -f "/tmp/runtime/boot/vmlinuz-$KVER" "/boot/vmlinuz-$KVER"
fi

echo "== clean =="
apt-get clean
rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*.deb
rm -rf /var/lib/snapd /snap /var/snap /var/cache/snapd /var/lib/cloud /etc/cloud /var/lib/apport
rm -rf /tmp/*
find /var/log -type f -delete 2>/dev/null || true
rm -f /usr/sbin/policy-rc.d
rm -f /chroot_cmd.sh

echo "== final inventory =="
dpkg-query -W -f='${Package}\t${Version}\t${Installed-Size}\t${Status}\n' | sort > /tmp/final_packages.tsv
apt-mark showmanual | sort > /tmp/final_manual.txt
dpkg-query -W -f='${Package}\t${Installed-Size}\n' | awk -F'\t' '{n++; s+=$2} END {printf "%d\t%.1f\n", n, s/1024}' > /tmp/final_summary.txt
cat /tmp/final_summary.txt
echo "=== setid ==="
find /usr/bin /usr/sbin /usr/lib -xdev \( -perm -4000 -o -perm -2000 \) -printf '%m %u:%g %p\n' 2>/dev/null | sort
echo "=== rocm dirs ==="
du -sh /opt/rocm-7.2.4 2>/dev/null
du -sh /opt/rocm-7.2.4/lib/* 2>/dev/null | sort -h | tail -12
echo "=== firmware ==="
du -sh /lib/firmware 2>/dev/null
echo "minimal resume complete"
