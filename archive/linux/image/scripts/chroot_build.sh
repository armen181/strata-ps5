#!/bin/bash
# Phase 2: package changes, runtime files and service policy inside the
# extracted root filesystem.  Invoked by build.sh through chroot_exec.sh.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

MANIFEST=/tmp/manifest
RUNTIME=/tmp/runtime

echo "== 1. protect the keep list =="
if [ -s "$MANIFEST/keep.list" ]; then
    mapfile -t KEEP < "$MANIFEST/keep.list"
    apt-mark manual "${KEEP[@]}" >/tmp/apt-mark.log 2>&1 || true
fi

echo "== 2. purge the desktop and optional service stack =="
cat > /usr/sbin/policy-rc.d <<'EOS'
#!/bin/sh
exit 101
EOS
chmod +x /usr/sbin/policy-rc.d

purge_installed() {
    local list=$1 out=()
    mapfile -t names < "$list"
    for p in "${names[@]}"; do
        [ -z "$p" ] && continue
        if dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q 'install ok installed'; then
            out+=("$p")
        fi
    done
    if [ "${#out[@]}" -gt 0 ]; then
        echo "purge: ${#out[@]} packages from $(basename "$list")"
        apt-get -y purge "${out[@]}" >>/tmp/purge.log 2>&1
    fi
}
purge_installed "$MANIFEST/purge.list"
purge_installed "$MANIFEST/purge-extra.list"

echo "== 3. install the remaining tools =="
apt-get update >>/tmp/apt-update.log 2>&1
mapfile -t EXTRA < "$MANIFEST/install-extra.list"
apt-get install -y --no-install-recommends "${EXTRA[@]}" >>/tmp/install-extra.log 2>&1

echo "== 4. install the pinned ROCm runtime =="
cp /etc/apt/sources.list.d/rocm.list /tmp/rocm.list.keep 2>/dev/null || true
cat > /etc/apt/sources.list.d/rocm.list <<'EOS'
deb [trusted=yes] https://repo.radeon.com/rocm/apt/7.2.4 noble main
EOS
apt-get update >>/tmp/rocm-update.log 2>&1
if compgen -G "/tmp/rocm-debs/*.deb" >/dev/null; then
    apt-get install -y --no-install-recommends --allow-unauthenticated \
        /tmp/rocm-debs/*.deb >>/tmp/rocm-install.log 2>&1
else
    echo "no /tmp/rocm-debs/*.deb; fetching from the pinned repo"
    apt-get install -y --no-install-recommends --allow-unauthenticated \
        rocm-core rocm-device-libs comgr hsa-rocr hip-runtime-amd rocblas \
        rocsolver hipblas hipblaslt rocprofiler-register roctracer rocminfo \
        openmp-extras-runtime rocm-hip-runtime rocm-language-runtime \
        >>/tmp/rocm-install.log 2>&1
fi

echo "== 5. runtime files, user and host identity =="
cp -a "$RUNTIME"/. /
chmod 755 /usr/local/sbin/ps5-status 2>/dev/null || true
chmod 600 /etc/NetworkManager/system-connections/ps5-ethernet.nmconnection 2>/dev/null || true
grep -q 'LABEL=ps5-data' /etc/fstab || echo 'LABEL=ps5-data /data ext4 defaults,nofail 0 2' >> /etc/fstab
mkdir -p /data
bash /tmp/create_user.sh /tmp/authorized_keys

echo "== 6. service policy =="
systemctl set-default multi-user.target
rm -f /etc/systemd/system/ps5-bt-quiet.service
rm -f /etc/systemd/system/multi-user.target.wants/ps5-bt-quiet.service
rm -f /etc/systemd/system/sysinit.target.wants/ps5-bt-quiet.service
rm -f /etc/systemd/system/display-manager.service

for u in apt-daily.timer apt-daily-upgrade.timer motd-news.timer \
         e2scrub_all.timer e2scrub_reap.service man-db.timer \
         anacron.timer anacron.service cron.service grub-initrd-fallback.service \
         grub2-common.service secureboot-db.service ps5-bt-quiet.service \
         systemd-pstore.service polkit-agent-helper.socket; do
    systemctl disable "$u" >/dev/null 2>&1 || true
    systemctl mask "$u" >/dev/null 2>&1 || true
done

for u in ssh.service ssh.socket NetworkManager.service systemd-resolved.service \
         systemd-timesyncd.service systemd-oomd.service ps5-stage-firmware.service \
         ps5-stage-gpu-firmware.service grow-rootfs.service strata.service; do
    systemctl enable "$u" >/dev/null 2>&1 || true
done

echo "== 7. kernel module metadata and boot artifacts =="
KVER=$(ls -1 /lib/modules | head -1)
depmod -a "$KVER"
modinfo -n amdgpu | grep -q 'updates/ps5-q38' \
    && echo "patched amdgpu selected" \
    || echo "WARNING: patched amdgpu not selected"
# Package operations can regenerate the initrd.  Put back the source image's
# known-good initrd so the root and the ESP carry the same bytes.
if [ -f "$RUNTIME/boot/initrd.img-$KVER" ]; then
    cp -f "$RUNTIME/boot/initrd.img-$KVER" "/boot/initrd.img-$KVER"
    cp -f "$RUNTIME/boot/vmlinuz-$KVER" "/boot/vmlinuz-$KVER"
fi
bash /tmp/restore_setid.sh /tmp/setid.list
# whoopsie is removed, so its group no longer exists.  Keep /var/crash as the
# standard sticky directory and drop the unused /var/metrics directory.
chmod 1777 /var/crash 2>/dev/null || true
chown root:root /var/crash 2>/dev/null || true
rmdir /var/metrics 2>/dev/null || true

echo "== 8. clean transient state =="
apt-get clean
rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*.deb
rm -rf /var/lib/snapd /snap /var/snap /var/cache/snapd
rm -rf /var/lib/cloud /etc/cloud /var/lib/apport /var/crash/*
rm -rf /tmp/rocm-debs
find /var/log -type f -delete 2>/dev/null || true
rm -f /usr/sbin/policy-rc.d
rm -f /chroot_cmd.sh

echo "chroot build phase complete"
