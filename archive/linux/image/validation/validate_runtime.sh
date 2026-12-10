#!/bin/bash
# Run inside the built root filesystem (chroot).  Read-only validation.
set -u
fail=0
ok()   { printf 'PASS  %s\n' "$*"; }
bad()  { printf 'FAIL  %s\n' "$*"; fail=$((fail+1)); }
note() { printf 'INFO  %s\n' "$*"; }

echo "== identity =="
[ "$(cat /etc/hostname 2>/dev/null)" = "ps5" ] && ok "hostname ps5" || bad "hostname"
grep -q '^ps5:' /etc/passwd && ok "user ps5 exists" || bad "user ps5 missing"
grep -q '^ps5:' /etc/group && ok "group ps5 exists" || bad "group ps5 missing"
[ -f /home/ps5/.ssh/authorized_keys ] && ok "authorized_keys present" || bad "authorized_keys missing"
[ "$(stat -c %a /home/ps5/.ssh 2>/dev/null)" = "700" ] && ok ".ssh mode 700" || bad ".ssh mode"
[ "$(stat -c %a /home/ps5/.ssh/authorized_keys 2>/dev/null)" = "600" ] && ok "authorized_keys mode 600" || bad "authorized_keys mode"

echo "== package state =="
if dpkg --audit 2>/dev/null | grep -q .; then bad "dpkg --audit reports a problem"; dpkg --audit; else ok "dpkg --audit clean"; fi
if apt-get check >/tmp/apt-check.out 2>&1; then ok "apt-get check"; else bad "apt-get check"; cat /tmp/apt-check.out; fi

for p in systemd udev dbus network-manager wpasupplicant openssh-server sudo \
         linux-ps5 linux-firmware-amd-graphics libdrm-amdgpu1 python3 \
         python3-jinja2 e2fsprogs cloud-guest-utils kexec-tools initramfs-tools \
         kmod parted gdisk systemd-zram-generator rocm-core hip-runtime-amd \
         hsa-rocr comgr rocblas rocsolver hipblas hipblaslt roctracer; do
    if dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q 'install ok installed'; then
        ok "package $p"
    else
        bad "package $p missing"
    fi
done
# These are deliberately absent in the HIP-only minimal image.  They are not a
# failure when the package is missing; the full image simply has more notes.
for p in mesa-vulkan-drivers libvulkan1 python3-numpy gcc make libc6-dev \
         libelf-dev libssl-dev bison flex bc dwarves rocm-llvm \
         openmp-extras-runtime; do
    if dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q 'install ok installed'; then
        note "optional package present: $p"
    else
        note "optional package absent: $p"
    fi
done

echo "== removed desktop / services =="
for p in ubuntu-desktop ubuntu-desktop-minimal gdm3 gnome-shell snapd cloud-init \
         cups avahi-daemon bluez bluetooth ModemManager fwupd packagekit apport \
         whoopsie unattended-upgrades ubuntu-pro-client sssd openvpn samba restic; do
    if dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q 'install ok installed'; then
        bad "still installed: $p"
    else
        ok "removed: $p"
    fi
done

echo "== services =="
for u in ssh.service ssh.socket NetworkManager.service systemd-resolved.service \
         systemd-timesyncd.service systemd-oomd.service ps5-stage-firmware.service \
         ps5-stage-gpu-firmware.service grow-rootfs.service strata.service; do
    if systemctl is-enabled "$u" >/dev/null 2>&1; then ok "enabled $u"; else bad "not enabled $u"; fi
done
for u in gdm3.service snapd.service cups.service avahi-daemon.service bluetooth.service \
         ModemManager.service; do
    if systemctl is-enabled "$u" >/dev/null 2>&1; then bad "desktop service enabled $u"; else ok "absent/disabled $u"; fi
done
[ "$(systemctl get-default 2>/dev/null)" = "multi-user.target" ] && ok "default target multi-user" || bad "default target"

echo "== kernel / firmware =="
KVER=$(ls /lib/modules | head -1)
note "kernel modules: $KVER"
[ -f "/boot/vmlinuz-$KVER" ] && ok "vmlinuz" || bad "vmlinuz"
[ -f "/boot/initrd.img-$KVER" ] && ok "initrd" || bad "initrd"
[ -f "/lib/modules/$KVER/extra/ps5-iw620/moal.ko" ] && ok "moal.ko" || bad "moal.ko"
[ -f "/lib/modules/$KVER/extra/ps5-iw620/mlan.ko" ] && ok "mlan.ko" || bad "mlan.ko"
[ -f "/lib/modules/$KVER/updates/ps5-q38/amdgpu.ko" ] && ok "patched amdgpu.ko" || note "patched amdgpu.ko absent"
[ -f /lib/firmware/nxp/pcieuartiw620_combo_v1.bin ] && ok "IW620 firmware" || bad "IW620 firmware"
ls /lib/firmware/amdgpu/cyan_skillfish2_*.zst >/dev/null 2>&1 && ok "cyan_skillfish firmware" || bad "cyan_skillfish firmware"
[ -f /etc/modprobe.d/moal.conf ] && ok "moal.conf" || bad "moal.conf"
[ -f /etc/modules-load.d/moal ] && ok "modules-load moal" || bad "modules-load moal"
[ -x /etc/kernel/postinst.d/zz-update-boot ] && ok "zz-update-boot" || bad "zz-update-boot"
[ -x /usr/local/sbin/grow-rootfs ] && ok "grow-rootfs" || bad "grow-rootfs"
[ -x /usr/local/sbin/ps5-stage-firmware ] && ok "ps5-stage-firmware" || bad "ps5-stage-firmware"
[ -x /usr/local/sbin/ps5-stage-gpu-firmware ] && ok "ps5-stage-gpu-firmware" || bad "ps5-stage-gpu-firmware"

echo "== ROCm runtime =="
for f in /opt/rocm/lib/libamdhip64.so.7 /opt/rocm/lib/libhsa-runtime64.so.1 \
         /opt/rocm/lib/libhipblas.so.3 /opt/rocm/lib/libhipblaslt.so.1 \
         /opt/rocm/lib/librocblas.so.5 /opt/rocm/lib/librocsolver.so.0 \
         /opt/rocm/lib/librocroller.so.1 /opt/rocm/lib/libamd_comgr.so.3 \
         /home/ps5/opt/rocblas-gfx1013/lib/librocblas.so.5.8; do
    [ -e "$f" ] && ok "lib $(basename "$f")" || bad "missing $f"
done
if command -v ldd >/dev/null; then
    for f in /opt/rocm/lib/libhipblas.so.3 /opt/rocm/lib/libhipblaslt.so.1 \
             /opt/rocm/lib/librocsolver.so.0 /home/ps5/opt/rocblas-gfx1013/lib/librocblas.so.5.8; do
        if LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib \
           ldd "$f" 2>/dev/null | grep -q 'not found'; then
            bad "unresolved dependency in $f"
            LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib ldd "$f" | grep 'not found'
        else
            ok "ldd $(basename "$f")"
        fi
    done
fi
command -v rocminfo >/dev/null && ok "rocminfo present" || bad "rocminfo"
if command -v vulkaninfo >/dev/null; then
    ok "vulkaninfo present"
else
    note "vulkaninfo absent (HIP-only image)"
fi

echo "== Strata server =="
[ -f /home/ps5/Strata/serve/server.py ] && ok "serve/server.py" || bad "serve/server.py"
[ -f /home/ps5/Strata/tools/strata_tokenizer.py ] && ok "strata_tokenizer" || bad "strata_tokenizer"
if (cd /home/ps5/Strata && python3 -c 'import serve.server' >/tmp/import.out 2>&1); then
    ok "python import serve.server"
else
    bad "python import serve.server"; cat /tmp/import.out
fi
if python3 -c 'import jinja2, yaml, requests, psutil, PIL; print("ok")' >/dev/null 2>&1; then
    ok "python dependencies"
else
    bad "python dependencies"
fi
python3 - <<'PY' && ok "config JSON parses" || bad "config JSON"
import json
c=json.load(open('/etc/strata/q36-iq2m-server.json'))
assert c['backend']=='hip'
assert c['exe'].endswith('/strata')
print('  exe:', c['exe'])
print('  tokenizer:', c['tokenizer'])
PY
if [ -d /home/ps5/Strata/build-hip-gfx1013 ]; then
    ok "engine drop-in directory present"
else
    bad "engine drop-in directory missing"
fi
if [ -e /home/ps5/Strata/build-hip-gfx1013/strata ]; then
    bad "engine binary is inside the image (it must be supplied separately)"
else
    ok "engine binary absent (supplied separately)"
fi

echo "== sshd =="
mkdir -p /run/sshd
if sshd -t >/tmp/sshd.out 2>&1; then ok "sshd -t"; else bad "sshd -t"; cat /tmp/sshd.out; fi
if [ -f /etc/ssh/ssh_host_ed25519_key ]; then ok "ssh host key"; else bad "ssh host key"; fi

echo "== units =="
if systemd-analyze verify /etc/systemd/system/strata.service >/tmp/verify.out 2>&1; then
    ok "strata.service verifies"
else
    bad "strata.service verify"; cat /tmp/verify.out
fi

echo
if [ "$fail" -eq 0 ]; then
    echo "RUNTIME VALIDATION: PASS"
else
    echo "RUNTIME VALIDATION: FAIL ($fail checks)"
fi
exit "$fail"
