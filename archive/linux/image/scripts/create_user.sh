#!/bin/bash
# Create the private-image account and host identity.  Runs inside the chroot.
set -euo pipefail

PASSWORD="${PS5_PASSWORD:?set PS5_PASSWORD}"
KEY_SRC="${1:-/tmp/authorized_keys}"

getent group ps5 >/dev/null || groupadd -g 1000 ps5
for name in adm:4 cdrom:24 sudo:27 dip:30 video:44 plugdev:46 users:100 lpadmin:108 render:992; do
    group=${name%:*}; gid=${name#*:}
    getent group "$group" >/dev/null || groupadd -g "$gid" "$group"
done

if ! id ps5 >/dev/null 2>&1; then
    useradd -M -u 1000 -g ps5 -G adm,cdrom,sudo,dip,video,plugdev,users,lpadmin,render \
        -d /home/ps5 -s /bin/bash -c "PS5 benchmark user" ps5
else
    usermod -aG adm,cdrom,sudo,dip,video,plugdev,users,lpadmin,render ps5
fi
echo "ps5:${PASSWORD}" | chpasswd

mkdir -p /home/ps5
cp -an /etc/skel/. /home/ps5/ 2>/dev/null || true
install -d -m 700 -o ps5 -g ps5 /home/ps5/.ssh
if [ -s "$KEY_SRC" ]; then
    install -m 600 -o ps5 -g ps5 "$KEY_SRC" /home/ps5/.ssh/authorized_keys
fi

# Keep the engine runtime and the optional model-side directories owned by the
# service user.
[ -d /home/ps5/Strata ] && chown -R ps5:ps5 /home/ps5/Strata
install -d -m 755 -o ps5 -g ps5 /home/ps5/Strata/build-hip-gfx1013
[ -d /home/ps5/opt ] && chown -R ps5:ps5 /home/ps5/opt
[ -d /home/ps5/compat ] && chown -R ps5:ps5 /home/ps5/compat
chown -R ps5:ps5 /home/ps5
chmod 750 /home/ps5

echo ps5 > /etc/hostname
python3 - <<'PY'
import uuid
open('/etc/machine-id','w').write(uuid.uuid4().hex + '\n')
PY

ln -sf /usr/share/zoneinfo/Etc/UTC /etc/localtime
echo 'Etc/UTC' > /etc/timezone
echo 'LANG=C.UTF-8' > /etc/default/locale

# One unique host key set for this private image.  A publishable image would
# remove these and regenerate them on first boot instead.
rm -f /etc/ssh/ssh_host_*
ssh-keygen -A >/tmp/ssh-keygen.log 2>&1

# Root is not a remote login path.
passwd -l root >/dev/null 2>&1 || true

echo "created ps5 (uid 1000) and SSH host keys"
