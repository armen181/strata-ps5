#!/bin/bash
# Run one script inside the extracted root filesystem with a full uid/gid map.
# This is the rootless equivalent of chroot: the tree's numeric owners are
# preserved because the namespace maps 0..65535 to the user's subuid range.
#
# Usage: ROOT=/path/to/rootfs chroot_exec.sh /path/to/script [args...]
set -euo pipefail
ROOT=${ROOT:?set ROOT to the extracted root filesystem}
SCRIPT=${1:?command script}
shift || true
MAPPING="--map-users=0:$(id -u):1 --map-users=1:100000:65535 --map-groups=0:$(id -g):1 --map-groups=1:100000:65535"
export PS5_PASSWORD="${PS5_PASSWORD:?set PS5_PASSWORD}"

cp "$SCRIPT" "$ROOT/chroot_cmd.sh"
chmod 755 "$ROOT/chroot_cmd.sh"

exec unshare --user $MAPPING --mount --pid --fork --kill-child /bin/bash -c '
  set -e
  ROOT="$1"; shift
  mount -t proc proc "$ROOT/proc"
  mount --rbind /dev "$ROOT/dev"
  mount --rbind /sys "$ROOT/sys"
  mount -t tmpfs tmpfs "$ROOT/run"
  # Keep /etc/resolv.conf as the image systemd-resolved symlink.  Put a
  # working resolver at the target inside the private /run tmpfs.
  mkdir -p "$ROOT/run/systemd/resolve"
  cp /etc/resolv.conf "$ROOT/run/systemd/resolve/stub-resolv.conf"
  chroot "$ROOT" /usr/bin/env -i \
    HOME=/root PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    TERM=dumb LANG=C.UTF-8 LC_ALL=C.UTF-8 DEBIAN_FRONTEND=noninteractive \
    PS5_PASSWORD="$PS5_PASSWORD" \
    /bin/bash /chroot_cmd.sh "$@"
  rc=$?
  rm -f "$ROOT/chroot_cmd.sh"
  exit $rc
' _ "$ROOT" "$@"
