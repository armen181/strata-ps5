#!/bin/bash
# Build the 6 GiB runtime-only Strata PS5 image from the recorded source.
#
# This is the recipe that produced the shipped artifact.  It works on a copy,
# refuses to run without --apply, and uses a user namespace instead of root.
#
# Host requirements: xz, e2fsprogs, mtools, python3, util-linux, rsync.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
SOURCE_DEFAULT=~/Downloads/ps5-ubuntu2604-current.img.xz
SOURCE_SHA=06abb74e5f79a9544b90885ed424e2f59a1e1023af6575bc1c217a12e4590932
WORK_DEFAULT=~/ps5-min
OUT_DEFAULT=$HERE
SIZE_DEFAULT=6G

SOURCE=$SOURCE_DEFAULT
WORK=$WORK_DEFAULT
OUT=$OUT_DEFAULT
SIZE=$SIZE_DEFAULT
KEY=${PS5_KEY:-$HOME/.ssh/id_ed25519.pub}
PASSWORD=${PS5_PASSWORD:-}   # required: set PS5_PASSWORD or pass --password
APPLY=0
RESUME=0

while [ $# -gt 0 ]; do
    case "$1" in
        --source) SOURCE=$2; shift 2 ;;
        --work) WORK=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --size) SIZE=$2; shift 2 ;;
        --key) KEY=$2; shift 2 ;;
        --password) PASSWORD=$2; shift 2 ;;
        --resume) RESUME=1; shift ;;
        --apply) APPLY=1; shift ;;
        -h|--help)
            sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
[ -n "$PASSWORD" ] || { echo 'set PS5_PASSWORD or pass --password: the image has no default password' >&2; exit 2; }

cat <<EOF
source        : $SOURCE
source sha256 : $SOURCE_SHA
work          : $WORK
output        : $OUT
raw size      : $SIZE
public key    : $KEY
EOF

if [ "$APPLY" -ne 1 ]; then
    cat <<'EOF'

PLAN (nothing changed):
  1. verify the source SHA-256
  2. decompress and extract the source root ext4 and ESP
  3. extract the root filesystem with debugfs (uid/gid preserved)
  4. purge the desktop stack, unused ROCm payload, Mesa/Vulkan, toolchain and
     non-PS5 firmware; install the HIP runtime and small tools
  5. trim the ROCm file tree, copy the pinned gfx1013 runtime, create user ps5,
     enable SSH/NetworkManager, restore setuid bits and the known-good initrd
  6. build a 6 GiB ext4 root, assemble the GPT with the 499 MiB ESP, validate
     and xz-compress the artifact

Re-run with --apply.
EOF
    exit 0
fi

[ -f "$SOURCE" ] || { echo "missing source: $SOURCE"; exit 1; }
[ -f "$KEY" ] || { echo "missing public key: $KEY"; exit 1; }
mkdir -p "$WORK" "$OUT"

echo "== source verification =="
[ "$(sha256sum "$SOURCE" | awk '{print $1}')" = "$SOURCE_SHA" ] || {
    echo "source checksum mismatch"; exit 1; }

if [ ! -f "$WORK/source.img" ]; then
    echo "== decompress =="
    xz -dc "$SOURCE" > "$WORK/source.img"
fi

if [ ! -f "$WORK/root.ext4" ] || [ ! -f "$WORK/esp.vfat" ]; then
    echo "== extract source partitions =="
    read -r ROOT_OFF ROOT_SIZE ESP_OFF ESP_SIZE < <(python3 - "$WORK/source.img" <<'PY'
import struct, sys
b=open(sys.argv[1],'rb').read(1024*1024)
h=b[512:512+92]
base=struct.unpack_from('<Q',h,72)[0]*512
for i in range(2):
    e=b[base+i*128:base+(i+1)*128]
    first,last=struct.unpack_from('<QQ',e,32)
    print(first*512, (last-first+1)*512, end=' ')
PY
)
    dd if="$WORK/source.img" of="$WORK/root.ext4" bs=1M \
       iflag=skip_bytes,count_bytes skip="$ROOT_OFF" count="$ROOT_SIZE" status=none
    dd if="$WORK/source.img" of="$WORK/esp.vfat" bs=1M \
       iflag=skip_bytes,count_bytes skip="$ESP_OFF" count="$ESP_SIZE" status=none
fi

echo "== root filesystem =="
if [ "$RESUME" -eq 0 ] || [ ! -f "$WORK/rootfs/etc/os-release" ]; then
    rm -rf "$WORK/rootfs"; mkdir -p "$WORK/rootfs"
    MAPPING="--map-users=0:$(id -u):1 --map-users=1:100000:65535 --map-groups=0:$(id -g):1 --map-groups=1:100000:65535"
    unshare --user $MAPPING sh -c "debugfs -R 'rdump / $WORK/rootfs' '$WORK/root.ext4'" >/dev/null
fi

echo "== overlay, manifests and payloads =="
cp -a "$HERE/overlay/." "$WORK/rootfs/"
mkdir -p "$WORK/rootfs/tmp/manifest" "$WORK/rootfs/tmp/runtime"
cp -a "$HERE/manifest/." "$WORK/rootfs/tmp/manifest/"
cp -a "$HERE/runtime/." "$WORK/rootfs/tmp/runtime/"
cp -a "$HERE/scripts/create_user.sh" "$WORK/rootfs/tmp/create_user.sh"
cp -a "$HERE/scripts/restore_setid.sh" "$WORK/rootfs/tmp/restore_setid.sh"
cp -a "$HERE/manifest/setid.list" "$WORK/rootfs/tmp/setid.list"
cp -a "$KEY" "$WORK/rootfs/tmp/authorized_keys"

echo "== chroot install phase =="
ROOT="$WORK/rootfs" PS5_PASSWORD="$PASSWORD" "$HERE/scripts/chroot_exec.sh" \
    "$HERE/scripts/chroot_min_install.sh"

echo "== chroot finish phase =="
ROOT="$WORK/rootfs" PS5_PASSWORD="$PASSWORD" "$HERE/scripts/chroot_exec.sh" \
    "$HERE/scripts/chroot_min_finish.sh"

echo "== 6 GiB root ext4 =="
ROOT_BYTES=$(python3 - "$HERE/scripts" "$SIZE" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from make_gpt import parse_size, ROOT_FIRST_LBA
size=parse_size(sys.argv[2]); total=size//512
print((total - 34 - ROOT_FIRST_LBA + 1) * 512)
PY
)
ROOT_BLOCKS=$((ROOT_BYTES / 4096))
rm -f "$WORK/root.ext4.new"
MAPPING="--map-users=0:$(id -u):1 --map-users=1:100000:65535 --map-groups=0:$(id -g):1 --map-groups=1:100000:65535"
unshare --user $MAPPING sh -c "
  mke2fs -F -t ext4 -b 4096 -L ubuntu2604 \
    -U 3ec35dde-c387-4e5a-b814-18556300989b \
    -E lazy_itable_init=0,lazy_journal_init=0 \
    -d '$WORK/rootfs' '$WORK/root.ext4.new' '$ROOT_BLOCKS'"
tune2fs -O ^orphan_file,^metadata_csum_seed "$WORK/root.ext4.new" >/dev/null
e2fsck -fn "$WORK/root.ext4.new"

echo "== ESP cmdline =="
if ! mtype -i "$WORK/esp.vfat" ::/cmdline.txt | grep -q 'amdgpu.gttsize=13200'; then
    mtype -i "$WORK/esp.vfat" ::/cmdline.txt > "$WORK/cmdline.txt"
    sed -i 's/$/ amdgpu.gttsize=13200/' "$WORK/cmdline.txt"
    mcopy -o -i "$WORK/esp.vfat" "$WORK/cmdline.txt" ::/cmdline.txt
fi

echo "== assemble and validate =="
python3 "$HERE/scripts/make_gpt.py" --root "$WORK/root.ext4.new" \
    --esp "$WORK/esp.vfat" --out "$WORK/strata-ps5-minimal.img" --size "$SIZE"
"$HERE/validation/validate_image.sh" "$WORK/strata-ps5-minimal.img" \
    "$WORK/root.ext4.new" "$WORK/esp.vfat"

echo "== compress =="
mkdir -p "$OUT"
xz -T0 -6 -c "$WORK/strata-ps5-minimal.img" > "$OUT/strata-ps5-minimal.img.xz"
cp -f "$WORK/strata-ps5-minimal.img" "$OUT/strata-ps5-minimal.img"
( cd "$OUT" && sha256sum strata-ps5-minimal.img.xz > strata-ps5-minimal.img.xz.sha256 )
( cd "$OUT" && sha256sum strata-ps5-minimal.img > strata-ps5-minimal.img.sha256 )
ls -lh "$OUT"/strata-ps5-minimal.img*
echo "PASS minimal build complete"
