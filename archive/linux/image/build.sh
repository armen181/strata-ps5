#!/bin/bash
# Build the minimal Strata PS5 image from the recorded Ubuntu 26.04 source.
#
# The build is deliberately staged and refuses to modify anything without
# --apply.  It never edits the source image; it works on a copy.
#
# Host requirements: bash, coreutils, xz, e2fsprogs, mtools, python3,
# util-linux (unshare), rsync.  No root and no host package manager are used:
# package operations run in a user namespace with a mapped uid range.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
SOURCE_DEFAULT=~/Downloads/ps5-ubuntu2604-current.img.xz
SOURCE_SHA=06abb74e5f79a9544b90885ed424e2f59a1e1023af6575bc1c217a12e4590932
WORK_DEFAULT=~/ps5-build
OUT_DEFAULT=$HERE/out
SIZE_DEFAULT=20G

SOURCE=$SOURCE_DEFAULT
WORK=$WORK_DEFAULT
OUT=$OUT_DEFAULT
SIZE=$SIZE_DEFAULT
KEY=${PS5_KEY:-$HOME/.ssh/id_ed25519.pub}
PASSWORD=${PS5_PASSWORD:-}   # required: set PS5_PASSWORD or pass --password
ROCM_DEBS=${ROCM_DEBS:-$WORK/debs/rocm}
APPLY=0
RESUME=0

usage() {
    cat <<EOF
usage: $0 [options]
  --source FILE     source image (default $SOURCE_DEFAULT)
  --work DIR        working directory (default $WORK_DEFAULT)
  --out DIR         output directory (default $OUT_DEFAULT)
  --size SIZE       raw image size (default $SIZE_DEFAULT)
  --key FILE        public key for user ps5 (default ~/.ssh/id_ed25519.pub)
  --password TEXT   password for user ps5 (required)
  --rocm-debs DIR   directory of pinned ROCm .deb files
  --resume          reuse an existing extracted tree
  --apply           actually build; without it only the plan is printed
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --source) SOURCE=$2; shift 2 ;;
        --work) WORK=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --size) SIZE=$2; shift 2 ;;
        --key) KEY=$2; shift 2 ;;
        --password) PASSWORD=$2; shift 2 ;;
        --rocm-debs) ROCM_DEBS=$2; shift 2 ;;
        --resume) RESUME=1; shift ;;
        --apply) APPLY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage; exit 2 ;;
    esac
done
[ -n "$PASSWORD" ] || { echo 'set PS5_PASSWORD or pass --password: the image has no default password' >&2; exit 2; }

cat <<EOF
source image : $SOURCE
source sha256: $SOURCE_SHA
work dir     : $WORK
output dir   : $OUT
raw size     : $SIZE
public key   : $KEY
ROCm debs    : $ROCM_DEBS
EOF

if [ "$APPLY" -ne 1 ]; then
    cat <<'EOF'

PLAN (nothing changed):
  1. verify the source SHA-256
  2. decompress the source into the work directory
  3. extract the root ext4 and the 499 MiB ESP
  4. extract the root filesystem with debugfs (uid/gid preserved)
  5. apply manifest/purge.list and manifest/purge-extra.list in a chroot
  6. install manifest/install-extra.list and the pinned ROCm 7.2.4 debs
  7. copy runtime/ (gfx1013 rocBLAS, compat, Strata server, amdgpu.ko, IW620 firmware)
  8. create user ps5, SSH host keys, machine-id and the service policy
  9. mke2fs -d the root, e2fsck -fn, then assemble the GPT with make_gpt.py
 10. xz-compress, validate and write the manifest/checksums

Re-run with --apply to execute.
EOF
    exit 0
fi

[ -f "$SOURCE" ] || { echo "missing source: $SOURCE"; exit 1; }
[ -f "$KEY" ] || { echo "missing public key: $KEY"; exit 1; }
mkdir -p "$WORK" "$OUT"

echo "== source verification =="
got=$(sha256sum "$SOURCE" | awk '{print $1}')
[ "$got" = "$SOURCE_SHA" ] || { echo "source checksum mismatch: $got"; exit 1; }
echo "PASS source sha256"

echo "== decompress =="
if [ ! -f "$WORK/source.img" ]; then
    xz -dc "$SOURCE" > "$WORK/source.img"
fi
echo "PASS decompressed $(stat -c %s "$WORK/source.img") bytes"

echo "== partition offsets =="
read -r ROOT_OFF ROOT_SIZE ESP_OFF ESP_SIZE < <(python3 - "$WORK/source.img" <<'PY'
import struct, sys
b=open(sys.argv[1],'rb').read(1024*1024)
h=b[512:512+92]
assert h[:8]==b'EFI PART'
base=struct.unpack_from('<Q',h,72)[0]*512
for i in range(2):
    e=b[base+i*128:base+(i+1)*128]
    first,last=struct.unpack_from('<QQ',e,32)
    print(first*512, (last-first+1)*512, end=' ')
PY
)
echo "root offset=$ROOT_OFF size=$ROOT_SIZE"
echo "esp  offset=$ESP_OFF size=$ESP_SIZE"

if [ ! -f "$WORK/root.ext4" ]; then
    dd if="$WORK/source.img" of="$WORK/root.ext4" bs=1M \
       iflag=skip_bytes,count_bytes skip="$ROOT_OFF" count="$ROOT_SIZE" status=none
fi
if [ ! -f "$WORK/esp.vfat" ]; then
    dd if="$WORK/source.img" of="$WORK/esp.vfat" bs=1M \
       iflag=skip_bytes,count_bytes skip="$ESP_OFF" count="$ESP_SIZE" status=none
fi
# The source ESP predates the working console's amdgpu.gttsize test.  Keep the
# exact line the measured 56.7 tok/s configuration boots with.
if ! mtype -i "$WORK/esp.vfat" ::/cmdline.txt | grep -q 'amdgpu.gttsize=13200'; then
    mtype -i "$WORK/esp.vfat" ::/cmdline.txt > "$WORK/cmdline.txt"
    sed -i 's/$/ amdgpu.gttsize=13200/' "$WORK/cmdline.txt"
    mcopy -o -i "$WORK/esp.vfat" "$WORK/cmdline.txt" ::/cmdline.txt
fi

echo "== root filesystem extraction =="
if [ "$RESUME" -eq 0 ] || [ ! -f "$WORK/rootfs/etc/os-release" ]; then
    rm -rf "$WORK/rootfs"
    mkdir -p "$WORK/rootfs"
    MAPPING="--map-users=0:$(id -u):1 --map-users=1:100000:65535 --map-groups=0:$(id -g):1 --map-groups=1:100000:65535"
    unshare --user $MAPPING sh -c "debugfs -R 'rdump / $WORK/rootfs' '$WORK/root.ext4'" >/dev/null
fi
echo "PASS root tree $(du -sh "$WORK/rootfs" | awk '{print $1}')"

echo "== overlay and runtime payloads =="
cp -a "$HERE/overlay/." "$WORK/rootfs/"
mkdir -p "$WORK/rootfs/tmp/runtime"
cp -a "$HERE/runtime/." "$WORK/rootfs/tmp/runtime/"
chmod 755 "$WORK/rootfs/usr/local/sbin/ps5-status" 2>/dev/null || true
chmod 600 "$WORK/rootfs/etc/NetworkManager/system-connections/ps5-ethernet.nmconnection" 2>/dev/null || true
mkdir -p "$WORK/rootfs/tmp/manifest" "$WORK/rootfs/tmp/rocm-debs"
cp -a "$HERE/manifest/." "$WORK/rootfs/tmp/manifest/"
cp -a "$HERE/scripts/create_user.sh" "$WORK/rootfs/tmp/create_user.sh"
cp -a "$HERE/scripts/restore_setid.sh" "$WORK/rootfs/tmp/restore_setid.sh"
cp -a "$HERE/manifest/setid.list" "$WORK/rootfs/tmp/setid.list"
cp -a "$KEY" "$WORK/rootfs/tmp/authorized_keys"
if [ -d "$ROCM_DEBS" ] && compgen -G "$ROCM_DEBS/*.deb" >/dev/null; then
    cp -a "$ROCM_DEBS"/*.deb "$WORK/rootfs/tmp/rocm-debs/"
fi

echo "== chroot package phase =="
ROOT="$WORK/rootfs" "$HERE/scripts/chroot_exec.sh" "$HERE/scripts/chroot_build.sh"

echo "== root ext4 =="
ROOT_BYTES=$(python3 - "$HERE/scripts" "$SIZE" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from make_gpt import parse_size, ROOT_FIRST_LBA
size = parse_size(sys.argv[2])
total_lba = size // 512
print((total_lba - 34 - ROOT_FIRST_LBA + 1) * 512)
PY
)
ROOT_BLOCKS=$((ROOT_BYTES / 4096))
echo "root filesystem size: $ROOT_BLOCKS blocks of 4096 bytes"
rm -f "$WORK/root.ext4.new"
MAPPING="--map-users=0:$(id -u):1 --map-users=1:100000:65535 --map-groups=0:$(id -g):1 --map-groups=1:100000:65535"
unshare --user $MAPPING sh -c "
  mke2fs -F -t ext4 -b 4096 -L ubuntu2604 \
    -U 3ec35dde-c387-4e5a-b814-18556300989b \
    -E lazy_itable_init=0,lazy_journal_init=0 \
    -d '$WORK/rootfs' '$WORK/root.ext4.new' '$ROOT_BLOCKS'"
e2fsck -fn "$WORK/root.ext4.new"

echo "== assemble GPT =="
python3 "$HERE/scripts/make_gpt.py" --root "$WORK/root.ext4.new" \
    --esp "$WORK/esp.vfat" --out "$WORK/strata-ps5.img" --size "$SIZE"
"$HERE/validation/validate_image.sh" "$WORK/strata-ps5.img" \
    "$WORK/root.ext4.new" "$WORK/esp.vfat"

echo "== compress =="
mkdir -p "$OUT"
xz -T0 -6 -c "$WORK/strata-ps5.img" > "$OUT/strata-ps5-minimal.img.xz"
sha256sum "$OUT/strata-ps5-minimal.img.xz" > "$OUT/strata-ps5-minimal.img.xz.sha256"
sha256sum "$WORK/strata-ps5.img" > "$OUT/strata-ps5-minimal.img.sha256"
ls -lh "$OUT"
echo "PASS build complete"
