#!/bin/bash
# Structural validation of the assembled disk image.  Does not need root and
# does not modify the image.
set -u
IMG=${1:?usage: validate_image.sh IMAGE}
ROOT_IMG=${2:-}
ESP_IMG=${3:-}
fail=0
ok()  { printf 'PASS  %s\n' "$*"; }
bad() { printf 'FAIL  %s\n' "$*"; fail=$((fail+1)); }
note(){ printf 'INFO  %s\n' "$*"; }

[ -f "$IMG" ] || { echo "no such image: $IMG"; exit 2; }
SIZE=$(stat -c %s "$IMG")
note "image $IMG, $SIZE bytes, $(awk -v s="$SIZE" 'BEGIN{printf "%.2f", s/1073741824}') GiB"

python3 - "$IMG" <<'PY'
import struct, sys, zlib, uuid, hashlib, os
path=sys.argv[1]
size=os.path.getsize(path)
f=open(path,'rb')
mbr=f.read(512)
assert mbr[510:512]==b'\x55\xaa', 'no MBR signature'
assert mbr[450]==0xEE, 'no protective GPT partition'
hdr=f.read(92)
assert hdr[:8]==b'EFI PART', 'no primary GPT header'
rev=struct.unpack_from('<I',hdr,8)[0]
hsize=struct.unpack_from('<I',hdr,12)[0]
hcrc=struct.unpack_from('<I',hdr,16)[0]
cur=struct.unpack_from('<Q',hdr,24)[0]
backup=struct.unpack_from('<Q',hdr,32)[0]
first=struct.unpack_from('<Q',hdr,40)[0]
last=struct.unpack_from('<Q',hdr,48)[0]
disk=uuid.UUID(bytes_le=hdr[56:72])
elba=struct.unpack_from('<Q',hdr,72)[0]
n=struct.unpack_from('<I',hdr,80)[0]
esz=struct.unpack_from('<I',hdr,84)[0]
ecrc=struct.unpack_from('<I',hdr,88)[0]
assert hsize==92 and n==128 and esz==128, 'unexpected GPT geometry'
# header CRC with the CRC field zero
h2=bytearray(hdr); struct.pack_into('<I',h2,16,0)
assert zlib.crc32(h2)&0xffffffff==hcrc, 'primary GPT header CRC'
f.seek(elba*512); entries=f.read(n*esz)
assert zlib.crc32(entries)&0xffffffff==ecrc, 'primary GPT entries CRC'
parts=[]
for i in range(n):
    e=entries[i*esz:(i+1)*esz]
    if e[:16]==b'\0'*16: continue
    parts.append(dict(num=i+1, type=uuid.UUID(bytes_le=e[:16]),
        unique=uuid.UUID(bytes_le=e[16:32]),
        first=struct.unpack_from('<Q',e,32)[0],
        last=struct.unpack_from('<Q',e,40)[0],
        name=e[56:128].decode('utf-16le').rstrip('\0')))
# backup
f.seek((size//512-1)*512); bh=f.read(92)
assert bh[:8]==b'EFI PART', 'no backup GPT header'
assert struct.unpack_from('<Q',bh,24)[0]==size//512-1, 'backup header LBA'
assert struct.unpack_from('<Q',bh,32)[0]==1, 'backup header points to wrong primary'
belba=struct.unpack_from('<Q',bh,72)[0]
f.seek(belba*512); bentries=f.read(n*esz)
assert bentries==entries, 'backup GPT entries differ from primary'
print('GPT: primary and backup headers valid, entries identical')
print('disk GUID:', disk)
for p in parts:
    print(f"p{p['num']}: {p['type']} first={p['first']} last={p['last']} name={p['name']!r}")
# expected layout
assert len(parts)==2, 'expected exactly two partitions'
p1,p2=parts
assert p1['num']==1 and p1['type']==uuid.UUID('0fc63daf-8483-4772-8e79-3d69d8477de4'), 'p1 is not Linux root'
assert p2['num']==2 and p2['type']==uuid.UUID('c12a7328-f81f-11d2-ba4b-00a0c93ec93b'), 'p2 is not ESP'
assert p1['first']==1024000, 'root does not start at 500 MiB'
assert p2['first']==2048 and p2['last']==1023999, 'ESP layout changed'
assert p1['last']==size//512-34, 'root does not end at the last usable LBA'
print('layout: PASS')
# ext4 superblock at 1024 bytes into the root partition
f.seek(p1['first']*512+1024)
sb=f.read(1024)
assert struct.unpack_from('<H',sb,0x38)[0]==0xEF53, 'root partition has no ext4 magic'
uuid_bytes=sb[0x68:0x78]
label=sb[0x78:0x88].split(b'\0')[0].decode('utf-8','replace')
blocks=struct.unpack_from('<I',sb,0x4)[0]
log_block=struct.unpack_from('<I',sb,0x18)[0]
print('ext4: uuid=%s label=%r blocks=%d block_size=%d' % (uuid.UUID(bytes=uuid_bytes), label, blocks, 1024<<log_block))
assert label=='ubuntu2604', 'root label is not ubuntu2604'
assert str(uuid.UUID(bytes=uuid_bytes))=='3ec35dde-c387-4e5a-b814-18556300989b', 'root UUID changed'
print('root filesystem: PASS')
PY
[ $? -eq 0 ] || bad "GPT/ext4 structural check"

# ESP contents through mtools' image@@offset syntax.
if command -v mdir >/dev/null 2>&1; then
    if mdir -i "$IMG@@1M" :: >/tmp/esp-list.txt 2>&1; then
        ok "ESP FAT filesystem readable"
        for f in bzImage initrd.img cmdline.txt vram.txt kexec.sh; do
            if mtype -i "$IMG@@1M" "::$f" >/dev/null 2>&1; then
                ok "ESP $f"
            else
                bad "ESP $f missing"
            fi
        done
        if mtype -i "$IMG@@1M" ::/cmdline.txt 2>/dev/null | grep -q 'root=LABEL=ubuntu2604'; then
            ok "ESP cmdline root label"
        else
            bad "ESP cmdline root label"
        fi
        if mtype -i "$IMG@@1M" ::/cmdline.txt 2>/dev/null | grep -q 'console=ttyTitania0'; then
            ok "ESP cmdline console=ttyTitania0"
        else
            bad "ESP cmdline console"
        fi
        if mtype -i "$IMG@@1M" ::/cmdline.txt 2>/dev/null | grep -q 'amdgpu.gttsize=13200'; then
            ok "ESP cmdline amdgpu.gttsize=13200"
        else
            bad "ESP cmdline missing the measured GTT size"
        fi
    else
        bad "ESP FAT filesystem not readable"
        cat /tmp/esp-list.txt
    fi
else
    bad "mtools not installed"
fi

# Optional: compare embedded partitions byte-for-byte with the built files.
hash_part() {
    python3 - "$IMG" "$1" "$2" <<'PY'
import sys, hashlib
path, off, size = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
h=hashlib.sha256(); f=open(path,'rb'); f.seek(off); left=size
while left:
    b=f.read(min(8<<20,left))
    if not b: raise SystemExit('short read')
    h.update(b); left-=len(b)
print(h.hexdigest())
PY
}
if [ -n "$ROOT_IMG" ]; then
    root_size=$(stat -c %s "$ROOT_IMG")
    root_hash=$(hash_part $((1024000*512)) "$root_size")
    file_hash=$(sha256sum "$ROOT_IMG" | awk '{print $1}')
    [ "$root_hash" = "$file_hash" ] && ok "embedded root matches $ROOT_IMG" || bad "embedded root differs from $ROOT_IMG"
    tail_off=$((1024000*512 + root_size))
    tail_size=$(( ( $(stat -c %s "$IMG")/512 - 34 - 1024000 + 1 ) * 512 - root_size ))
    if [ "$tail_size" -gt 0 ]; then
        if python3 - "$IMG" "$tail_off" "$tail_size" <<'PY'
import sys
path, off, size = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
f = open(path, 'rb'); f.seek(off); data = f.read(size)
raise SystemExit(0 if data == b'\0' * size else 1)
PY
        then
            ok "root partition tail is zero"
        else
            bad "root partition tail is not zero"
        fi
    fi
fi
if [ -n "$ESP_IMG" ]; then
    esp_hash=$(hash_part $((2048*512)) $(( (1023999-2048+1)*512 )))
    file_hash=$(sha256sum "$ESP_IMG" | awk '{print $1}')
    [ "$esp_hash" = "$file_hash" ] && ok "embedded ESP matches $ESP_IMG" || bad "embedded ESP differs from $ESP_IMG"
fi

echo
if [ "$fail" -eq 0 ]; then
    echo "IMAGE VALIDATION: PASS"
    sha256sum "$IMG"
else
    echo "IMAGE VALIDATION: FAIL ($fail checks)"
fi
exit "$fail"
