#!/usr/bin/env bash
# Make the PS5's M.2 drive Linux data storage at /data, in the layout the PS5 OS booted with
# without a format prompt (checked on 1 Nov 2026, see docs/02-m2-ssd.md):
#
#   GPT, one partition from sector 2048 to the end, type 8300 (Linux filesystem), name "ps5-data"
#   ext4, label "ps5-data", mounted at /data by fstab: LABEL=ps5-data /data ext4 defaults,nofail 0 2
#
#   sudo ./prepare-m2.sh --check                 show the drive and whether it already has this layout
#   sudo ./prepare-m2.sh /dev/nvme0n1            print what would be done (nothing is written)
#   sudo ./prepare-m2.sh /dev/nvme0n1 --apply    ERASE the drive and create the layout (asks you to type the name)
#
# Everything on the drive is erased, including a PS5 "extended storage" format and the games on it.
# Linux must boot from USB: this script refuses the drive that holds / or any mounted partition.
set -Eeuo pipefail

LABEL=ps5-data
MOUNTPOINT=/data
FSTAB_LINE="LABEL=$LABEL $MOUNTPOINT ext4 defaults,nofail 0 2"
OWNER=${SUDO_USER:-ps5}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
say() { printf '%s\n' "$*"; }

check() {
    say "NVMe drives:"
    lsblk -o NAME,SIZE,MODEL,TRAN,TYPE,FSTYPE,LABEL,PARTLABEL,MOUNTPOINTS -e 7 | grep -E '^NAME|nvme' || say "  none found"
    local part
    part=$(blkid -L "$LABEL" 2>/dev/null || true)
    if [[ -z "$part" ]]; then
        say "No filesystem labelled $LABEL. The M.2 is not Linux data storage yet (or the PS5 OS formatted it)."
        return 1
    fi
    local disk start type name fstype
    disk=/dev/$(lsblk -no PKNAME "$part")
    start=$(cat "/sys/class/block/$(basename "$part")/start")
    type=$(lsblk -no PARTTYPE "$part")
    name=$(lsblk -no PARTLABEL "$part")
    fstype=$(lsblk -no FSTYPE "$part")
    say "Found $part on $disk: start sector $start, type $type, name '$name', $fstype"
    local ok=1
    [[ "$(lsblk -no PTTYPE "$disk")" == gpt ]] || { say "  - partition table is not GPT"; ok=0; }
    [[ "$start" == 2048 ]] || { say "  - partition does not start at sector 2048"; ok=0; }
    [[ "${type,,}" == 0fc63daf-8483-4772-8e79-3d69d8477de4 ]] || { say "  - type is not 8300 (Linux filesystem)"; ok=0; }
    [[ "$name" == "$LABEL" ]] || { say "  - partition name is not $LABEL"; ok=0; }
    [[ "$fstype" == ext4 ]] || { say "  - filesystem is not ext4"; ok=0; }
    [[ "$(lsblk -ln -o NAME "$disk" | wc -l)" == 2 ]] || { say "  - the drive has more than one partition"; ok=0; }
    grep -qxF "$FSTAB_LINE" /etc/fstab || { say "  - /etc/fstab lacks: $FSTAB_LINE"; ok=0; }
    if [[ $ok == 1 ]]; then say "Layout OK."; else say "Layout differs from the tested one."; return 1; fi
}

[[ $EUID -eq 0 ]] || die "run as root (sudo)"
if [[ "${1:-}" == --check ]]; then check; exit $?; fi
for tool in sgdisk mkfs.ext4 lsblk blkid partprobe findmnt; do
    command -v "$tool" >/dev/null || die "missing $tool (sudo apt install gdisk e2fsprogs parted util-linux)"
done

DEV=${1:-}
APPLY=0
[[ "${2:-}" == --apply ]] && APPLY=1
[[ -n "$DEV" ]] || { sed -n '2,13p' "$0"; exit 2; }
[[ -b "$DEV" ]] || die "$DEV is not a block device"
[[ "$(lsblk -dno TYPE "$DEV")" == disk ]] || die "$DEV is not a whole disk (give /dev/nvme0n1, not a partition)"
[[ "$(lsblk -dno TRAN "$DEV")" == nvme ]] || die "$DEV is not an NVMe drive (the M.2 slot is NVMe; the boot stick is USB)"
PARTS=$(lsblk -lnpo NAME "$DEV") || die "lsblk failed on $DEV"
for p in $PARTS; do
    findmnt -rn -S "$p" >/dev/null && die "$p is mounted"
    swapon --show=NAME --noheadings 2>/dev/null | grep -qxF "$p" && die "$p is in use as swap"
done
ROOT_DISK=$(lsblk -no PKNAME "$(findmnt -no SOURCE /)" 2>/dev/null || true)
[[ "/dev/$ROOT_DISK" != "$DEV" ]] || die "$DEV holds the running Linux root"

PART=${DEV}p1
SIZE=$(lsblk -dno SIZE "$DEV")
MODEL=$(lsblk -dno MODEL "$DEV")

say "Drive : $DEV  $SIZE  $MODEL"
lsblk -o NAME,SIZE,FSTYPE,LABEL,PARTLABEL "$DEV"
say ""
say "Plan:"
say "  1. sgdisk --zap-all $DEV                                  (erase the partition tables)"
say "  2. sgdisk -n 1:2048:0 -t 1:8300 -c 1:$LABEL $DEV        (GPT, one partition from sector 2048)"
say "  3. mkfs.ext4 -L $LABEL $PART"
say "  4. mkdir -p $MOUNTPOINT; add to /etc/fstab: $FSTAB_LINE"
say "  5. mount $MOUNTPOINT; chown $OWNER:$OWNER $MOUNTPOINT"
if [[ $APPLY != 1 ]]; then
    say ""
    say "Nothing was changed. Run again with --apply to do it."
    exit 0
fi

if ! grep -qxF "$FSTAB_LINE" /etc/fstab && grep -q "[[:space:]]$MOUNTPOINT[[:space:]]" /etc/fstab; then
    die "/etc/fstab already mounts something at $MOUNTPOINT; fix it by hand first (nothing was changed)"
fi

say ""
say "EVERYTHING ON $DEV ($SIZE, $MODEL) WILL BE ERASED."
read -r -p "Type the device name ($DEV) to continue: " answer
[[ "$answer" == "$DEV" ]] || die "not confirmed; nothing was changed"

sgdisk --zap-all "$DEV"
sgdisk -n 1:2048:0 -t 1:8300 -c "1:$LABEL" "$DEV"
partprobe "$DEV"; udevadm settle
for _ in $(seq 1 20); do [[ -b "$PART" ]] && break; sleep 0.5; done
[[ -b "$PART" ]] || die "$PART did not appear"
mkfs.ext4 -F -L "$LABEL" "$PART"

mkdir -p "$MOUNTPOINT"
if ! grep -qxF "$FSTAB_LINE" /etc/fstab; then
    cp -a /etc/fstab "/etc/fstab.before-ps5-data.$(date +%Y%m%d-%H%M%S)"
    grep -q "[[:space:]]$MOUNTPOINT[[:space:]]" /etc/fstab && die "/etc/fstab already mounts something at $MOUNTPOINT; fix it by hand"
    printf '%s\n' "$FSTAB_LINE" >> /etc/fstab
fi
systemctl daemon-reload 2>/dev/null || true
mount "$MOUNTPOINT"
chown "$OWNER:$OWNER" "$MOUNTPOINT"
say ""
check
df -h "$MOUNTPOINT"
say ""
say "Done. Next time you start the PS5 OS: if it ever offers to format the M.2, DECLINE (docs/02-m2-ssd.md)."
