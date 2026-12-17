#!/bin/bash
# Build the PS5 LLM OS onto a USB SSD, on a Linux PC with Docker: minimal Ubuntu 26.04, no desktop, about 600 MiB of
# RAM used at idle, kernel 7.3.3 from ../kernel, ROCm 7.2.4, user ps5 with your SSH key, qwen4.service.
#
#   sudo ./build-ssd.sh --disk /dev/disk/by-id/usb-...  --boot-files DIR  --ssh-key ~/.ssh/id_ed25519.pub \
#                       [--kernel /var/tmp/ps5-kernel/staging] [--timezone Etc/UTC] [--dns "1.1.1.1 8.8.8.8"] \
#                       [--password-file FILE] [--no-rocm]
#
#   --disk        the whole USB SSD (EVERYTHING ON IT IS ERASED). Use its /dev/disk/by-id/ name.
#   --boot-files  a copy of the FAT partition of the USB drive your PS5 boots Linux from today (the ps5-linux image):
#                 vram.txt, kexec.sh, lib/ and ps5_autoloader/ are copied if present. bzImage, initrd.img and cmdline.txt
#                 are not used from it. ps5_autoloader/ (autoload.txt + ps5-linux-loader.elf) is not part of the ps5-linux
#                 image: only those have it who let an autoloader start the loader from the USB drive.
#   --ssh-key     public key(s) allowed to log in as ps5
#   --kernel      output of ../kernel/make-kernel.sh (default /var/tmp/ps5-kernel/staging)
#   --password-file  a file with the password for ps5 (else you are asked); sudo needs this password
#
# The steps are the ones that built the SSD this setup runs on (9 Dec 2026). See docs/03-linux-ssd.md.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DISK= BOOTF= KEY= KST=/var/tmp/ps5-kernel/staging TZONE=Etc/UTC DNS="1.1.1.1 8.8.8.8" PWF= ROCM=1 ALLOW_LOOP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --disk) DISK=$2; shift 2 ;;
    --boot-files) BOOTF=$2; shift 2 ;;
    --ssh-key) KEY=$2; shift 2 ;;
    --kernel) KST=$2; shift 2 ;;
    --timezone) TZONE=$2; shift 2 ;;
    --dns) DNS=$2; shift 2 ;;
    --password-file) PWF=$2; shift 2 ;;
    --no-rocm) ROCM=0; shift ;;
    --allow-loop) ALLOW_LOOP=1; shift ;;   # testing only: build into a loop device (a disk image file)
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
die() { echo "ERROR: $*" >&2; exit 1; }
[ "$(id -u)" = 0 ] || die "run with sudo"
command -v docker >/dev/null || die "needs docker"
[ -n "$DISK" ] && [ -n "$BOOTF" ] && [ -n "$KEY" ] || die "--disk, --boot-files and --ssh-key are required (see the top of this file)"
[ -f "$BOOTF/bzImage" ] || die "$BOOTF has no bzImage: it is not a copy of your ps5-linux USB drive's FAT partition (label boot)"
[ -s "$KEY" ] && grep -qE '^(ssh-|ecdsa-)' "$KEY" || die "$KEY is not an SSH public key"
[ -f "$KST/boot/vmlinuz-7.3.3" ] && [ -f "$KST/boot/initrd.img-7.3.3" ] && [ -d "$KST/lib/modules/7.3.3" ] \
  || die "no kernel in $KST: run ../kernel/make-kernel.sh first"
[ -z "$PWF" ] || [ -s "$PWF" ] || die "$PWF is empty"

docker build -q -t ps5llm-builder "$HERE" >/dev/null || die "docker build of the tool box failed"

# ---- the target disk: a whole USB disk, nothing mounted, not the PC's own system disk
DEV=$(readlink -f "$DISK")
[ -b "$DEV" ] || die "$DISK is not a block device"
[ "$(lsblk -dno TYPE "$DEV")" = disk ] || [ "$(lsblk -dno TYPE "$DEV")" = loop ] || die "$DEV is not a whole disk"
TRAN=$(lsblk -dno TRAN "$DEV" | tr -d ' ')
if [ "$TRAN" != usb ]; then
  [ "$ALLOW_LOOP" = 1 ] && [ "$(lsblk -dno TYPE "$DEV")" = loop ] || die "$DEV is not a USB disk (transport '$TRAN')"
fi
PARTS=$(lsblk -lnpo NAME "$DEV") || die "lsblk failed on $DEV"
for p in $PARTS; do
  findmnt -rn -S "$p" >/dev/null && die "$p is mounted: unmount it first"
  swapon --show=NAME --noheadings 2>/dev/null | grep -qxF "$p" && die "$p is in use as swap"
done
ROOTSRC=$(findmnt -no SOURCE / | sed 's/\[.*//')
echo "$PARTS" | grep -qxF "$ROOTSRC" && die "$DEV holds this PC's root file system"
SIZE=$(lsblk -bdno SIZE "$DEV")
[ "$SIZE" -ge $((30 * 1000 ** 3)) ] || die "$DEV is smaller than 30 GB"
case "$DEV" in *[0-9]) P1=${DEV}p1 P2=${DEV}p2 ;; *) P1=${DEV}1 P2=${DEV}2 ;; esac

lsblk -o NAME,SIZE,MODEL,SERIAL,TRAN,FSTYPE,LABEL "$DEV"
echo
echo "EVERYTHING ON $DEV ($(lsblk -dno MODEL "$DEV") $(numfmt --to=iec "$SIZE")) WILL BE ERASED."
read -r -p "Type the device name ($DEV) to continue: " answer
[ "$answer" = "$DEV" ] || die "not confirmed"
[ "$(readlink -f "$DISK")" = "$DEV" ] || die "$DISK changed while you answered"

B() { docker run --rm --privileged -v /dev:/dev "$@"; }

echo "== partitions: GPT, #2 FAT32 at 2048 (499 MiB, boot files), #1 ext4 from 1024000 to the end (root)"
echo "   (the layout of the ps5-linux USB drive, which the PS5 loader is known to read)"
B -i ps5llm-builder sh -c "wipefs -a '$DEV' >/dev/null && sfdisk -q --wipe always --wipe-partitions always '$DEV'" <<SF
label: gpt
unit: sectors
first-lba: 34
$P1 : start=1024000, type=0FC63DAF-8483-4772-8E79-3D69D8477DE4, name="primary"
$P2 : start=2048, size=1021952, type=C12A7328-F81F-11D2-BA4B-00A0C93EC93B, name="primary"
SF
partprobe "$DEV" 2>/dev/null || blockdev --rereadpt "$DEV" || true
udevadm settle
[ -b "$P1" ] && [ -b "$P2" ] || die "partitions $P1 / $P2 did not appear"
B ps5llm-builder sh -c "mkfs.ext4 -q -F -L ps5llm '$P1' && mkfs.fat -F 32 -s 8 -S 512 -R 32 -f 2 -h 0 -n PS5LLMBOOT '$P2' >/dev/null"
FAT_UUID=$(blkid -s UUID -o value "$P2")

M=$(mktemp -d /tmp/ps5llm-root.XXXXXX)
cleanup() { umount "$M/boot/efi" 2>/dev/null || true; umount "$M" 2>/dev/null || true; rmdir "$M" 2>/dev/null || true; }
trap cleanup EXIT
mount "$P1" "$M"

echo "== Ubuntu 26.04 minbase (mmdebstrap, a few minutes)"
PKGS=$(grep -vE '^\s*(#|$)' "$HERE/packages.txt" | tr '\n' ',' | sed 's/,$//')
docker run --rm --privileged -v "$M":/target ps5llm-builder mmdebstrap --variant=minbase --mode=root \
  --format=directory --skip=check/empty --aptopt='Acquire::Retries "3"' --include="$PKGS" resolute /target \
  "deb http://archive.ubuntu.com/ubuntu resolute main restricted universe multiverse" \
  "deb http://archive.ubuntu.com/ubuntu resolute-updates main restricted universe multiverse" \
  "deb http://security.ubuntu.com/ubuntu resolute-security main restricted universe multiverse"

echo "== configure"
KD=$(mktemp -d); cp "$KEY" "$KD/authorized_keys"
docker run --rm --privileged -v "$M":/target -v "$HERE":/kit:ro -v "$KD":/keys:ro \
  -e FAT_UUID="$FAT_UUID" -e TZONE="$TZONE" -e DNS="$DNS" -e ROCM="$ROCM" ps5llm-builder bash /kit/configure.sh
rm -rf "$KD"

echo "== password for ps5 (sudo asks for it; SSH logins use your key)"
if [ -n "$PWF" ]; then
  { printf 'ps5:'; head -n1 "$PWF"; } | docker run --rm -i -v "$M":/target ps5llm-builder chroot /target chpasswd
else
  until docker run --rm -it -v "$M":/target ps5llm-builder chroot /target passwd ps5; do echo "again:"; done
fi

echo "== boot partition: kernel 7.3.3, boot line, your drive's other boot files"
mkdir -p "$M/boot/efi"; mount "$P2" "$M/boot/efi"
F="$M/boot/efi"
if [ -d "$BOOTF/ps5_autoloader" ]; then cp -r "$BOOTF/ps5_autoloader" "$F/"
else echo "note: no ps5_autoloader/ in $BOOTF: fine, start the ps5-linux loader the way you do today (docs/03-linux-ssd.md, 3.2)"; fi
for f in vram.txt kexec.sh; do [ -f "$BOOTF/$f" ] && cp "$BOOTF/$f" "$F/"; done
[ -d "$BOOTF/lib" ] && cp -r "$BOOTF/lib" "$F/"
[ -f "$F/vram.txt" ] || { echo 0x20000000 > "$F/vram.txt"; echo "note: no vram.txt in $BOOTF: wrote the ps5-linux image's value, 0x20000000 = 512 MiB"; }
cp "$HERE/cmdline.txt" "$F/cmdline.txt"
"$HERE/../kernel/install-kernel.sh" "$M" "$F" "$KST" >/dev/null
sync
echo
ls -la "$F"
df -h "$M" "$F"
echo
echo "Done. Unplug the SSD, plug it into the PS5's rear USB port INSTEAD of the ps5-linux drive and start Linux as"
echo "before. Then: ssh ps5@<the PS5's address>  (docs/03-linux-ssd.md, 'First boot')."
