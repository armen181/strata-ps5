#!/usr/bin/env python3
"""Create the PS5 GPT disk image from the source ESP and a built root ext4.

The source image's partition table is kept: p1 is the root partition, p2 is the
EFI System Partition, the ESP starts at 1 MiB and the root starts at 500 MiB.
Only the root partition's end is moved to the requested image size.

Usage:
    make_gpt.py --root root.ext4 --esp ps5-esp-clean.vfat \
                --out strata-ps5.img --size 20G
"""
import argparse
import os
import struct
import sys
import uuid
import zlib

SECTOR = 512
ENTRY_COUNT = 128
ENTRY_SIZE = 128
ENTRIES_SECTORS = ENTRY_COUNT * ENTRY_SIZE // SECTOR  # 32

# Copied from ~/Downloads/ps5-esp.vfat (the source image's GPT).
DISK_GUID = uuid.UUID("6aae1637-16c8-459f-85f7-dc6c22e7faca")
ROOT_TYPE = uuid.UUID("0fc63daf-8483-4772-8e79-3d69d8477de4")
ROOT_UNIQUE = uuid.UUID("c11da9ee-8645-4e8e-9271-cd33fe54291e")
ESP_TYPE = uuid.UUID("c12a7328-f81f-11d2-ba4b-00a0c93ec93b")
ESP_UNIQUE = uuid.UUID("1e1f8154-deec-47bc-bebc-8b2aac50bb64")
ESP_FIRST_LBA = 2048
ESP_LAST_LBA = 1023999  # 499 MiB
ROOT_FIRST_LBA = 1024000  # 500 MiB


def parse_size(text: str) -> int:
    text = text.strip().lower()
    mult = 1
    for suffix, m in (("gib", 1024**3), ("gb", 10**9), ("g", 1024**3),
                      ("mib", 1024**2), ("mb", 10**6), ("m", 1024**2),
                      ("kib", 1024), ("kb", 10**3), ("k", 1024)):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
            mult = m
            break
    return int(float(text) * mult)


def make_entry(type_guid, unique_guid, first, last, attrs, name):
    e = bytearray(ENTRY_SIZE)
    e[0:16] = type_guid.bytes_le
    e[16:32] = unique_guid.bytes_le
    struct.pack_into("<QQQ", e, 32, first, last, attrs)
    encoded = name.encode("utf-16le")
    e[56:56 + len(encoded)] = encoded
    return bytes(e)


def write_header(total_lba, entries_lba, header_lba, entries_crc, header_crc=0):
    h = bytearray(92)
    h[0:8] = b"EFI PART"
    struct.pack_into("<I", h, 8, 0x00010000)       # revision
    struct.pack_into("<I", h, 12, 92)              # header size
    struct.pack_into("<I", h, 16, header_crc)
    struct.pack_into("<I", h, 20, 0)               # reserved
    struct.pack_into("<Q", h, 24, header_lba)      # current LBA
    struct.pack_into("<Q", h, 32, total_lba - 1 if header_lba == 1 else 1)  # backup LBA
    struct.pack_into("<Q", h, 40, 34)              # first usable
    struct.pack_into("<Q", h, 48, total_lba - 34)  # last usable
    h[56:72] = DISK_GUID.bytes_le
    struct.pack_into("<Q", h, 72, entries_lba)
    struct.pack_into("<I", h, 80, ENTRY_COUNT)
    struct.pack_into("<I", h, 84, ENTRY_SIZE)
    struct.pack_into("<I", h, 88, entries_crc)
    if header_crc == 0:
        struct.pack_into("<I", h, 16, zlib.crc32(h) & 0xFFFFFFFF)
    return bytes(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--esp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", required=True, help="e.g. 20G, 20GiB, 21474836480")
    args = ap.parse_args()

    total = parse_size(args.size)
    if total % SECTOR:
        sys.exit("image size must be a multiple of 512 bytes")
    total_lba = total // SECTOR
    if total_lba < 1_100_000:
        sys.exit("image is too small for the PS5 partition layout")

    root_last = total_lba - 34
    if root_last <= ROOT_FIRST_LBA:
        sys.exit("no room for the root partition")
    root_bytes = (root_last - ROOT_FIRST_LBA + 1) * SECTOR
    esp_bytes = (ESP_LAST_LBA - ESP_FIRST_LBA + 1) * SECTOR

    for path, need in ((args.root, root_bytes), (args.esp, esp_bytes)):
        have = os.path.getsize(path)
        if have > need:
            sys.exit(f"{path} is {have} bytes, partition is only {need}")
        print(f"{os.path.basename(path)}: {have} bytes, partition {need} bytes")

    entries = bytearray(ENTRY_COUNT * ENTRY_SIZE)
    entries[0:ENTRY_SIZE] = make_entry(ROOT_TYPE, ROOT_UNIQUE, ROOT_FIRST_LBA,
                                       root_last, 0, "primary")
    entries[ENTRY_SIZE:2 * ENTRY_SIZE] = make_entry(ESP_TYPE, ESP_UNIQUE,
                                                    ESP_FIRST_LBA, ESP_LAST_LBA,
                                                    0, "primary")
    entries_crc = zlib.crc32(entries) & 0xFFFFFFFF

    # A sparse file makes the copy fast on filesystems that support it.
    with open(args.out, "wb") as f:
        f.truncate(total)

    with open(args.out, "r+b") as f:
        # Protective MBR.
        mbr = bytearray(SECTOR)
        mbr[446] = 0x00
        mbr[450] = 0xEE
        struct.pack_into("<I", mbr, 454, 1)
        struct.pack_into("<I", mbr, 458, min(total_lba - 1, 0xFFFFFFFF))
        mbr[510:512] = b"\x55\xaa"
        f.seek(0)
        f.write(mbr)

        # Primary GPT.
        f.seek(1 * SECTOR)
        f.write(write_header(total_lba, 2, 1, entries_crc))
        f.seek(2 * SECTOR)
        f.write(entries)

        # Backup entries and header.
        f.seek((total_lba - 1 - ENTRIES_SECTORS) * SECTOR)
        f.write(entries)
        f.seek((total_lba - 1) * SECTOR)
        f.write(write_header(total_lba, total_lba - 1 - ENTRIES_SECTORS,
                             total_lba - 1, entries_crc))

        print(f"image: {args.out} ({total} bytes, {total / 1024**3:.2f} GiB)")
        print(f"p1 root : LBA {ROOT_FIRST_LBA}..{root_last} ({root_bytes} bytes)")
        print(f"p2 ESP  : LBA {ESP_FIRST_LBA}..{ESP_LAST_LBA} ({esp_bytes} bytes)")

        # Copy the payloads at their exact offsets.
        for path, offset in ((args.esp, ESP_FIRST_LBA * SECTOR),
                             (args.root, ROOT_FIRST_LBA * SECTOR)):
            print(f"copying {path} -> offset {offset}")
            f.seek(offset)
            with open(path, "rb") as src:
                while True:
                    chunk = src.read(8 << 20)
                    if not chunk:
                        break
                    f.write(chunk)

    # Fill any tail of the root partition with zeros (the root ext4 already
    # ends before it; this keeps the sparse file honest).
    print("done")


if __name__ == "__main__":
    main()
