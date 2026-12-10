#!/usr/bin/env python3
"""Download Qwen3.8-Flash-Next IQ2_XS (2 shards) to the M.2, resuming on restart.

Pins are setup.py's ISTA_FILES: sizes and SHA-256 from the Hub's LFS pointers.
Everything lands in /data/models/qwen38-iq2-xs/ (the M.2, never the USB root).
"""
import hashlib
import os
import sys
import time
import urllib.request

REPO = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
REV = "main"
DEST = "/data/models/qwen38-iq2-xs"

FILES = [
    ("IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
     "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
     39225954592, "92cee27ae5bbadcd732416a0f7a7f0acc092399dbbe8f5a5efa707c2ec0a49d7"),
    ("IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf",
     "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf",
     28800138432, "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"),
]

CHUNK = 4 << 20


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch(remote, local, size, digest):
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{remote}"
    part = local + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0

    if os.path.exists(local) and os.path.getsize(local) == size:
        print(f"  {os.path.basename(local)}: already complete", flush=True)
    else:
        for attempt in range(1, 6):
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if have >= size:
                break
            print(f"  {os.path.basename(local)}: resume at {have/2**30:.2f}/"
                  f"{size/2**30:.2f} GiB (attempt {attempt})", flush=True)
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
            t0 = time.monotonic()
            last = t0
            try:
                with urllib.request.urlopen(req, timeout=120) as r, \
                        open(part, "ab") as f:
                    while True:
                        b = r.read(CHUNK)
                        if not b:
                            break
                        f.write(b)
                        have += len(b)
                        now = time.monotonic()
                        if now - last > 20:
                            rate = have / 2**20 / max(now - t0, 1e-9)
                            eta = (size - have) / 2**20 / max(rate, 1e-9) / 60
                            print(f"    {have/2**30:6.2f} GiB  {rate:5.1f} MiB/s  "
                                  f"eta {eta:5.1f} min", flush=True)
                            last = now
            except Exception as e:
                print(f"    interrupted: {type(e).__name__}: {e}", flush=True)
                time.sleep(5)
                continue
            if have >= size:
                os.replace(part, local)
                break
        if not os.path.exists(local):
            print("  FAILED to complete", flush=True)
            return False

    print("  verifying sha256 (this reads the whole file)...", flush=True)
    got = sha256_of(local)
    if got != digest:
        print(f"  SHA MISMATCH\n    want {digest}\n    got  {got}", flush=True)
        return False
    print("  sha256 OK", flush=True)
    return True


def main():
    os.makedirs(DEST, exist_ok=True)
    print(f"== destination {DEST}", flush=True)
    st = os.statvfs(DEST)
    free = st.f_bavail * st.f_frsize
    need = sum(f[2] for f in FILES)
    print(f"  free {free/2**30:.1f} GiB, need {need/2**30:.2f} GiB", flush=True)
    if free < need + (10 << 30):
        print("  not enough space (want 10 GiB headroom)", flush=True)
        return 1
    ok = True
    for remote, local, size, digest in FILES:
        ok = fetch(remote, os.path.join(DEST, local), size, digest) and ok
        if not ok:
            break
    print("== DONE" if ok else "== FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
