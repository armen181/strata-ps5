#!/usr/bin/env python3
"""Small FTP helper for the console (etaHEN FTP, anonymous), PS5 OS mode.

  ps5ftp.py ls PATH...                 list
  ps5ftp.py get REMOTE [LOCAL]         download (to stdout if no LOCAL)
  ps5ftp.py tail REMOTE [BYTES]        last BYTES (default 4000) of a text file
  ps5ftp.py put LOCAL REMOTE           upload to REMOTE.upload, check size, then rename to REMOTE
  ps5ftp.py putdir LOCALDIR REMOTEDIR  upload a folder (files named eboot.bin and param.json last)
  ps5ftp.py mkdir PATH...              create directories (parents too)
  ps5ftp.py chmod MODE PATH...         SITE CHMOD
  ps5ftp.py write REMOTE TEXT          write a small text file (PS5LM control requests)
  ps5ftp.py size REMOTE                print the size

Writes only where it is told to. Never deletes anything except its own REMOTE.upload temp file.
"""
import io
import sys
import time
from ftplib import FTP, error_perm
from pathlib import Path
from posixpath import dirname, join

import os
HOST, PORT = "<ps5-ip>", int(os.environ.get("PS5_FTP_PORT", "1337"))


def conn():
    f = FTP()
    f.connect(HOST, PORT, timeout=60)
    f.login()
    f.voidcmd("TYPE I")
    return f


def mkdirs(f, path):
    cur = ""
    for part in path.strip("/").split("/"):
        cur += "/" + part
        try:
            f.mkd(cur)
        except error_perm as e:
            if not str(e).startswith("550"):
                raise


def size(f, path):
    try:
        return f.size(path)
    except error_perm:
        return None


def put(f, local, remote):
    local = Path(local)
    total = local.stat().st_size
    tmp = join(dirname(remote), "." + remote.rsplit("/", 1)[-1] + ".upload")
    mkdirs(f, dirname(remote))
    if size(f, tmp) is not None:
        f.sendcmd("DELE " + tmp)
    sent = [0, time.monotonic(), time.monotonic()]

    def cb(block):
        sent[0] += len(block)
        now = time.monotonic()
        if total > 256 << 20 and now - sent[2] > 10:
            sent[2] = now
            print(f"  {sent[0] / 1e9:.2f} / {total / 1e9:.2f} GB  {sent[0] / 1e6 / (now - sent[1]):.0f} MB/s", flush=True)

    with local.open("rb") as fh:
        f.storbinary("STOR " + tmp, fh, blocksize=1 << 20, callback=cb)
    got = size(f, tmp)
    if got != total:
        raise SystemExit(f"size mismatch after upload: {got} != {total} ({tmp} kept)")
    if size(f, remote) is not None:
        f.sendcmd("DELE " + remote)
    f.rename(tmp, remote)
    dt = time.monotonic() - sent[1]
    return total, dt


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    f = conn()
    if cmd == "ls":
        for p in args:
            print("==", p)
            lines = []
            try:
                f.retrlines("LIST " + p, lines.append)
            except error_perm as e:
                print("   ERR", e)
            for l in lines:
                print("  ", l)
    elif cmd == "get":
        b = io.BytesIO()
        f.retrbinary("RETR " + args[0], b.write)
        if len(args) > 1:
            Path(args[1]).write_bytes(b.getvalue())
            print(f"{args[0]} -> {args[1]} ({len(b.getvalue())} bytes)")
        else:
            sys.stdout.write(b.getvalue().decode(errors="replace"))
    elif cmd == "tail":
        n = int(args[1]) if len(args) > 1 else 4000
        s = size(f, args[0])
        if s is None:
            raise SystemExit(f"{args[0]}: not found")
        b = io.BytesIO()
        f.retrbinary("RETR " + args[0], b.write, rest=max(0, s - n))
        sys.stdout.write(b.getvalue().decode(errors="replace"))
    elif cmd == "put":
        total, dt = put(f, args[0], args[1])
        print(f"put {args[1]}: {total} bytes in {dt:.1f} s ({total / 1e6 / max(dt, 1e-6):.0f} MB/s)")
    elif cmd == "putdir":
        root = Path(args[0])
        last = {"eboot.bin", "param.json"}
        files = sorted(p for p in root.rglob("*") if p.is_file())
        files = [p for p in files if p.name not in last] + [p for p in files if p.name in last]
        t0, n = time.monotonic(), 0
        for p in files:
            rel = p.relative_to(root).as_posix()
            n += put(f, p, join(args[1], rel))[0]
        print(f"putdir {args[1]}: {len(files)} files, {n} bytes in {time.monotonic() - t0:.1f} s")
    elif cmd == "mkdir":
        for p in args:
            mkdirs(f, p)
        print("ok")
    elif cmd == "chmod":
        for p in args[1:]:
            print(p, f.sendcmd(f"SITE CHMOD {args[0]} {p}"))
    elif cmd == "write":
        mkdirs(f, dirname(args[0]))
        f.storbinary("STOR " + args[0], io.BytesIO((args[1] + "\n").encode()))
        print("wrote", args[0])
    elif cmd == "size":
        print(size(f, args[0]))
    else:
        raise SystemExit(__doc__)
    f.quit()


if __name__ == "__main__":
    main()
