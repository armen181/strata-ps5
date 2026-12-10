#!/usr/bin/env python3
"""Deploy and drive the native title PPSA99584 for speed experiments.

Steps (each one explicit):
  backup  DIR            download /data/homebrew/PPSA99584 into a new local DIR
  upload  [ARTIFACT]     upload a built title (eboot.bin and param.json last)
  conf    FILE           replace /data/strata/engine.conf with a local file
  getconf                print /data/strata/engine.conf
  relaunch               kill only PPSA99584 and start it again (relaunch.elf)
  wait    [--build ID]   poll /health until the title answers (and has build ID)

Needs the console's FTP server on 2121 (ftpsrv.elf, started through elfldr on
9021) and the title API on 8080. Never touches another title.
"""
import argparse
import io
import json
import sys
import time
import urllib.request
from ftplib import FTP, error_perm
from pathlib import Path
from posixpath import dirname, join

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from console import run_elf  # noqa: E402

TITLE = "PPSA99584"
REMOTE = "/data/homebrew/" + TITLE
CONF = "/data/strata/engine.conf"
DEFAULT_ARTIFACT = HERE.parents[1] / ".cache/engine-build/kit/dist" / TITLE


def ftp_open(a):
    ftp = FTP()
    ftp.connect(a.host, a.ftp_port, timeout=30)
    ftp.login()
    return ftp


def listing(ftp, path):
    prev = ftp.pwd()
    ftp.cwd(path)
    try:
        return [(n, f) for n, f in ftp.mlsd() if n not in {".", ".."}]
    finally:
        ftp.cwd(prev)


def backup(a):
    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=False)
    ftp = ftp_open(a)
    count = total = 0

    def walk(remote, local):
        nonlocal count, total
        local.mkdir(parents=True, exist_ok=True)
        for name, facts in listing(ftp, remote):
            r, l = join(remote, name), local / name
            if facts.get("type") == "dir":
                walk(r, l)
            else:
                with l.open("wb") as fh:
                    ftp.retrbinary("RETR " + r, fh.write, blocksize=256 * 1024)
                count += 1
                total += l.stat().st_size
    walk(REMOTE, out)
    ftp.quit()
    print(json.dumps({"backup": str(out), "files": count, "bytes": total}))


def ensure(ftp, path):
    cur = ""
    for part in path.strip("/").split("/"):
        cur += "/" + part
        try:
            ftp.mkd(cur)
        except error_perm as e:
            if not str(e).startswith("550"):
                raise


def remove(ftp, path):
    try:
        ftp.sendcmd("DELE " + path)
    except error_perm as e:
        if not str(e).startswith("550"):
            raise


def put(ftp, data_or_path, remote):
    tmp = join(dirname(remote), "." + remote.rsplit("/", 1)[-1] + ".upload")
    ensure(ftp, dirname(remote))
    remove(ftp, tmp)
    if isinstance(data_or_path, (bytes, bytearray)):
        ftp.storbinary("STOR " + tmp, io.BytesIO(data_or_path), blocksize=256 * 1024)
    else:
        with Path(data_or_path).open("rb") as fh:
            ftp.storbinary("STOR " + tmp, fh, blocksize=256 * 1024)
    remove(ftp, remote)
    ftp.rename(tmp, remote)


def upload(a):
    art = Path(a.artifact)
    critical = [art / "eboot.bin", art / "sce_sys/param.json"]
    for c in critical:
        if not c.is_file():
            raise SystemExit(f"missing {c}")
    files = sorted(p for p in art.rglob("*") if p.is_file() and p not in critical) + critical
    ftp = ftp_open(a)
    for i, local in enumerate(files, 1):
        rel = local.relative_to(art).as_posix()
        put(ftp, local, join(REMOTE, rel))
        if a.verbose:
            print(f"[{i}/{len(files)}] {rel}", flush=True)
    names = {n for n, _ in listing(ftp, REMOTE)}
    ftp.quit()
    assert "eboot.bin" in names
    print(json.dumps({"uploaded": len(files), "to": REMOTE}))


def conf(a):
    data = Path(a.file).read_bytes()
    ftp = ftp_open(a)
    put(ftp, data, CONF)
    ftp.quit()
    print(json.dumps({"conf": CONF, "bytes": len(data)}))


def getconf(a):
    ftp = ftp_open(a)
    b = io.BytesIO()
    ftp.retrbinary("RETR " + CONF, b.write)
    ftp.quit()
    sys.stdout.write(b.getvalue().decode())


def health(a, timeout=5):
    with urllib.request.urlopen(f"http://{a.host}:{a.api_port}/health", timeout=timeout) as r:
        return json.loads(r.read())


def relaunch(a):
    meta, _ = run_elf(a.host, 9021, HERE / "relaunch.elf", timeout=60)
    r = meta.get("result", {})
    ok = r.get("ours") and r.get("launch_rc", -1) >= 0
    print(json.dumps({"relaunch": "ok" if ok else "check", "result": r, "error": meta.get("error")}))
    if not ok:
        raise SystemExit(2)


def wait(a):
    start = time.monotonic()
    last = None
    while time.monotonic() - start < a.timeout:
        try:
            h = health(a)
            if not a.build or h.get("build") == a.build:
                print(json.dumps({"ready_s": round(time.monotonic() - start, 1), "build": h.get("build"),
                                  "status": h.get("status")}))
                return
            last = h.get("build")
        except Exception as e:  # title restarting
            last = str(e)
        time.sleep(3)
    raise SystemExit(f"title not ready after {a.timeout}s (last: {last})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="<ps5-ip>")
    p.add_argument("--ftp-port", type=int, default=2121)
    p.add_argument("--api-port", type=int, default=8080)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("backup"); s.add_argument("dir"); s.set_defaults(fn=backup)
    s = sub.add_parser("upload"); s.add_argument("artifact", nargs="?", default=str(DEFAULT_ARTIFACT))
    s.add_argument("-v", "--verbose", action="store_true"); s.set_defaults(fn=upload)
    s = sub.add_parser("conf"); s.add_argument("file"); s.set_defaults(fn=conf)
    s = sub.add_parser("getconf"); s.set_defaults(fn=getconf)
    s = sub.add_parser("relaunch"); s.set_defaults(fn=relaunch)
    s = sub.add_parser("wait"); s.add_argument("--build"); s.add_argument("--timeout", type=float, default=600)
    s.set_defaults(fn=wait)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
