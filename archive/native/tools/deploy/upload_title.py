import sys
from ftplib import FTP, error_perm
from pathlib import Path
from posixpath import dirname, join

host, port, user, password, title_id, artifact_name = sys.argv[1:]
artifact = Path(artifact_name)
root = "/data/homebrew"

def code(e): return str(e).split(maxsplit=1)[0]
def names(ftp, path):
    prev = ftp.pwd(); ftp.cwd(path)
    try: return {n for n, _ in ftp.mlsd() if n not in {".", ".."}}
    finally: ftp.cwd(prev)
def ensure(ftp, path):
    cur = ""
    for part in path.strip("/").split("/"):
        cur += "/" + part
        try: ftp.mkd(cur)
        except error_perm as e:
            if code(e) != "550": raise
def remove(ftp, path):
    try: ftp.sendcmd("DELE " + path); return True
    except error_perm as e:
        t = str(e).lower()
        if code(e) == "550" and ("no such" in t or "not found" in t): return False
        raise
def upload(ftp, local, remote):
    tmp = join(dirname(remote), "." + remote.rsplit("/", 1)[-1] + ".upload")
    ensure(ftp, dirname(remote)); remove(ftp, tmp)
    with local.open("rb") as fh: ftp.storbinary("STOR " + tmp, fh, blocksize=256*1024)
    remove(ftp, remote); ftp.rename(tmp, remote)

critical = [artifact / "eboot.bin", artifact / "sce_sys/param.json"]
files = sorted(p for p in artifact.rglob("*") if p.is_file() and p not in critical) + critical
with FTP() as ftp:
    ftp.connect(host, int(port), timeout=20); ftp.login(user, password)
    remote_root = join(root, title_id)
    for i, local in enumerate(files, 1):
        rel = local.relative_to(artifact).as_posix()
        print(f"[{i}/{len(files)}] {rel}", flush=True)
        upload(ftp, local, join(remote_root, rel))
    assert "eboot.bin" in names(ftp, remote_root)
    assert "param.json" in names(ftp, join(remote_root, "sce_sys"))
print("deployed", len(files), "files to", remote_root)
