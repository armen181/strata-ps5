#!/usr/bin/env python3
"""Download one file from a public Hugging Face repo with parallel range requests, then check its sha256.
usage: hf_get.py URL OUT SIZE SHA256 [THREADS]
Writes OUT.part, renames it to OUT only when the size and sha256 match."""
import hashlib, os, sys, threading, time, urllib.request

url, out, size, want = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].lower()
threads = int(sys.argv[5]) if len(sys.argv) > 5 else 6
part = out + ".part"
CH = 64 << 20
fd0 = os.open(part, os.O_WRONLY | os.O_CREAT, 0o644)
os.ftruncate(fd0, size)
os.close(fd0)
todo = list(range(0, size, CH))
lock = threading.Lock()
done = [0]
failed = []


def worker():
    fd = os.open(part, os.O_WRONLY)
    while True:
        with lock:
            if not todo or failed:
                break
            start = todo.pop(0)
        end = min(start + CH, size) - 1
        for attempt in range(10):
            pos = start
            try:
                req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (start, end)})
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status != 206:
                        raise RuntimeError("HTTP %d, expected 206" % r.status)
                    while pos <= end:
                        b = r.read(min(1 << 20, end + 1 - pos))
                        if not b:
                            break
                        os.pwrite(fd, b, pos)
                        pos += len(b)
                if pos != end + 1:
                    raise RuntimeError("short read %d of %d" % (pos - start, end + 1 - start))
                break
            except Exception as e:  # retry this piece from its start
                print("piece %d try %d: %s" % (start // CH, attempt + 1, e), flush=True)
                time.sleep(2 + 3 * attempt)
        else:
            with lock:
                failed.append(start)
            break
        with lock:
            done[0] += end + 1 - start
    os.close(fd)


t0 = time.time()
ts = [threading.Thread(target=worker, daemon=True) for _ in range(threads)]
for t in ts:
    t.start()
while any(t.is_alive() for t in ts):
    time.sleep(10)
    el = time.time() - t0
    print("%s %.2f / %.2f GB  %.0f MB/s" % (time.strftime("%H:%M:%S"), done[0] / 1e9, size / 1e9, done[0] / 1e6 / max(el, 1)), flush=True)
if failed or done[0] != size:
    print("DOWNLOAD FAILED (pieces failed: %s)" % failed, flush=True)
    sys.exit(1)
print("downloaded in %.0f s, checking sha256" % (time.time() - t0), flush=True)
h = hashlib.sha256()
with open(part, "rb") as f:
    while True:
        b = f.read(16 << 20)
        if not b:
            break
        h.update(b)
got = h.hexdigest()
if os.path.getsize(part) == size and got == want:
    os.rename(part, out)
    print("SHA256 OK %s -> %s" % (got, out), flush=True)
else:
    print("SHA256 MISMATCH got %s want %s (left as %s)" % (got, want, part), flush=True)
    sys.exit(1)
