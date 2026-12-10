#!/usr/bin/env python3
"""Parallel, resumable HTTP range download (the PS5 has wget but no curl/aria2c).

Each connection fetches 64 MiB chunks into DEST.part at their offsets; finished
chunks are recorded in DEST.part.chunks so a rerun continues. The file is
renamed to DEST only when every chunk is complete and the size matches.
Hash verification is left to the caller (q38_download_iq3s.sh).

usage: q38_parallel_download.py URL SIZE DEST [--connections 8]
"""
import argparse
import os
import sys
import threading
import time
import urllib.request

CHUNK = 64 << 20


def fetch(url, start, end, fd, stop):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "strata-ps5-download"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status not in (200, 206):
            raise IOError(f"HTTP {r.status}")
        pos = start
        while pos <= end:
            if stop.is_set():
                raise IOError("stopped")
            block = r.read(min(4 << 20, end + 1 - pos))
            if not block:
                raise IOError("short response")
            os.pwrite(fd, block, pos)
            pos += len(block)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url")
    p.add_argument("size", type=int)
    p.add_argument("dest")
    p.add_argument("--connections", type=int, default=8)
    a = p.parse_args()
    if os.path.exists(a.dest) and os.path.getsize(a.dest) == a.size:
        print(f"complete {a.dest}")
        return
    part, done_path = a.dest + ".part", a.dest + ".part.chunks"
    fd = os.open(part, os.O_RDWR | os.O_CREAT, 0o644)
    if os.fstat(fd).st_size != a.size:
        os.ftruncate(fd, a.size)
    chunks = [(s, min(s + CHUNK, a.size) - 1) for s in range(0, a.size, CHUNK)]
    done = set()
    if os.path.exists(done_path):
        done = {int(x) for x in open(done_path).read().split()}
    todo = [i for i in range(len(chunks)) if i not in done]
    lock, stop = threading.Lock(), threading.Event()
    log = open(done_path, "a")
    started, fetched = time.monotonic(), [0]
    errors = []

    def worker():
        while not stop.is_set():
            with lock:
                if not todo:
                    return
                i = todo.pop(0)
            s, e = chunks[i]
            for attempt in range(8):
                try:
                    fetch(a.url, s, e, fd, stop)
                    break
                except Exception as error:  # retry this chunk
                    if attempt == 7:
                        errors.append(f"chunk {i}: {error}")
                        stop.set()
                        return
                    time.sleep(3 * (attempt + 1))
            with lock:
                done.add(i)
                log.write(f"{i}\n")
                log.flush()
                fetched[0] += e - s + 1

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, a.connections))]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(15)
        el = time.monotonic() - started
        print(f"{len(done)}/{len(chunks)} chunks, {fetched[0] / el / 1e6:.1f} MB/s this run", flush=True)
    for t in threads:
        t.join()
    os.fsync(fd)
    os.close(fd)
    log.close()
    if errors or len(done) != len(chunks):
        sys.exit(f"incomplete: {errors[:3]}")
    os.rename(part, a.dest)
    os.remove(done_path)
    print(f"complete {a.dest}")


if __name__ == "__main__":
    main()
