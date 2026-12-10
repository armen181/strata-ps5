#!/usr/bin/env python3
"""Write a 16 KiB-aligned copy of a contiguous expert pack (strata-ps5, 1 Dec 2026). Patch `blob-align` reads it.

  python3 -I q38_align_pack.py /data/models/qwen38-iq3-s/contiguous-pack [--align 16384] [--dry-run]

Writes SRC-a16/ (for --align 16384; SRC-a<align/1024>/ in general) next to SRC, never over anything:
  experts.bin              every expert blob starts on an --align boundary; the gap after a blob is zeros
  experts.bin.align.json   the layout below, the source's and the copy's sha256, what was checked
  verified.json            the same summary (as the prepare scripts write one)
  every other entry of SRC (native_experts.txt, dense weights, index, tokenizer ...) as a symlink to what SRC's entry
  points at. experts.bin.src.json and SRC's verified.json describe the packed file and are not linked.

Layout (the engine computes the same from native_experts.txt, which stays the original: the layout loader checks that
its offsets are contiguous): for each layer l, stride[l] = blob[l] rounded up to --align; layer l starts at the sum of
n_expert * stride over the layers before it; expert e of layer l at start[l] + e * stride[l]. Reads stay one read of
blob[l] bytes per expert, now from an aligned offset, so a DRAM-less NVMe with a 16 KiB indirection unit no longer
reads a partial unit at the start of each blob. Cost: the padding (IQ3_S: up to 512 x 48 x 16 KiB = 384 MiB).

Checks: SRC/experts.bin has native_experts.txt's total size; the layers are contiguous; the target filesystem has the
aligned size plus --margin-gib free; no `strata` process runs (the copy reads ~50 GB and writes as much; the engine and
the copy would compete for RAM and the drive); MemAvailable stays above --ram-floor-mib while copying. Each layer is
written, fsync'd, dropped from the page cache and read back from the drive: every blob must hash as its source blob did
and every gap must be zeros. The source stream's sha256 must equal SRC/verified.json's (or --expect-sha) when one is
known. The copy is experts.bin.part until every layer has passed.

--dry-run reads the source blobs and hashes them (read only), prints the plan and checks the layout and free space;
it writes nothing and creates no folder. Engine: STRATA_PS5_BLOB_ALIGN=<align> with --pack/--experts pointing at the
new folder (console/15-upstream/up_cache.py, patch blob-align). A mirror drive (STRATA_PS5_MIRROR) must then hold a
copy of the aligned experts.bin, not of the packed one.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

KNOWN_SHA = {   # experts.bin size -> sha256 (prefix) recorded when the packs were built (docs/06-models.md)
    50292326400: 'ed9d0a872b4d9fb992a05f3f5114107b0689767f0d95e2fb7e2ffe091000e67c',   # IQ3_S
    35454976000: '00cfaf10284a838e',                                                   # IQ2_XS
}
SKIP = {'experts.bin', 'experts.bin.part', 'experts.bin.src.json', 'verified.json', 'experts.bin.align.json'}


def available_bytes():
    try:
        for line in open('/proc/meminfo'):
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def engine_running():
    for proc in Path('/proc').iterdir():
        if proc.name.isdigit():
            try:
                if (proc / 'exe').resolve().name == 'strata':
                    return True
            except OSError:
                pass
    return False


def read_layout(path):
    """native_experts.txt: '# ... (n_expert N, total T ...)' then 'layer gu_type d_type offset blob_bytes ...'."""
    n_expert, total, rows = None, None, {}
    for line in Path(path).read_text().splitlines():
        if line.startswith('#'):
            at = line.find('(n_expert ')
            if at >= 0:
                n_expert = int(line[at + 10:].split(',')[0].split(')')[0])
            at = line.find('total ')
            if at >= 0:
                total = int(line[at + 6:].split(';')[0].split(')')[0].split(',')[0])
            continue
        if not line.strip():
            continue
        c = line.split()
        rows[int(c[0])] = (int(c[3]), int(c[4]))
    layers = sorted(rows)
    if not layers or layers != list(range(len(layers))):
        raise SystemExit(f'{path}: layers are not 0..n-1')
    return n_expert, total, [rows[l] for l in layers]


def plan(layout, n_expert, align):
    """[(layer, blob, src_offset, stride, dst_offset)], packed total, aligned total."""
    out, at_src, at_dst = [], 0, 0
    for l, (off, blob) in enumerate(layout):
        if off != at_src:
            raise SystemExit(f'layer {l}: offset {off}, expected {at_src} (not contiguous)')
        if blob <= 0 or blob % 512:
            raise SystemExit(f'layer {l}: blob {blob} bytes is not a positive multiple of 512 (direct reads)')
        stride = (blob + align - 1) // align * align
        out.append((l, blob, off, stride, at_dst))
        at_src += n_expert * blob
        at_dst += n_expert * stride
    return out, at_src, at_dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', type=Path, help='an existing contiguous pack folder (experts.bin + native_experts.txt)')
    ap.add_argument('--out', type=Path, help='the new folder (default: SRC-a16 beside SRC for --align 16384)')
    ap.add_argument('--align', type=int, default=16384, help='blob alignment in bytes (power of two, 4096..1048576)')
    ap.add_argument('--expect-sha', help='sha256 (or a prefix) of SRC/experts.bin; default: SRC/verified.json or known')
    ap.add_argument('--margin-gib', type=float, default=2.0, help='free space left on the target after the copy')
    ap.add_argument('--ram-floor-mib', type=int, default=768, help='stop if MemAvailable falls below this')
    ap.add_argument('--dry-run', action='store_true', help='read and hash the source, print the plan, write nothing')
    a = ap.parse_args()

    A = a.align
    if A < 4096 or A > (1 << 20) or A & (A - 1):
        raise SystemExit('--align must be a power of two in 4096..1048576 (the engine accepts the same)')
    src = a.src.resolve()
    exp = src / 'experts.bin'
    lay_path = src / 'native_experts.txt'
    if not exp.is_file() or not lay_path.exists():
        raise SystemExit(f'{src}: needs experts.bin and native_experts.txt')
    out = (a.out or src.with_name(src.name + f'-a{A // 1024}')).absolute()
    if out.exists() or out.is_symlink():
        raise SystemExit(f'{out} exists: never overwrite a pack')
    n_expert, total_hdr, layout = read_layout(lay_path)
    if not n_expert:
        raise SystemExit(f'{lay_path}: no "(n_expert N" in the header')
    rows, total_src, total_dst = plan(layout, n_expert, A)
    size = exp.stat().st_size
    if size != total_src or (total_hdr is not None and total_hdr != total_src):
        raise SystemExit(f'{exp} is {size} bytes; native_experts.txt makes {total_src} (header {total_hdr})')
    expect = a.expect_sha
    if expect is None and (src / 'verified.json').exists():
        try:
            expect = json.loads((src / 'verified.json').read_text()).get('sha256')
        except (OSError, ValueError):
            expect = None
    if expect is None:
        expect = KNOWN_SHA.get(size)
    parent = out.parent
    free = shutil.disk_usage(parent).free
    need = total_dst + int(a.margin_gib * (1 << 30))
    pad = total_dst - total_src
    print(f'source   {exp}: {size:,} bytes, {len(rows)} layers x {n_expert} experts, sha256 expected '
          f'{expect or "unknown"}')
    print(f'target   {out}/experts.bin: {total_dst:,} bytes ({pad:,} bytes of padding, '
          f'{100.0 * pad / max(1, total_src):.2f}%), every blob on a {A}-byte boundary')
    print(f'space    {free:,} bytes free on {parent}; needs {need:,} (copy + {a.margin_gib} GiB margin)')
    for l, blob, so, stride, do in rows:
        if l < 2 or l == len(rows) - 1:
            print(f'  layer {l:2d}: blob {blob:,} -> stride {stride:,}; source {so:,} -> {do:,}')
    for l, blob, so, stride, do in rows:                       # the plan's own invariants
        assert do % A == 0 and stride % A == 0 and stride >= blob and stride - blob < A, l
    if free < need:
        raise SystemExit('not enough free space for the aligned copy')
    if not a.dry_run and engine_running():
        raise SystemExit('stop the strata engine first (the copy reads and writes the whole file)')
    if available_bytes() and available_bytes() < a.ram_floor_mib << 20:
        raise SystemExit('MemAvailable is below --ram-floor-mib before the start')

    started = time.monotonic()
    src_digest, dst_digest = hashlib.sha256(), hashlib.sha256()
    zeros = bytes(A)
    checked, min_avail = 0, available_bytes()
    fd_src = os.open(exp, os.O_RDONLY)
    target = part = None
    try:
        if not a.dry_run:
            out.mkdir()
            part = out / 'experts.bin.part'
            target = open(part, 'x+b', buffering=0)
        for l, blob, so, stride, do in rows:
            digests = []
            for e in range(n_expert):
                if e % 64 == 0:
                    av = available_bytes()
                    if av:
                        min_avail = min(min_avail, av)
                        if av < a.ram_floor_mib << 20:
                            raise SystemExit(f'RAM guard: MemAvailable {av >> 20} MiB at layer {l} expert {e}')
                data = os.pread(fd_src, blob, so + e * blob)
                if len(data) != blob:
                    raise SystemExit(f'short read of layer {l} expert {e}')
                src_digest.update(data)
                h = hashlib.sha256(data).digest()
                digests.append(h)
                if target is not None:
                    assert target.tell() == do + e * stride
                    gap = zeros[:stride - blob]
                    if target.write(data) != blob or target.write(gap) != len(gap):
                        raise SystemExit(f'short write at layer {l} expert {e}')
                    dst_digest.update(data)
                    dst_digest.update(gap)
            os.posix_fadvise(fd_src, so, n_expert * blob, os.POSIX_FADV_DONTNEED)
            if target is not None:
                os.fsync(target.fileno())
                os.posix_fadvise(target.fileno(), do, n_expert * stride, os.POSIX_FADV_DONTNEED)
                for e in range(n_expert):                    # read back from the drive: blob, then its zero gap
                    back = os.pread(target.fileno(), stride, do + e * stride)
                    if len(back) != stride or hashlib.sha256(back[:blob]).digest() != digests[e] or \
                            back[blob:] != zeros[:stride - blob]:
                        raise SystemExit(f'read-back of layer {l} expert {e} differs from the source')
                    checked += 1
                os.posix_fadvise(target.fileno(), do, n_expert * stride, os.POSIX_FADV_DONTNEED)
            print(f'layer {l + 1}/{len(rows)} {"hashed" if target is None else "written and read back"}; '
                  f'{time.monotonic() - started:.1f}s', flush=True)
    except BaseException:
        if target is not None:
            target.close()
            print(f'stopped: the partial copy is left at {part} (delete it by hand)', file=sys.stderr)
        raise
    finally:
        os.close(fd_src)
    sha_src = src_digest.hexdigest()
    if expect and not sha_src.startswith(expect.lower()):
        if target is not None:
            target.close()
        raise SystemExit(f'source sha256 {sha_src} does not match the expected {expect}')
    summary = dict(source=str(exp), source_bytes=total_src, source_sha256=sha_src, align=A, n_expert=n_expert,
                   bytes=total_dst, padding_bytes=pad,
                   layers=[dict(layer=l, blob=blob, stride=stride, src_offset=so, dst_offset=do)
                           for l, blob, so, stride, do in rows])
    if target is None:
        print(json.dumps(dict(dry_run=True, source_sha256=sha_src, aligned_bytes=total_dst, padding_bytes=pad,
                              min_available_bytes=min_avail, seconds=round(time.monotonic() - started, 1)), indent=1))
        return
    if target.tell() != total_dst:
        target.close()
        raise SystemExit(f'{part} is {target.tell()} bytes, expected {total_dst}')
    target.close()
    part.rename(out / 'experts.bin')
    summary.update(sha256=dst_digest.hexdigest(), experts_read_back=checked,
                   elapsed_seconds=round(time.monotonic() - started, 1), min_available_bytes=min_avail)
    (out / 'experts.bin.align.json').write_text(json.dumps(summary, indent=1) + '\n')
    for entry in sorted(src.iterdir()):
        if entry.name in SKIP:
            continue
        (out / entry.name).symlink_to(entry.resolve() if entry.is_symlink() else entry.absolute(),
                                      target_is_directory=entry.is_dir())
    (out / 'verified.json').write_text(json.dumps(dict(
        output_pack=str(out), bytes=total_dst, sha256=summary['sha256'], align=A, source_pack=str(src),
        source_sha256=sha_src, experts_read_back=checked, elapsed_seconds=summary['elapsed_seconds'],
        min_available_bytes=min_avail), indent=2) + '\n')
    print(json.dumps(dict(output=str(out), bytes=total_dst, sha256=summary['sha256'], read_back=checked), indent=1))


if __name__ == '__main__':
    main()
