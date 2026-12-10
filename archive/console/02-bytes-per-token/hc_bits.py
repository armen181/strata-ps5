#!/usr/bin/env python3
"""Can the BF16 hyper-connection weights be stored losslessly in fewer bits? (Spec 02 round 2, decision step D3)

  python3 -I hc_bits.py /data/models/qwen38-iq3-s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf [more shards]

CPU only, read-only (numpy memmap of the GGUF). Finds every 2-D tensor of shape 10240 x 320 or 320 x 10240 (the 192
hyper-connection matrices, report 11 D1: 1,200 MiB of BF16 in device memory) and, for blocks of B values along a row,
asks whether every non-zero value's exponent lies within 15 binades below the block's largest one. Such a block is
exact in 12 bits per value: sign (1) + exponent offset (4, code 0 = zero) + the 7 BF16 mantissa bits, plus an 8-bit base
exponent per block. Blocks that do not fit stay BF16. Prints, per block size: blocks that fit, average bits per value,
MiB saved over all matrices; and the exponent entropy (a bound for an entropy-coded format). F32/F16 tensors are
first rounded to BF16 the way the engine stores them (round to nearest even; an assumption: check the engine's
conversion if the file is not BF16).
Decision (spec section 8): build the 12-bit HC format only if B = 128 saves >= 250 MiB.
"""
import struct
import sys

import numpy as np

TYPES = {0: ('F32', 4), 1: ('F16', 2), 30: ('BF16', 2)}


def read_str(b, off):
    n = struct.unpack_from('<Q', b, off)[0]
    return b[off + 8:off + 8 + n].decode('utf-8', 'replace'), off + 8 + n


def skip_value(b, off, t):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in sizes:
        return off + sizes[t]
    if t == 8:
        return read_str(b, off)[1]
    if t == 9:
        at, n = struct.unpack_from('<IQ', b, off)
        off += 12
        for _ in range(n):
            off = skip_value(b, off, at)
        return off
    raise ValueError(f'unknown GGUF value type {t}')


def tensors(path):
    mm = np.memmap(path, dtype=np.uint8, mode='r')
    head = bytes(mm[:min(len(mm), 64 << 20)])
    if head[:4] != b'GGUF':
        raise SystemExit(f'{path}: not a GGUF file')
    _, n_t, n_kv = struct.unpack_from('<IQQ', head, 4)
    off, align = 24, 32
    for _ in range(n_kv):
        key, off = read_str(head, off)
        t = struct.unpack_from('<I', head, off)[0]
        off += 4
        if key == 'general.alignment':
            align = struct.unpack_from('<I', head, off)[0]
        off = skip_value(head, off, t)
    infos = []
    for _ in range(n_t):
        name, off = read_str(head, off)
        nd = struct.unpack_from('<I', head, off)[0]
        off += 4
        dims = struct.unpack_from('<%dQ' % nd, head, off)
        off += 8 * nd
        typ, toff = struct.unpack_from('<IQ', head, off)
        off += 12
        infos.append((name, dims, typ, toff))
    base = (off + align - 1) // align * align
    for name, dims, typ, toff in infos:
        yield name, dims, typ, mm, base + toff


def to_bf16(raw, typ, n):
    if typ == 30:
        return np.frombuffer(raw, dtype=np.uint16, count=n)
    f = np.frombuffer(raw, dtype=np.float32 if typ == 0 else np.float16, count=n).astype(np.float32)
    u = f.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)   # round to nearest even


def analyse(v, row, blocks):
    e = ((v >> 7) & 0xFF).astype(np.int16)
    nz = (v & 0x7FFF) != 0
    out = {}
    for B in blocks:
        n = (len(v) // B) * B
        eb = e[:n].reshape(-1, B)
        nb = nz[:n].reshape(-1, B)
        emax = np.where(nb, eb, -1).max(axis=1)
        emin = np.where(nb, eb, 999).min(axis=1)
        denorm = (nb & (eb == 0)).any(axis=1)
        fits = ((emax - emin) <= 14) & ~denorm
        out[B] = (int(fits.sum()), int(len(fits)))
    hist = np.bincount(e[nz], minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    return out, float(-(p * np.log2(p)).sum()), float(1 - nz.mean())


def main():
    blocks = (32, 64, 128, 256)
    tot = {B: [0, 0] for B in blocks}
    values, ent_sum, zeros, found = 0, 0.0, 0.0, 0
    for path in sys.argv[1:]:
        for name, dims, typ, mm, at in tensors(path):
            if len(dims) != 2 or sorted(dims) != [320, 10240] or typ not in TYPES:
                continue
            n = dims[0] * dims[1]
            v = to_bf16(bytes(mm[at:at + n * TYPES[typ][1]]), typ, n)
            res, ent, zf = analyse(v, dims[0], blocks)
            found += 1
            values += n
            ent_sum += ent * n
            zeros += zf * n
            for B in blocks:
                tot[B][0] += res[B][0]
                tot[B][1] += res[B][1]
            if found <= 4:
                print(f'{name} {dims} {TYPES[typ][0]}: exponent entropy {ent:.2f} bits, zeros {zf:.4%}, '
                      + ', '.join(f'B={B}: {res[B][0] / res[B][1]:.4f} fit' for B in blocks))
    if not found:
        raise SystemExit('no 10240 x 320 tensors found: check the shard and the tensor shapes')
    print(f'{found} hyper-connection matrices, {values:,} values, {values * 2 / 2**20:.0f} MiB as BF16; '
          f'mean exponent entropy {ent_sum / values:.2f} bits; zeros {zeros / values:.4%}')
    for B in blocks:
        fit, nblk = tot[B]
        f = fit / nblk
        bits = f * 12 + (1 - f) * 16 + 9.0 / B          # + base exponent and a fit flag per block
        print(f'B={B:4d}: {f:.4%} of blocks fit 12 bits; {bits:.3f} bits/value; '
              f'saves {values * (16 - bits) / 8 / 2**20:.0f} MiB of {values * 2 / 2**20:.0f}')
    print('entropy-coded exponent bound: about %.1f bits/value (1 + 7 + entropy)' % (8 + ent_sum / values))


if __name__ == '__main__':
    main()
