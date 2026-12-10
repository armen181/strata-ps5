#!/usr/bin/env python3
"""mtp_requant.py - the drafter's routed experts in a smaller GGUF type (drafts only: every draft is verified by the model).

    PYTHONPATH=<Strata>/engine/third_party/strata-gguf-py python3 mtp_requant.py --src mtp-rt-en --out mtp-rt-en-q2k --type q2_k

The source is an mtp_qwen4_rt*.py drafter directory whose experts.bin holds native [gate | up | down] blobs of one type
(experts.txt).  Each matrix is dequantized (gguf-py) and quantized again here (gguf-py has no K-quant encoder):

  Q2_K (84 bytes / 256 values, ggml block_q2_K): 16 sub-blocks of 16, value = d*sc*q - dmin*m with q in 0..3, sc and m
  4-bit; per sub-block a least-squares fit of scale and min (min <= 0, as ggml), then the 4-bit scales against the
  super-block's d / dmin, then the codes again with the quantized scales.

The written blocks are decoded back with gguf-py's own Q2_K dequantizer and the relative RMS error is printed.  dense.bin,
dense.txt and draft_vocab.bin are hard-linked (copied if that fails).  Nothing in --src changes.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from gguf import quants, GGMLQuantizationType as Q

QK = 256


def q2_k_encode(x: np.ndarray) -> bytes:
    """x: (n, 256) float32 -> n ggml block_q2_K (84 bytes each)."""
    n = x.shape[0]
    xs = x.reshape(n, 16, 16).astype(np.float64)
    mn = np.minimum(xs.min(axis=2), 0.0)
    mx = xs.max(axis=2)
    scale = (mx - mn) / 3.0
    scale = np.where(scale > 0, scale, 1e-12)
    for _ in range(6):   # alternate codes and a least-squares (scale, min) fit
        q = np.clip(np.rint((xs - mn[..., None]) / scale[..., None]), 0, 3)
        sq, sqq = q.sum(axis=2), (q * q).sum(axis=2)
        sx, sqx = xs.sum(axis=2), (q * xs).sum(axis=2)
        det = 16.0 * sqq - sq * sq
        ok = det > 1e-12
        s_new = np.where(ok, (16.0 * sqx - sq * sx) / np.where(ok, det, 1.0), scale)
        m_new = np.where(ok, (sqq * sx - sq * sqx) / np.where(ok, det, 1.0), mn)
        pos = m_new > 0   # ggml keeps the min <= 0: refit the scale alone
        s_pos = np.where(sqq > 0, sqx / np.where(sqq > 0, sqq, 1.0), scale)
        scale = np.where(pos, s_pos, s_new)
        mn = np.where(pos, 0.0, m_new)
        scale = np.where(scale > 0, scale, 1e-12)
    d = scale.max(axis=1) / 15.0
    dmin = (-mn).max(axis=1) / 15.0
    d16 = d.astype(np.float16)
    dm16 = dmin.astype(np.float16)
    df, dmf = d16.astype(np.float64), dm16.astype(np.float64)
    sc = np.clip(np.rint(scale / np.where(df > 0, df, 1.0)[:, None]), 0, 15)
    mq = np.clip(np.rint(-mn / np.where(dmf > 0, dmf, 1.0)[:, None]), 0, 15)
    sc = np.where(df[:, None] > 0, sc, 0)
    mq = np.where(dmf[:, None] > 0, mq, 0)
    dl = df[:, None] * sc
    ml = dmf[:, None] * mq
    q = np.where(dl[..., None] > 0, np.clip(np.rint((xs + ml[..., None]) / np.where(dl > 0, dl, 1.0)[..., None]), 0, 3), 0)
    q = q.astype(np.uint8).reshape(n, 256)
    # qs byte n*32 + h*16 + l holds the codes of values n*128 + 32*j + 16*h + l at bits 2j
    qs = np.zeros((n, 64), dtype=np.uint8)
    for half in range(2):
        for j in range(4):
            for h in range(2):
                v0 = half * 128 + 32 * j + 16 * h
                qs[:, half * 32 + h * 16: half * 32 + h * 16 + 16] |= (q[:, v0:v0 + 16] << (2 * j)).astype(np.uint8)
    scales = (sc.astype(np.uint8) | (mq.astype(np.uint8) << 4)).astype(np.uint8)
    out = np.zeros((n, 84), dtype=np.uint8)
    out[:, 0:16] = scales
    out[:, 16:80] = qs
    out[:, 80:82] = d16.view(np.uint8).reshape(n, 2)
    out[:, 82:84] = dm16.view(np.uint8).reshape(n, 2)
    return out.tobytes()


ENC = {"q2_k": (int(Q.Q2_K), 84, q2_k_encode)}
BLOCK = {int(Q.Q8_0): (32, 34), int(Q.Q4_K): (256, 144), int(Q.Q2_K): (256, 84)}


def read_txt(p: Path) -> dict:
    d = {}
    for line in p.read_text().splitlines():
        k, _, v = line.partition(" ")
        d[k] = v.strip()
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--type", default="q2_k", choices=sorted(ENC))
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = read_txt(src / "experts.txt")
    gu_t, d_t = int(meta["gu_type"]), int(meta["d_type"])
    ne, h, ff, blob = int(meta["n_expert"]), int(meta["n_embd"]), int(meta["n_ff"]), int(meta["blob_bytes"])
    if gu_t not in BLOCK or d_t not in BLOCK:
        print(f"source types {gu_t}/{d_t} are not handled here")
        return 1
    gu_row = h // BLOCK[gu_t][0] * BLOCK[gu_t][1]
    d_row = ff // BLOCK[d_t][0] * BLOCK[d_t][1]
    if 2 * ff * gu_row + h * d_row != blob:
        print(f"blob {blob} is not 2 x {ff} x {gu_row} + {h} x {d_row}")
        return 1
    new_t, new_bb, enc = ENC[a.type]
    n_gu_row, n_d_row = h // QK * new_bb, ff // QK * new_bb
    n_blob = 2 * ff * n_gu_row + h * n_d_row
    raw = np.memmap(src / "experts.bin", dtype=np.uint8, mode="r")
    if raw.size != ne * blob:
        print(f"experts.bin holds {raw.size} bytes, not {ne} x {blob}")
        return 1
    err2 = ref2 = 0.0
    tmp = out / "experts.bin.tmp"
    with open(tmp, "wb") as fo:
        for e in range(ne):
            b = np.asarray(raw[e * blob:(e + 1) * blob])
            parts = []
            for (off, rows, rb, t, cols) in ((0, ff, gu_row, gu_t, h), (ff * gu_row, ff, gu_row, gu_t, h),
                                             (2 * ff * gu_row, h, d_row, d_t, ff)):
                m = quants.dequantize(b[off:off + rows * rb], t).astype(np.float32).reshape(-1, QK)
                enc_b = enc(m)
                back = quants.dequantize(np.frombuffer(enc_b, dtype=np.uint8), new_t).astype(np.float32).reshape(-1, QK)
                err2 += float(((back - m) ** 2).sum())
                ref2 += float((m ** 2).sum())
                parts.append(enc_b)
            blob_new = b"".join(parts)
            assert len(blob_new) == n_blob
            fo.write(blob_new)
            if e % 32 == 31:
                print(f"  {e + 1}/{ne} experts, relative RMS error so far {np.sqrt(err2 / ref2):.4f}", flush=True)
    tmp.replace(out / "experts.bin")
    txt = dict(meta)
    txt["gu_type"], txt["d_type"], txt["blob_bytes"] = str(new_t), str(new_t), str(n_blob)
    (out / "experts.txt").write_text("".join(f"{k} {v}\n" for k, v in meta.items() if k not in ("gu_type", "d_type", "blob_bytes")
                                             ) if False else "".join(f"{k} {txt[k]}\n" for k in meta))
    for f in ("dense.bin", "dense.txt", "draft_vocab.bin"):
        if not (src / f).exists():
            continue
        dst = out / f
        if dst.exists():
            dst.unlink()
        try:
            os.link(src / f, dst)
        except OSError:
            shutil.copy2(src / f, dst)
    print(f"{a.type}: {ne} experts, blob {blob} -> {n_blob} bytes ({ne * (blob - n_blob) / 2**20:.0f} MiB less), "
          f"relative RMS error against the source {np.sqrt(err2 / ref2):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
