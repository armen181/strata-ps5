#!/usr/bin/env python3
"""Could the model's BF16 matrices be stored as FP16? Reads a sample of the real tensors from the GGUF (read only)
and reports, per tensor, how many values FP16 cannot hold exactly and the error of converting them.
  bf16_fp16_check.py MODEL.gguf"""
import struct, sys
import numpy as np

SC = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

def rs(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")

def main():
    path = sys.argv[1]
    want = []
    for L in (0, 23, 47):
        want += [f"blk.{L}.hc_attn_down.weight", f"blk.{L}.hc_attn_up.weight", f"blk.{L}.hc_attn_inject.weight",
                 f"blk.{L}.hc_ffn_down.weight", f"blk.{L}.hc_ffn_up.weight", f"blk.{L}.ffn_gate_inp.weight",
                 f"blk.{L}.ffn_gate_inp_shexp.weight"]
    want += ["blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight", "blk.3.indexer.q_proj.weight",
             "blk.3.indexer.k_proj.weight", "blk.47.indexer.q_proj.weight", "output_hc_down.weight",
             "output_hc_up.weight", "ple_key.weight", "ple_value.weight"]
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        f.read(4)
        nt, nkv = struct.unpack("<QQ", f.read(16))
        align = 32
        for _ in range(nkv):
            k = rs(f)
            t = struct.unpack("<I", f.read(4))[0]
            if t in SC:
                v = f.read(SC[t])
                if k == "general.alignment":
                    align = struct.unpack("<I", v)[0]
            elif t == 8:
                rs(f)
            elif t == 9:
                it = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                if it in SC:
                    f.seek(n * SC[it], 1)
                else:
                    for _ in range(n):
                        rs(f)
        info = {}
        for _ in range(nt):
            name = rs(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
            typ = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            info[name] = (typ, dims, off)
        data0 = (f.tell() + align - 1) // align * align
        print(f"{'tensor':34} {'n':>9} {'max|w|':>9} {'rms':>9} {'<2^-14':>8} {'==0 f16':>8} {'>65504':>7} {'max abs err':>11} {'rel rms err':>11}")
        for name in want:
            if name not in info:
                print(name, "missing"); continue
            typ, dims, off = info[name]
            if typ != 30:
                print(name, "type", typ); continue
            n = int(np.prod(dims))
            f.seek(data0 + off)
            raw = np.frombuffer(f.read(2 * n), dtype=np.uint16)
            w = (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            h = w.astype(np.float16).astype(np.float64)
            a = np.abs(w)
            nz = a > 0
            sub = np.count_nonzero(nz & (a < 2.0 ** -14)) / n
            zero = np.count_nonzero(nz & (h == 0)) / n
            big = np.count_nonzero(a > 65504) / n
            err = np.abs(h - w)
            rms = np.sqrt(np.mean(w * w))
            print(f"{name:34} {n:9d} {a.max():9.3g} {rms:9.3g} {sub:8.2%} {zero:8.2%} {big:7.2%} {err.max():11.3g} "
                  f"{np.sqrt(np.mean(err * err)) / rms:11.3g}")

main()
