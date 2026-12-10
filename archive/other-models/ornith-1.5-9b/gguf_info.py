#!/usr/bin/env python3
"""Summarise a GGUF file without loading it: scalar metadata, array lengths, and the tensors by type and by block.
usage: gguf_info.py FILE"""
import collections, struct, sys

SCALAR = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
          10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}
# ggml type id -> (name, block elements, block bytes)
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
         7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
         12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
         16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
         20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
         24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
         29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2)}


def rstr(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def rval(f, t):
    if t in SCALAR:
        c, n = SCALAR[t]
        return struct.unpack("<" + c, f.read(n))[0]
    if t == 8:
        return rstr(f)
    if t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        vals = [rval(f, et) for _ in range(n)]
        return ("ARRAY", et, n, vals[:4])
    raise ValueError("type %d" % t)


with open(sys.argv[1], "rb") as f:
    assert f.read(4) == b"GGUF", "not a GGUF file"
    ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
    print("GGUF v%d, %d tensors, %d keys" % (ver, nt, nkv))
    kv = {}
    for _ in range(nkv):
        k = rstr(f)
        t = struct.unpack("<I", f.read(4))[0]
        kv[k] = rval(f, t)
    for k, v in kv.items():
        if k == "tokenizer.chat_template":
            v = "<%d chars>" % len(v)
        elif isinstance(v, tuple):
            v = "array of %d (first %s)" % (v[2], str(v[3])[:80])
        elif isinstance(v, str) and len(v) > 100:
            v = v[:100] + "..."
        print("  %s = %s" % (k, v))
    by_type = collections.Counter()
    bytes_type = collections.Counter()
    blocks = collections.defaultdict(int)
    names = []
    for _ in range(nt):
        name = rstr(f)
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
        tt, off = struct.unpack("<IQ", f.read(12))
        ne = 1
        for d in dims:
            ne *= d
        tn, be, bb = TYPES.get(tt, ("type%d" % tt, 1, 0))
        size = ne // be * bb
        by_type[tn] += 1
        bytes_type[tn] += size
        b = name.split(".")[1] if name.startswith("blk.") else name
        blocks[b] += size
        names.append((name, tn, dims, size))
    print("tensors by type:")
    for tn, c in by_type.most_common():
        print("  %-8s %4d tensors %8.1f MiB" % (tn, c, bytes_type[tn] / 2 ** 20))
    print("total %.1f MiB" % (sum(bytes_type.values()) / 2 ** 20))
    nb = [k for k in blocks if k.isdigit()]
    print("blocks: %d (%s .. %s); non-block tensors: %s" % (len(nb), min(nb, key=int), max(nb, key=int),
                                                         ", ".join("%s %.1f MiB" % (k, v / 2 ** 20) for k, v in blocks.items() if not k.isdigit())))
    for want in ("0", "3", max(nb, key=int)):
        print("block %s:" % want)
        for name, tn, dims, size in names:
            if name.startswith("blk.%s." % want):
                print("    %-48s %-7s %-22s %7.2f MiB" % (name, tn, "x".join(map(str, dims)), size / 2 ** 20))
    for name, tn, dims, size in names:
        if not name.startswith("blk."):
            print("    %-48s %-7s %-22s %7.2f MiB" % (name, tn, "x".join(map(str, dims)), size / 2 ** 20))
