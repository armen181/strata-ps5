#!/usr/bin/env python3
"""List every tensor of a GGUF file: name, ggml type, shape, bytes. Reads the header only."""
import struct, sys

SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
         11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
         19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
         27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}
# (block elements, block bytes)
BLK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22),
       "Q5_1": (32, 24), "Q8_0": (32, 34), "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
       "Q5_K": (256, 176), "Q6_K": (256, 210), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98),
       "IQ1_S": (256, 50), "IQ4_NL": (32, 18), "IQ3_S": (256, 110), "IQ2_S": (256, 82), "IQ4_XS": (256, 136),
       "IQ1_M": (256, 56), "I32": (1, 4)}


def rs(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def skip_val(f, t):
    if t in SCALAR:
        f.seek(SCALAR[t], 1)
    elif t == 8:
        rs(f)
    elif t == 9:
        it = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if it in SCALAR:
            f.seek(n * SCALAR[it], 1)
        elif it == 8:
            for _ in range(n):
                rs(f)
        else:
            raise SystemExit("nested array")
    else:
        raise SystemExit("unknown type %d" % t)


def main():
    with open(sys.argv[1], "rb") as f:
        assert f.read(4) == b"GGUF"
        struct.unpack("<I", f.read(4))
        nt = struct.unpack("<Q", f.read(8))[0]
        nkv = struct.unpack("<Q", f.read(8))[0]
        for _ in range(nkv):
            rs(f)
            skip_val(f, struct.unpack("<I", f.read(4))[0])
        for _ in range(nt):
            name = rs(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
            t = struct.unpack("<I", f.read(4))[0]
            f.read(8)
            tn = TYPES.get(t, str(t))
            ne = 1
            for d in dims:
                ne *= d
            be, bb = BLK.get(tn, (0, 0))
            nbytes = ne // be * bb if be else -1
            print("%s\t%s\t%s\t%d" % (name, tn, "x".join(str(d) for d in dims), nbytes))


main()
