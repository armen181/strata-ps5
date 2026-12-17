#!/usr/bin/env python3
"""make-profile.py COMPACT_STRATA PACK_DIR OUT: how qwen4/model/profile-strp-perbyte.bin was made (you do not need to run it).

The engine's --expert-profile decides which experts start in GPU memory. This one ranks the 10,240 experts (40 layers x 256)
by how often they are used, per byte: p_hit (from the expert-usage table "STRP" inside strata-engine's
Qwen4-35B-A3B-Compact.strata, revision e41f3637, 11.5 GB) divided by the size of that layer's IQ3_XXS expert blob
(column 5 of PACK_DIR/native_experts.txt). Written in the engine's STRP format: header, rank list, per-layer slot table.

  python3 make-profile.py /data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata \
      /data/models/qwen4-35b-a3b-gsq-rco/pack-iq3xxs-eb profile-strp-perbyte.bin
  -> sha256 acb17c55b596d050865614db97594554455f1ab2c5caf4d032661b487182782f, 81,944 bytes

The profiles of the other sizes (profile-strp-perbyte-q4ks.bin, -iq2s.bin) are made the same way from their own PACK_DIR.
The table sits near the start of the .strata file, so its first 8 MB are enough: curl -r 0-8388607 -L -o head.strata URL.

The table is found by a fixed signature (record count + its first record): another revision of the .strata file may not
contain it.
"""
import mmap
import struct
import sys

compact, pack, out = sys.argv[1], sys.argv[2], sys.argv[3]
sig = bytes.fromhex("5354525000280000" + "0d000500a40afc3e")
with open(compact, "rb") as f:
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    off = m.find(sig)
    if off < 0:
        sys.exit("expert-usage table not found in " + compact)
    recs = [struct.unpack_from("<HHffI", m, off + 8 + 16 * i) for i in range(10240)]
blob = {}
for line in open(pack + "/native_experts.txt"):
    t = line.split()
    if len(t) >= 5 and t[0].isdigit():
        blob[int(t[0])] = int(t[4])
NL, NE = 40, 256
ranked = [(l, e) for l, e, ph, pb, by in sorted(recs, key=lambda r: -(r[2] / blob[r[0]]))]
table = [[-1] * NE for _ in range(NL)]
for slot, (l, e) in enumerate(ranked):
    table[l][e] = slot
with open(out, "wb") as f:
    f.write(b"STRP" + struct.pack("<5I", 1, NL, NE, len(ranked), len(ranked)))
    for l, e in ranked:
        f.write(struct.pack("<HH", l, e))
    for l in range(NL):
        f.write(struct.pack("<%di" % NE, *table[l]))
# share of expert uses covered by the first 7.2 GB in each order
ph = {(l, e): p for l, e, p, *_ in recs}


def mass(order, cap=7.2e9):
    used = 0
    h = 0
    for l, e in order:
        if used + blob[l] > cap:
            break
        used += blob[l]
        h += ph[(l, e)]
    return 100 * h / 320


print("hit mass in 7.2 GB: p_hit order %.1f %%, per-byte order %.1f %%"
      % (mass([(r[0], r[1]) for r in sorted(recs, key=lambda r: -r[2])]), mass(ranked)))
