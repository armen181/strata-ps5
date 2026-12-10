#!/usr/bin/env python3
"""Misses per decode window over the request (cache warm-up) and union size per row count (n12, 12 Nov 2026)."""
import sys
from collections import defaultdict
sys.path.insert(0, '<original-checkout>/ps5/02-bytes-per-token')
import bpt_trace as BT
for p in sys.argv[1:]:
    tr = BT.read_rtr1(p)
    blob = tr.blob_bytes
    dec = [w for w in tr.windows if w.phase == 1]
    per = []
    uni = defaultdict(list)
    for w in dec:
        rb = sum(blob[k // 512] for L in w.layers for k, s in (L.status or {}).items() if s in (1, 3))
        rb += sum(blob[k // 512] for _l, (_a, _c, res) in (w.ahead or {}).items() for k, _v in res)
        nrows = max((len(L.rows) for L in w.layers), default=0)
        u = sum(len(L.status or {}) for L in w.layers) / max(len(w.layers), 1)
        uni[nrows].append(u)
        per.append(rb)
    n = len(per); q = n // 5
    print(f'== {p.split("/")[-1]}: SSD MB per window by fifth of the decode: ' +
          ', '.join(f'{sum(per[i*q:(i+1)*q]) / q / 1e6:.0f}' for i in range(5)))
    print('   distinct experts per layer by rows in the window: ' +
          ', '.join(f'{r} rows: {sum(v)/len(v):.1f} (n={len(v)})' for r, v in sorted(uni.items()) if len(v) >= 3))
