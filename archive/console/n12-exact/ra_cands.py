#!/usr/bin/env python3
"""Read-ahead candidates in exact decode (RTR1 'A' records): how many candidates the rule gives per layer-window, how
many were reserved (limit), and the precision of each candidate position against the real routing (n12)."""
import sys
from collections import Counter
sys.path.insert(0, '<original-checkout>/ps5/02-bytes-per-token')
import bpt_trace as BT
for p in sys.argv[1:]:
    tr = BT.read_rtr1(p)
    ncand = Counter(); nres = Counter(); pos_tot = Counter(); pos_hit = Counter(); pos_miss_needed = Counter()
    lw = 0; misses_total = 0; cand_cover = 0
    for w in tr.windows:
        if w.phase != 1:
            continue
        lay = {L.layer: L for L in w.layers}
        for layer, (limit, cand, res) in (w.ahead or {}).items():
            L = lay.get(layer)
            if L is None:
                continue
            lw += 1
            routed = set()
            for row in L.rows:
                routed.update(e for e in row if e >= 0)
            st = L.status or {}
            # misses of this layer-window: keys read (1), spilled (3), joined (2), hit-on-landed-RA (4)
            need = {k % 512 for k, s in st.items() if s in (1, 2, 3, 4)}
            misses_total += len(need)
            ncand[min(len(cand), 20)] += 1
            nres[len(res)] += 1
            for i, e in enumerate(cand[:16]):
                pos_tot[i] += 1
                if e in routed:
                    pos_hit[i] += 1
                if e in need:
                    pos_miss_needed[i] += 1
            cand_cover += len(set(cand) & need)
    print(f'== {p.split("/")[-1]}: {lw} layer-windows with a prediction')
    print('  candidates per layer-window (rank2 rule, uncached by GPU): ' + ', '.join(f'{k}:{v}' for k, v in sorted(ncand.items())))
    print('  reserved per layer-window: ' + ', '.join(f'{k}:{v}' for k, v in sorted(nres.items())))
    print('  precision by candidate position (routed by some row): ' + ', '.join(f'{i}:{100*pos_hit[i]/pos_tot[i]:.0f}%' for i in sorted(pos_tot) if pos_tot[i] > 50))
    print(f'  misses per layer-window {misses_total/lw:.2f}; covered by ANY rank2 candidate {100*cand_cover/max(misses_total,1):.1f}%')
