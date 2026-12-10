#!/usr/bin/env python3
"""Read-ahead usefulness in exact decode (RTR1 traces): how many read-ahead bytes were used in the same window, used
later (a hit before eviction), or never used."""
import sys
from collections import Counter, defaultdict
sys.path.insert(0, '<original-checkout>/ps5/02-bytes-per-token')
import bpt_trace as BT

for p in sys.argv[1:]:
    tr = BT.read_rtr1(p)
    blob = tr.blob_bytes
    size = lambda key: blob[key // 512]
    st_bytes = Counter(); st_n = Counter()
    ra_n = ra_b = ra_same = ra_same_b = 0
    pending = {}          # key -> window index of its read-ahead, not yet used
    used_later = used_later_b = 0
    dec = [w for w in tr.windows if w.phase == 1]
    toks = 0
    rows_hist = Counter()
    per_layer_ra = Counter(); per_layer_dem = Counter()
    for wi, w in enumerate(dec):
        nrows = max((len(L.rows) for L in w.layers), default=0)
        rows_hist[nrows] += 1
        for L in w.layers:
            st = L.status or {}
            for key, s in st.items():
                st_n[s] += 1; st_bytes[s] += size(key)
                if s in (1, 3): per_layer_dem[L.layer] += size(key)
                if s == 0 and key in pending:
                    used_later += 1; used_later_b += size(key); del pending[key]
                if s in (2, 4) and key in pending:
                    del pending[key]
        for layer, (_lim, _cand, res) in (w.ahead or {}).items():
            lay = next((L for L in w.layers if L.layer == layer), None)
            st = (lay.status or {}) if lay else {}
            for key, _vic in res:
                ra_n += 1; ra_b += size(key); per_layer_ra[layer] += size(key)
                if st.get(key) in (2, 4):
                    ra_same += 1; ra_same_b += size(key)
                else:
                    pending[key] = wi
    never_b = ra_b - ra_same_b - used_later_b
    demand_b = st_bytes[1] + st_bytes[3]
    tot = demand_b + ra_b
    print(f'== {p.split("/")[-1]}: {len(dec)} decode windows, rows/window {dict(sorted(rows_hist.items()))}')
    print(f'  status counts {dict(sorted(st_n.items()))}  (0 hit, 1 read, 2 joined RA in flight, 3 spill, 4 hit on landed RA)')
    print(f'  demand reads {st_n[1]+st_n[3]} = {demand_b/1e9:.1f} GB; read-ahead reads {ra_n} = {ra_b/1e9:.1f} GB; total {tot/1e9:.1f} GB')
    print(f'  read-ahead used in its window: {ra_same} ({100*ra_same_b/max(ra_b,1):.1f}% of RA bytes); used later as a hit: '
          f'{used_later} ({100*used_later_b/max(ra_b,1):.1f}%); never used: {100*never_b/max(ra_b,1):.1f}% = {never_b/1e9:.1f} GB '
          f'({100*never_b/max(tot,1):.1f}% of all SSD bytes)')
    print(f'  hit share of routed expert uses: {100*(st_n[0]+st_n[4])/max(sum(st_n.values()),1):.1f}% (incl. hit on landed RA)')
