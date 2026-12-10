#!/usr/bin/env python3
"""Exact-mode replay: the hot extension empty at decode start (today) vs pre-filled from the expert profile.
Counts SSD bytes in the first N decode windows (the thinking phase) and in all of them. n12, 12 Nov 2026."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02-bytes-per-token'))
import bpt_sim as SIM, bpt_trace as bt  # noqa: E401,E402

def main(profile, layout, paths, first=40):
    blob = bt.read_layout(layout)
    rank = [l * 512 + e for l, e in bt.read_profile(profile)]
    for p in paths:
        tr = bt.read_rtr1(p)
        at, slots = next((a, s) for a, s, r in tr.snapshots if r == 1)
        resident = {o for c, o in slots if o >= 0}
        fill = [k for k in rank if k not in resident]
        seeded, it = [], iter(fill)
        for cap, owner in slots:
            if owner >= 0:
                seeded.append((cap, owner)); continue
            k = next(it)
            while blob[k // 512] > cap:
                k = next(it)
            seeded.append((cap, k))
        for label, sl in (('empty (today)', slots), ('pre-filled from profile', seeded)):
            for n, ws in ((first, tr.windows[at:at + first]), ('all', tr.windows[at:])):
                trx = bt.Trace(windows=ws, blob_bytes=tr.blob_bytes, gpu_keys=tr.gpu_keys, tail_rank=0, ecap=0)
                r = SIM.run(trx, sl, blob, policy='cf', ra_limit=4, tail_rank=0, phases=(1,))
                gb = (r['demand_bytes'] + r['ra_bytes']) / 1e9
                print(f'{Path(p).name} {label:24s} windows {n!s:>4}: {gb:6.2f} GB')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
