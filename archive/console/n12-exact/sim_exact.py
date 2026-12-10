#!/usr/bin/env python3
"""Replay exact-mode RTR1 traces through spec 02's cache simulator (n12, 12 Nov 2026).

Starts from the hot-extension admission snapshot (reason 1), not the last snapshot, and compares eviction policies and
cache sizes for exact decode (no tail skip, no cap). Read-ahead uses the engine's own logged candidates ('A' records).

    python3 -B sim_exact.py PROFILE LAYOUT TRACE [TRACE ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02-bytes-per-token'))
import bpt_sim as SIM   # noqa: E402
import bpt_trace as bt  # noqa: E402

POLICIES = [('cf', {}), ('lru', {}), ('lfu-decay-200', dict(decay_h=200)), ('cf-pow-2', dict(power=2.0)), ('opt', {})]


def admitted(tr):
    for at, slots, reason in tr.snapshots:
        if reason == 1:
            return at, slots
    raise SystemExit('no hot-extension admission snapshot in the trace')


def main(profile, layout, paths):
    blob = bt.read_layout(layout)
    for p in paths:
        tr = bt.read_rtr1(p)
        at, slots = admitted(tr)
        trx = bt.Trace(windows=tr.windows[at:], blob_bytes=tr.blob_bytes, gpu_keys=tr.gpu_keys, tail_rank=0, ecap=0,
                       source=tr.source)
        dec = sum(1 for w in trx.windows if w.phase == 1)
        live = sum(1 for w in trx.windows if w.phase == 1 for L in w.layers for s in (L.status or {}).values() if s in (1, 3))
        live_ra = sum(len(r) for w in trx.windows if w.phase == 1 for (_l, (_lim, _c, r)) in w.ahead.items())
        print(f'== {Path(p).name}: {dec} decode windows; live demand reads {live}, live read-ahead {live_ra}; '
              f'{len(slots)} slots ({sum(1 for c, o in slots if o >= 0)} filled)')
        for extra_mib in (0, 448, 1024):
            sl = list(slots)
            if extra_mib:
                big = max(blob)
                add = extra_mib * 2**20 // big
                sl = sl + [(big, -1)] * int(add)
            for name, kw in POLICIES:
                pol = 'lfu-decay' if name.startswith('lfu-decay') else 'cf' if name.startswith('cf-pow') else name
                r = SIM.run(trx, sl, blob, policy=pol, protect='window', ra_limit=4, tokens=1000, tail_rank=0,
                            phases=(1,), **kw)
                gb = (r.get('demand_bytes', 0) + r.get('ra_bytes', 0)) / 1e9
                print(f'  +{extra_mib:4d} MiB {name:14s} demand {r.get("demand_reads")} ra {r.get("ra_reads")} '
                      f'bytes {gb:7.1f} GB')


if __name__ == '__main__':
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
