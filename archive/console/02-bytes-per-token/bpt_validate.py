#!/usr/bin/env python3
"""Gate G1 of Spec 02: does the replay reproduce a recorded RTR1 trace? (CPU only)

  python3 bpt_validate.py rt-12345.rtr1 [more.rtr1 ...] [--tolerance-demand 2 --tolerance-ra 3]

For each trace: start from its last slot snapshot (normally the hot-extension admission), replay the windows after
it with today's policy (cf) and read-ahead limit 4 fed with the recorded candidate lists, and compare with the
engine's own outcomes recorded in the same windows: demand reads = keys with status 1 (read) or 3 (spill); read-ahead
reads = the reservations of the 'A' records. Also prints the Belady gap and the best simple rules for gate G2.
Exit 0 when every trace is within tolerance.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bpt_sim as bs  # noqa: E402
import bpt_trace as bt  # noqa: E402


def live_counts(tr):
    demand = sum(1 for w in tr.windows for L in w.layers if L.status for st in L.status.values() if st in (1, 3))
    ra = sum(len(res) for w in tr.windows for (_lim, _c, res) in w.ahead.values())
    return demand, ra


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('traces', nargs='+')
    ap.add_argument('--tolerance-demand', type=float, default=2.0)
    ap.add_argument('--tolerance-ra', type=float, default=3.0)
    ap.add_argument('--ra', type=int, default=4)
    ap.add_argument('--policies', nargs='*', default=['opt', 'lru', 'cf-pow-2'])
    a = ap.parse_args()
    ok = True
    for path in a.traces:
        tr = bt.read_rtr1(path)
        if not tr.snapshots:
            print(f'{path}: no slot snapshot: cannot replay from the live start state')
            ok = False
            continue
        # The last snapshot that still has windows after it: a trace ends with the hot extension's
        # release (reason 2), and replaying from that snapshot would replay nothing.
        usable = [sn for sn in tr.snapshots if sn[0] < len(tr.windows)]
        if not usable:
            print(f'{path}: every snapshot is at the end of the trace: nothing to replay')
            ok = False
            continue
        at, slots = usable[-1][0], usable[-1][1]
        sub = bt.Trace(windows=tr.windows[at:], blob_bytes=tr.blob_bytes, gpu_keys=tr.gpu_keys,
                       tail_rank=tr.tail_rank, ecap=tr.ecap)
        live_d, live_ra = live_counts(sub)
        r = bs.run(sub, slots, tr.blob_bytes, 'cf', ra_limit=a.ra)
        dd = 100.0 * (r['demand_reads'] - live_d) / max(1, live_d)
        dr = 100.0 * (r['ra_reads'] - live_ra) / max(1, live_ra)
        good = abs(dd) <= a.tolerance_demand and abs(dr) <= a.tolerance_ra
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} {path}: {len(sub.windows)} windows after snapshot; demand reads live {live_d} "
              f"replay {r['demand_reads']} ({dd:+.2f}%); read-ahead live {live_ra} replay {r['ra_reads']} ({dr:+.2f}%)")
        base = r['demand_reads'] + r['ra_reads']
        for pol in a.policies:
            kw, name = {}, pol
            if pol.startswith('cf-pow-'):
                kw, pol = dict(power=float(pol.split('-')[-1])), 'cf'
            elif pol.startswith('lfu-decay-'):
                kw, pol = dict(decay_h=float(pol.split('-')[-1])), 'lfu-decay'
            x = bs.run(sub, slots, tr.blob_bytes, pol, ra_limit=a.ra, **kw)
            t = x['demand_reads'] + x['ra_reads']
            print(f"     {name:10s} total {100.0 * (t / base - 1):+6.2f}%  demand {100.0 * (x['demand_reads'] / max(1, r['demand_reads']) - 1):+6.2f}%")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
