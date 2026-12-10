#!/usr/bin/env python3
"""Cache admission bypass in the offline expert-cache simulator (strata-ps5, 1 Dec 2026). CPU only.

  python3 -I bpt_sim_admit.py TRACE.rtr1 [...] [--tokens 1000] [--pool 16 48 0] [--shape 2] [--ra 4]

The rule of patch `admit-bypass` (STRATA_PS5_ADMIT_BYPASS=1, up_cache.py; ported from project-maya bfd36b9c, MIT):
a demand miss whose score is below the score of the victim its reservation would evict is read into a spill buffer
and NOT cached; the victim stays. An empty victim slot always admits. Misses are decided in demand order; the
bypass candidates of a layer are deferred to the end of the layer (as in the engine patch) and take a spill buffer
only while one is free (the pool also serves the misses that find no slot at all); without a free buffer the miss is
admitted as before.

This reuses console/02-bytes-per-token/bpt_sim.py unchanged: AdmitSim subclasses its Sim and replaces only
demand(); bpt_sim.run() is called with its module-level Sim swapped for the subclass during the call.

Each trace is replayed like bpt_validate.py (gate G1): from its last slot snapshot that has windows after it, with
the recorded read-ahead candidate lists (--ra 4 by default). Every arm uses the same start state, so the numbers
are a relative comparison. MB/token counts every SSD read: demand reads (cached or bypassed) + read-ahead reads.
A miss that finds no slot at all is counted as a spill (bpt_sim's own accounting: not in the bytes) in both arms.

--rule count compares raw demand counts instead (closer to Maya's IK2_LFU, whose score is a count with no age).
--shape 2 adds the served score (count - 0.5) / age^2 (STRATA_PS5_CF_SHAPE=2); --shape 1 is count / age.
--pool lists spill-pool sizes per layer (STRATA_PS5_SPILL_POOL; 0 = unlimited). --charge N removes N bytes'
worth of the hot extension's trailing slots per extra pool buffer beyond 16, to price a larger pool in cache RAM
(default: the largest blob, as the pool allocates).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BPT = HERE.parent.parent / '02-bytes-per-token'   # console/02-bytes-per-token (bpt_sim.py, bpt_trace.py)
sys.path.insert(0, str(BPT))
import bpt_sim as bs  # noqa: E402
import bpt_trace as bt  # noqa: E402


class AdmitSim(bs.Sim):
    """bpt_sim.Sim with the admission-bypass rule in demand(). admit=False: bpt_sim's demand() unchanged."""
    admit = False
    pool = 16          # spill buffers per layer (0 = unlimited)
    rule = 'score'     # 'score': the eviction score (engine mode 1); 'count': the raw demand count (engine mode 2)
    delta = 0.0        # served CF_SHAPE=2: 0.5 (Sim reads self.delta in scores())

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.delta = type(self).delta
        self.stats.update(bypass=0, bypass_fallback=0)

    def score1(self, key):
        s = self.scores(np.array([key], dtype=np.int64))
        return None if s is None else float(s[0])

    def loses(self, key, owner):
        if self.rule == 'count':
            return self.counts[key] < self.counts[owner]
        return self.score1(key) < self.score1(owner)

    def demand(self, layer, experts):
        if not self.admit or self.policy != 'cf':
            return super().demand(layer, experts)
        ev = self.window * 48 + layer
        self.cur_event = ev
        nb = self.blob[layer]
        keys = [layer * bs.NE + e for e in experts]
        for key in keys:                                    # pass 1: as bpt_sim.Sim.demand
            self.observe(key, layer)
            q = self.index[key]
            if q >= 0:
                self.stats['hits'] += 1
                self.touch(q, ev)
                if self.ahead[q]:
                    self.stats['ra_used'] += 1
                    self.ahead[q] = False
        reads, late = 0, []
        free = self.pool if self.pool > 0 else 1 << 30      # spill buffers left in this layer

        def admit(key):
            nonlocal reads, free
            q = self.victim(nb)
            if q < 0:
                self.stats['spills'] += 1
                free -= 1                                   # the no-slot miss takes a spill buffer (STRATA_PS5_SPILL_POOL)
                return
            if self.owner[q] >= 0 and self.ahead[q]:
                self.stats['ra_wasted'] += 1
            self.ahead[q] = False
            self.assign(q, key, ev)
            reads += 1

        for key in keys:                                    # pass 2: find again, defer the bypass candidates, or reserve
            q = self.index[key]
            if q >= 0:
                self.touch(q, ev)
                continue
            v = self.victim(nb)
            if v >= 0 and self.owner[v] >= 0 and self.loses(key, int(self.owner[v])):
                late.append(key)
                continue
            admit(key)
        for key in late:                                    # the deferred: a free spill buffer, else admit as before
            if free > 0:
                free -= 1
                reads += 1
                self.stats['bypass'] += 1
            else:
                self.stats['bypass_fallback'] += 1
                admit(key)
        self.stats['demands'] += len(keys)
        self.stats['demand_reads'] += reads
        self.stats['demand_bytes'] += reads * nb
        self.per_layer_reads[layer] += reads
        return reads


def run(trace, slots, blob, admit, pool, delta, power, ra, rule='score'):
    cls = type('AdmitSimCfg', (AdmitSim,), dict(admit=admit, pool=pool, delta=delta, rule=rule))
    saved = bs.Sim
    bs.Sim = cls
    try:
        return bs.run(trace, slots, blob, 'cf', ra_limit=ra, power=power)
    finally:
        bs.Sim = saved


def charge(slots, nbytes):
    """Drop trailing empty slots (the hot extension's end) worth at least nbytes."""
    out, left = list(slots), nbytes
    while left > 0 and out and out[-1][1] < 0:
        left -= out[-1][0]
        out.pop()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('traces', nargs='+')
    ap.add_argument('--tokens', type=float, default=1000.0, help='decode tokens per trace (p8k-1000: 1000)')
    ap.add_argument('--pool', type=int, nargs='+', default=[16, 48, 0])
    ap.add_argument('--shape', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--ra', type=int, default=4)
    ap.add_argument('--rule', nargs='+', default=['score'], choices=['score', 'count'],
                    help="score: victim's eviction score vs the miss's (mode 1); count: raw demand counts (mode 2)")
    ap.add_argument('--charge', action='store_true', help='price pool buffers beyond 16 in hot-extension slots')
    ap.add_argument('--out')
    a = ap.parse_args()
    rows = []
    for path in a.traces:
        tr = bt.read_rtr1(path)
        usable = [sn for sn in tr.snapshots if sn[0] < len(tr.windows)]
        if not usable:
            print(f'{path}: no snapshot with windows after it')
            continue
        at, slots = usable[-1][0], usable[-1][1]
        sub = bt.Trace(windows=tr.windows[at:], blob_bytes=tr.blob_bytes, gpu_keys=tr.gpu_keys,
                       tail_rank=tr.tail_rank, ecap=tr.ecap)
        big = max(tr.blob_bytes)
        for shape in a.shape:
            delta, power = (0.5, 2.0) if shape == 2 else (0.0, 1.0)
            base = run(sub, slots, tr.blob_bytes, False, 16, delta, power, a.ra)
            b_tot = base['total_bytes']
            print(f"{Path(path).name} shape {shape}: {len(sub.windows)} windows, {len(slots)} slots; no admission: "
                  f"{b_tot / a.tokens / 1e6:7.2f} MB/token (demand {base['demand_bytes'] / a.tokens / 1e6:.2f}, "
                  f"read-ahead {base['ra_bytes'] / a.tokens / 1e6:.2f}), spills {base['spills']}", flush=True)
            rows.append(dict(trace=Path(path).name, shape=shape, admit=False, pool=16, slots=len(slots),
                             mb_per_token=b_tot / a.tokens / 1e6, demand_reads=base['demand_reads'],
                             ra_reads=base['ra_reads'], spills=base['spills']))
            for rule, pool in [(ru, po) for ru in a.rule for po in a.pool]:
                sl = slots
                if a.charge and (pool == 0 or pool > 16):
                    extra = (64 if pool == 0 else pool) - 16
                    sl = charge(slots, extra * ((big + 4095) & ~4095))
                r = run(sub, sl, tr.blob_bytes, True, pool, delta, power, a.ra, rule)
                t = r['total_bytes']
                print(f"    admit-bypass {rule:5s} pool {pool or 'inf':>3}: {t / a.tokens / 1e6:7.2f} MB/token "
                      f"({100.0 * (t / b_tot - 1):+6.2f}%; demand {100.0 * (r['demand_bytes'] / max(1, base['demand_bytes']) - 1):+6.2f}%, "
                      f"read-ahead {100.0 * (r['ra_bytes'] / max(1, base['ra_bytes']) - 1):+6.2f}%), bypassed {r['bypass']}, "
                      f"fallback {r['bypass_fallback']}, spills {r['spills']}, slots {len(sl)}", flush=True)
                rows.append(dict(trace=Path(path).name, shape=shape, admit=True, rule=rule, pool=pool, slots=len(sl),
                                 mb_per_token=t / a.tokens / 1e6, change_pct=100.0 * (t / b_tot - 1),
                                 demand_reads=r['demand_reads'], ra_reads=r['ra_reads'], bypass=r['bypass'],
                                 bypass_fallback=r['bypass_fallback'], spills=r['spills']))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(scope='Offline replay (bytes only, no timing); relative comparison',
                                               rows=rows), indent=1) + '\n')


if __name__ == '__main__':
    main()
