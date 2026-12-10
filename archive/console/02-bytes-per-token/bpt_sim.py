#!/usr/bin/env python3
"""Offline expert-cache simulator for the PS5 IQ3_S service (Spec 02, round 2, 11 Nov 2026).

CPU only: no GPU, no console, no model weights. It replays a routing trace (bpt_trace.py) through a model of the
demand cache of engine r9 and counts the expert bytes read from the SSD.

The default policy `cf` mirrors DemandSlots in r9 (v/t5/tail-build/include/strata/core/demand_slots.hpp) with the
served switches (STRATA_PS5_DEMAND_POLICY=cycle-frequency, STRATA_PS5_DEMAND_BESTFIT=1, STRATA_PS5_DECODE_HOT_MIB
set, STRATA_PS5_REQUEST_FREQ_RESET=1):
  * a layer first observes every demanded key (count += 1, seen = event) and finds the hits, then a second pass
    finds again and reserves a slot for each miss (expert_source.cpp retain_demands_impl, r9 lines 4168-4221);
  * a victim must be ready, not used in this window (epoch rule) and big enough; the smallest capacity class with
    such a slot wins; inside it an empty slot, else the lowest count / ceil(age in windows), then the least
    recently used, then the lowest slot index (reserve/prefer, demand_slots.hpp lines 102-161);
  * read-ahead (STRATA_PS5_PRED_AHEAD=4, rule rank2) reserves up to 4 uncached candidates of layer L before L's
    demand, in pa_candidates order (expert_source.cpp lines 3800-3851, 3925-3957); predictions add no count.

Other policies change only the victim choice: lru, lfu-decay-H (half-life H windows), cf-pow-P (count/age^P),
opt (Belady: farthest next demand, same constraints), and the switches --protect layer (only this layer's slots
and pending read-ahead are protected) and --layout uniform|requota.

Outputs JSON (and a TSV curve with --tsv). MB/token = (demand + read-ahead bytes) / tokens.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpt_trace as bt  # noqa: E402

NE = bt.N_EXPERT
INF = 1 << 60


class Sim:
    def __init__(self, slots, blob_bytes, gpu_keys, policy='cf', protect='window', tail_rank=6,
                 ra_limit=0, ra_rule='rank2', ra_guard=None, decay_h=None, power=1.0):
        self.blob = list(blob_bytes)
        self.gpu = set(gpu_keys)
        self.policy, self.protect, self.tail = policy, protect, tail_rank
        self.ra_limit, self.ra_rule, self.ra_guard = ra_limit, ra_rule, ra_guard
        self.decay_h, self.power = decay_h, power
        self.delta, self.cap_count = 0.0, 0
        S = len(slots)
        self.cap = np.array([c for c, _ in slots], dtype=np.int64)
        self.owner = np.array([o for _, o in slots], dtype=np.int64)
        self.last = np.zeros(S, dtype=np.int64)
        self.tev = np.full(S, -INF, dtype=np.int64)     # event of the last touch (window rule: window * 48 + layer)
        self.ahead = np.zeros(S, dtype=bool)
        self.index = np.full(bt.N_LAYERS * NE, -1, dtype=np.int64)
        occ = self.owner >= 0
        self.index[self.owner[occ]] = np.flatnonzero(occ)
        self.counts = np.zeros(bt.N_LAYERS * NE, dtype=np.float64)
        self.seen = np.full(bt.N_LAYERS * NE, -1, dtype=np.int64)
        self.clock = 0
        self.window = -1
        self.pe = -1                                       # policy event of the last observe
        # capacity classes, ascending; the slots of each class
        self.classes = sorted(set(self.cap.tolist()))
        self.cls_idx = {c: np.flatnonzero(self.cap == c) for c in self.classes}
        self.nu = None                                     # next-use event per key (Belady)
        self.stats = dict(demands=0, hits=0, demand_reads=0, demand_bytes=0, ra_reads=0, ra_bytes=0, ra_used=0,
                          ra_wasted=0, ra_guarded=0, spills=0, windows=0)
        self.vhash = 1469598103934665603                   # FNV-style hash of the victim sequence (bpt_replay.cpp)
        self.per_window = []
        self.per_layer_reads = np.zeros(bt.N_LAYERS, dtype=np.int64)

    # ---------------------------------------------------------------- policy
    def reset_frequency(self):                              # enable_cycle_frequency (request start)
        self.counts[:] = 0
        self.seen[:] = -1
        self.pe = -1

    def observe(self, key, layer):
        ev = self.window * 48 + layer
        if self.policy.startswith('lfu-decay'):
            h = self.decay_h * 48.0
            if self.seen[key] >= 0:
                self.counts[key] *= 2.0 ** (-(ev - self.seen[key]) / h)
        self.counts[key] += 1
        self.seen[key] = ev
        self.pe = ev

    def scores(self, owners):
        if self.policy == 'lru':
            return None
        if self.policy == 'opt':
            return -self.nu[owners].astype(np.float64)       # farthest next use first
        c = self.counts[owners]
        if self.policy.startswith('lfu-decay'):
            h = self.decay_h * 48.0
            d = np.where(self.seen[owners] >= 0, self.pe - self.seen[owners], 0)
            return c * np.exp2(-d / h)
        age = np.maximum(1, (self.pe - self.seen[owners] + 47) // 48).astype(np.float64)
        if self.power != 1.0:
            age = age ** self.power
        if self.delta:
            c = c - self.delta                             # cf-delta-D: probation, a key seen once scores (1-D)/age
        if self.cap_count:
            c = np.minimum(c, self.cap_count)              # cf-cap-C: counts saturate at C
        return c / age

    def protected(self, q):
        if self.protect == 'window':
            return self.tev[q] >= self.window * 48
        return self.tev[q] >= self.cur_event          # layer rule: this layer and pending read-ahead of later ones

    def victim(self, nbytes):
        for c in self.classes:
            if c < nbytes:
                continue
            idx = self.cls_idx[c]
            elig = idx[~self.protected(idx)]
            if elig.size == 0:
                continue
            empty = elig[self.owner[elig] < 0]
            if empty.size:
                return int(empty[0])
            sc = self.scores(self.owner[elig])
            if sc is not None:
                m = sc.min()
                elig = elig[sc == m]
            if elig.size > 1:
                elig = elig[self.last[elig] == self.last[elig].min()]
            return int(elig[0])
        return -1

    # ---------------------------------------------------------------- one layer
    def assign(self, q, key, ev):
        old = self.owner[q]
        self.vhash = ((self.vhash ^ (0xFFFFFF if old < 0 else int(old))) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        if old >= 0:
            self.index[old] = -1
        self.owner[q] = key
        self.index[key] = q
        self.clock += 1
        self.last[q] = self.clock
        self.tev[q] = ev
        return old

    def touch(self, q, ev):
        self.clock += 1
        self.last[q] = self.clock
        if self.tev[q] < ev:
            self.tev[q] = ev

    def read_ahead(self, layer, cand):
        n = 0
        ev = self.window * 48 + layer
        nb = self.blob[layer]
        for e in cand:
            if n >= self.ra_limit:
                break
            key = layer * NE + e
            if self.index[key] >= 0:
                continue
            q = self.victim(nb)
            if q < 0:
                continue
            if self.ra_guard is not None and self.owner[q] >= 0:
                s = self.scores(self.owner[q:q + 1])
                if s is not None and s[0] > self.ra_guard:
                    self.stats['ra_guarded'] += 1
                    continue
            if self.owner[q] >= 0 and self.ahead[q]:
                self.stats['ra_wasted'] += 1
            self.assign(q, key, ev)
            self.ahead[q] = True
            self.stats['ra_reads'] += 1
            self.stats['ra_bytes'] += nb
            n += 1

    def demand(self, layer, experts):
        ev = self.window * 48 + layer
        self.cur_event = ev
        nb = self.blob[layer]
        keys = [layer * NE + e for e in experts]
        for key in keys:                                    # pass 1: observe, then find
            self.observe(key, layer)
            if self.nu is not None:
                self.advance_nu(key)
            q = self.index[key]
            if q >= 0:
                self.stats['hits'] += 1
                self.touch(q, ev)
                if self.ahead[q]:
                    self.stats['ra_used'] += 1
                    self.ahead[q] = False
        reads = 0
        for key in keys:                                    # pass 2: find again, or reserve
            q = self.index[key]
            if q >= 0:
                self.touch(q, ev)
                continue
            q = self.victim(nb)
            if q < 0:
                self.stats['spills'] += 1
                continue
            if self.owner[q] >= 0 and self.ahead[q]:
                self.stats['ra_wasted'] += 1
            self.ahead[q] = False
            self.assign(q, key, ev)
            reads += 1
        self.stats['demands'] += len(keys)
        self.stats['demand_reads'] += reads
        self.stats['demand_bytes'] += reads * nb
        self.per_layer_reads[layer] += reads
        return reads

    # ---------------------------------------------------------------- Belady support
    def prepare_opt(self, seq):
        """seq: list of (event, key) demands in order. nu[key] = event of the key's next demand (INF if none)."""
        self.nu = np.full(bt.N_LAYERS * NE, INF, dtype=np.int64)
        self._next = {}
        self._pos = {}
        by_key = {}
        for ev, key in seq:
            by_key.setdefault(key, []).append(ev)
        self._uses = by_key
        for key, evs in by_key.items():
            self.nu[key] = evs[0]
            self._pos[key] = 0

    def advance_nu(self, key):
        p = self._pos.get(key)
        if p is None:
            return
        evs = self._uses[key]
        p += 1
        self._pos[key] = p
        self.nu[key] = evs[p] if p < len(evs) else INF


def demand_sequence(trace, tail_rank):
    seq = []
    for wi, w in enumerate(trace.windows):
        for L in w.layers:
            if not L.rows and not L.status:
                continue
            dem = [k - L.layer * NE for k in L.status] if L.status else \
                bt.demand_of(L.rows, L.layer, tail_rank, trace.gpu_keys)
            for e in dem:
                seq.append((wi * 48 + L.layer, L.layer * NE + e))
    return seq


def run(trace, slots, blob_bytes, policy='cf', protect='window', ra_limit=0, ra_rule='rank2', ra_guard=None,
        decay_h=None, power=1.0, tokens=None, tail_rank=6, phases=(0, 1)):
    sim = Sim(slots, blob_bytes, trace.gpu_keys, policy, protect, tail_rank, ra_limit, ra_rule, ra_guard,
              decay_h, power)
    if policy == 'opt':
        sim.prepare_opt(demand_sequence(trace, tail_rank))
    sim.reset_frequency()
    live_reads = live_hits = sim_live_agree = 0
    for wi, w in enumerate(trace.windows):
        if w.phase not in phases:
            continue
        sim.window = wi
        sim.stats['windows'] += 1
        before = sim.stats['demand_reads'] + sim.stats['ra_reads']
        for L in w.layers:
            if not L.rows and not L.status:
                continue
            sim.cur_event = wi * 48 + L.layer
            if ra_limit:
                cand = None
                if L.pred_rows:
                    cand = bt.pa_candidates(L.pred_rows, L.layer, trace.gpu_keys, ra_rule)
                elif L.layer in w.ahead:
                    cand = w.ahead[L.layer][1]
                if cand:
                    sim.read_ahead(L.layer, cand)
            if L.status:                                    # RTR1: the engine's own demand list, in its order
                dem = [k - L.layer * NE for k in L.status]
            else:
                dem = bt.demand_of(L.rows, L.layer, tail_rank, trace.gpu_keys)
            hits_before = {e for e in dem if sim.index[L.layer * NE + e] >= 0}
            sim.demand(L.layer, dem)
            if L.live_read is not None:
                live_reads += len(L.live_read)
                live_hits += len(set(dem) & L.live_cached)
                sim_live_agree += len(hits_before & L.live_cached)
        sim.per_window.append(sim.stats['demand_reads'] + sim.stats['ra_reads'] - before)
    s = dict(sim.stats)
    s['ra_wasted'] += int(sim.ahead.sum())                 # still unused at the end
    total = s['demand_bytes'] + s['ra_bytes']
    s['total_bytes'] = total
    s['slots'] = len(slots)
    s['slot_bytes'] = int(sum(c for c, _ in slots))
    s['hit_rate'] = s['hits'] / max(1, s['demands'])
    if tokens:
        s['tokens'] = tokens
        s['mb_per_token'] = total / tokens / 1e6
        s['demand_mb_per_token'] = s['demand_bytes'] / tokens / 1e6
        s['ra_mb_per_token'] = s['ra_bytes'] / tokens / 1e6
    if live_reads:
        s['live_reads'] = live_reads
        s['live_hits'] = live_hits
        s['live_hit_agreement'] = sim_live_agree / max(1, live_hits)
    s['per_layer_reads'] = sim.per_layer_reads.tolist()
    s['victims_hash'] = '%016x' % sim.vhash
    s['per_window_reads'] = sim.per_window
    return s


def export_fixture(trace, slots, blob_bytes, path, ra_limit=0, ra_rule='rank2', tail_rank=6):
    """Write the event stream run() replays as a bpt_replay.cpp fixture (same order: W per window, R at start,
    P before D for a layer with read-ahead candidates)."""
    with open(path, 'w') as f:
        f.write(f'RPL1 {bt.N_LAYERS * NE} {len(slots)}\n')
        for c, o in slots:
            f.write(f'{o} {c}\n')
        f.write('R\n')
        for w in trace.windows:
            f.write('W\n')
            for L in w.layers:
                if not L.rows and not L.status:
                    continue
                nb = blob_bytes[L.layer]
                if ra_limit:
                    cand = None
                    if L.pred_rows:
                        cand = bt.pa_candidates(L.pred_rows, L.layer, trace.gpu_keys, ra_rule)
                    elif L.layer in w.ahead:
                        cand = w.ahead[L.layer][1]
                    if cand:
                        keys = [L.layer * NE + e for e in cand]
                        f.write(f'P {L.layer} {nb} {ra_limit} {len(keys)} ' + ' '.join(map(str, keys)) + '\n')
                dem = [k - L.layer * NE for k in L.status] if L.status else \
                    bt.demand_of(L.rows, L.layer, tail_rank, trace.gpu_keys)
                keys = [L.layer * NE + e for e in dem]
                f.write(f'D {L.layer} {nb} {len(keys)} ' + ' '.join(map(str, keys)) + '\n')
        f.write('E\n')


def requota_slots(trace, base_slots, blob_bytes, tail_rank=6, step=8, policy='cf'):
    """Re-split the same bytes among the capacity classes by greedy marginal gain per byte, each class simulated
    alone (demands of the layers whose blob equals the class size). Returns the new slot table and the curves."""
    total = sum(c for c, _ in base_slots)
    classes = sorted(set(blob_bytes))
    layers_of = {c: [l for l in range(bt.N_LAYERS) if blob_bytes[l] == c] for c in classes}
    current = {c: sum(1 for cc, _ in base_slots if cc == c) for c in classes}
    curves = {}
    for c in classes:
        sub = bt.Trace(windows=[bt.Window(index=w.index, phase=w.phase,
                                          layers=[L for L in w.layers if L.layer in layers_of[c]])
                                for w in trace.windows], gpu_keys=trace.gpu_keys)
        lo, hi = max(step, current[c] // 3), current[c] * 3
        pts = sorted(set(list(range(lo, hi + 1, max(step, (hi - lo) // 24))) + [current[c]]))
        curve = {}
        for n in pts:
            sl = [(c, -1)] * n
            r = run(sub, sl, blob_bytes, policy=policy, tail_rank=tail_rank)
            curve[n] = r['demand_reads']
        curves[c] = curve
    # greedy: start at the minimum of each curve's domain, add the class step with the best reads saved per byte
    alloc = {c: min(curves[c]) for c in classes}
    used = sum(alloc[c] * c for c in classes)

    def interp(c, n):
        xs = sorted(curves[c])
        if n <= xs[0]:
            return curves[c][xs[0]]
        if n >= xs[-1]:
            return curves[c][xs[-1]]
        for a, b in zip(xs, xs[1:]):
            if a <= n <= b:
                return curves[c][a] + (curves[c][b] - curves[c][a]) * (n - a) / (b - a)
    while True:
        best, gain = None, 0.0
        for c in classes:
            if used + step * c > total or alloc[c] + step > max(curves[c]):
                continue
            g = (interp(c, alloc[c]) - interp(c, alloc[c] + step)) * blob_bytes[layers_of[c][0]] / (step * c)
            if g > gain:
                best, gain = c, g
        if best is None:
            break
        alloc[best] += step
        used += step * best
    slots = []
    for c in classes:
        slots += [(c, -1)] * alloc[c]
    return slots, dict(current=current, requota=alloc, curves={str(c): v for c, v in curves.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trace')
    ap.add_argument('--kind', choices=['rtr1', 'legacy', 'predtsv'])
    ap.add_argument('--ecap', type=int, default=None, help='emulate ECAP on a pre-ECAP legacy trace (E)')
    ap.add_argument('--profile', required=True)
    ap.add_argument('--layout', required=True, help='native-experts-source.txt (blob bytes per layer)')
    ap.add_argument('--base-gib', type=float, nargs='+', default=[3.9])
    ap.add_argument('--hot-mib', type=int, nargs='+', default=[768])
    ap.add_argument('--policy', nargs='+', default=['cf'],
                    help='cf lru opt lfu-decay-H cf-pow-P (e.g. lfu-decay-8 cf-pow-0.5)')
    ap.add_argument('--protect', choices=['window', 'layer'], default='window')
    ap.add_argument('--ra', type=int, default=0, help='read-ahead limit per layer (served: 4); needs predictions')
    ap.add_argument('--ra-rule', default='rank2')
    ap.add_argument('--ra-guard', type=float, default=None, help='skip a read-ahead whose victim scores above this')
    ap.add_argument('--tokens', type=float, default=None, help='tokens in the trace (for MB/token)')
    ap.add_argument('--tail-rank', type=int, default=6)
    ap.add_argument('--initial', choices=['profile', 'empty', 'snapshot'], default='profile')
    ap.add_argument('--layout-mode', choices=['classes', 'requota'], default='classes')
    ap.add_argument('--out', help='write JSON here')
    ap.add_argument('--tsv', help='write the capacity curve here')
    a = ap.parse_args()
    tr = bt.load(a.trace, a.kind, a.ecap)
    blob = bt.read_layout(a.layout)
    prof = bt.read_profile(a.profile)
    rows, t0 = [], time.time()
    for base in a.base_gib:
        for hot in a.hot_mib:
            slots, gpu = bt.build_slots(prof, blob, base, hot)
            if not tr.gpu_keys:
                tr.gpu_keys = gpu
            trx = tr
            if a.initial == 'empty':
                slots = [(c, -1) for c, _ in slots]
            elif a.initial == 'snapshot' and tr.snapshots:
                # the last snapshot (normally the hot-extension admission): replay the windows after it
                at, slots = tr.snapshots[-1][0], tr.snapshots[-1][1]
                trx = bt.Trace(windows=tr.windows[at:], blob_bytes=tr.blob_bytes, gpu_keys=tr.gpu_keys,
                               tail_rank=tr.tail_rank, ecap=tr.ecap, source=tr.source)
            extra = {}
            if a.layout_mode == 'requota':
                slots, extra = requota_slots(trx, slots, blob, a.tail_rank)
            for pol in a.policy:
                kw = {}
                name = pol
                if pol.startswith('lfu-decay-'):
                    kw['decay_h'] = float(pol.split('-')[-1])
                    pol = 'lfu-decay'
                elif pol.startswith('cf-pow-'):
                    kw['power'] = float(pol.split('-')[-1])
                    pol = 'cf'
                r = run(trx, slots, blob, policy=pol, protect=a.protect, ra_limit=a.ra, ra_rule=a.ra_rule,
                        ra_guard=a.ra_guard, tokens=a.tokens, tail_rank=a.tail_rank, **kw)
                r.update(base_gib=base, hot_mib=hot, policy=name, protect=a.protect, ra=a.ra, **extra)
                rows.append(r)
                print(f"base {base:4.2f} GiB hot {hot:5d} MiB slots {r['slots']:5d} {name:14s} "
                      f"reads {r['demand_reads']:6d} ra {r['ra_reads']:6d} (used {r['ra_used']}) "
                      f"hit {r['hit_rate']:.4f}" + (f" MB/tok {r['mb_per_token']:.2f}" if a.tokens else '')
                      + (f" live {r.get('live_reads')}" if r.get('live_reads') else ''), flush=True)
    out = dict(trace=str(a.trace), windows=len(tr.windows), seconds=round(time.time() - t0, 1),
               scope='Offline replay of a routing trace through a model of the r9 demand cache. Bytes only: no '
                     'SSD timing, no GPU time, no speed claim.', results=rows)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + '\n')
    if a.tsv:
        with open(a.tsv, 'w') as f:
            f.write('base_gib\thot_mib\tslots\tslot_bytes\tpolicy\tdemand_reads\tra_reads\ttotal_bytes\tmb_per_token\n')
            for r in rows:
                f.write(f"{r['base_gib']}\t{r['hot_mib']}\t{r['slots']}\t{r['slot_bytes']}\t{r['policy']}\t"
                        f"{r['demand_reads']}\t{r['ra_reads']}\t{r['total_bytes']}\t{r.get('mb_per_token', '')}\n")


if __name__ == '__main__':
    main()
