#!/usr/bin/env python3
"""Self-test of the Spec 02 offline tools on synthetic traces (CPU only, about a minute).

  python3 bpt_selftest.py            exit 0 = all PASS

1. RTR1 writer -> reader round trip.
2. demand_of: GPU keys out, every-row rank >= tail out, first-appearance order.
3. ecap_emulate: at most `cap` distinct ids, row 0 unchanged, the best rank of every kept id unchanged.
4. pa_candidates: the r9 order (votes, best rank, id) and the rank <= 2 filter.
5. Belady (opt) reads no more than cf, lru, lfu-decay and cf-pow at three capacities.
6. More slots never cost reads (opt, lru; 0.5% tolerance for the window rule).
7. Belady equals an exhaustive search on 40 tiny cases (one class, nothing protected).
8. The Python cf model equals the engine's own DemandSlots (bpt_replay.cpp) call for call, with read-ahead
   (needs g++ and the r9 header; skipped with a note otherwise).
"""
import itertools
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

def _repo_root() -> Path:
    """The repository root: the nearest ancestor that holds ps5/engine-src/r9 (this folder can be copied
    next to the builder on the console, or kept at ps5/02-bytes-per-token in the repository)."""
    for parent in (HERE, *HERE.parents):
        if (parent / 'ps5/engine-src/r9').is_dir():
            return parent
    return HERE.parents[3]

sys.path.insert(0, str(HERE))
import bpt_sim as bs  # noqa: E402
import bpt_trace as bt  # noqa: E402

REPO = _repo_root()
R9_INC = REPO / 'ps5/engine-src/r9/v/t5/tail-build/include'
BLOB = [2046400] * 48
RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append(ok)
    print(('PASS ' if ok else 'FAIL ') + name + (f'  ({detail})' if detail else ''), flush=True)


def synthetic(windows=60, seed=1, n_hot=40, rows_max=4, drift=0.05, with_pred=True):
    """Zipf-like popularity per layer, a hot set that drifts, 1..rows_max rows per window, rank-ordered rows and a
    noisy next-layer prediction. Not the model's routing: only a stress for the invariants."""
    rng = random.Random(seed)
    hot = [rng.sample(range(512), n_hot) for _ in range(48)]
    tr = bt.Trace(windows=[], blob_bytes=BLOB)
    for w in range(windows):
        T = rng.randint(1, rows_max)
        win = bt.Window(index=w)
        for l in range(48):
            if rng.random() < drift:
                hot[l][rng.randrange(n_hot)] = rng.randrange(512)
            rows = []
            for _ in range(T):
                ids = []
                while len(ids) < 10:
                    e = hot[l][min(n_hot - 1, int(rng.paretovariate(1.2)) - 1)] if rng.random() < 0.85 else rng.randrange(512)
                    if e not in ids:
                        ids.append(e)
                rows.append(ids)
            pred = None
            if with_pred:
                pred = []
                for r in rows:
                    noisy = [e if rng.random() < 0.7 else rng.randrange(512) for e in r]
                    seen, row = set(), []
                    for j, e in enumerate(noisy):
                        if e not in seen:
                            seen.add(e)
                            row.append((e, round(0.3 / (j + 1), 3)))
                    pred.append(row)
            win.layers.append(bt.Layer(layer=l, rows=rows, pred_rows=pred))
        tr.windows.append(win)
    return tr


def single_class_slots(n, filled=0):
    return [(2046400, k if i < filled else -1) for i, k in enumerate(range(n))]


def test_roundtrip(tmp):
    path = tmp / 'rt.rtr1'
    w = bt.Rtr1Writer(path, BLOB, gpu_keys=[3, 515], tail_rank=6, ecap=16)
    w.request(0, 1)
    w.snapshot([(2046400, 7), (1510400, -1)], reason=0)
    w.window(0)
    w.layer(1, [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], [(513, 0, None), (514, 1, 7)])
    w.ahead(2, 4, [11, 12], [(1035, 7)])
    w.snapshot([(2046400, 7), (1510400, 1035)], reason=1)
    w.window(1)
    w.close()
    tr = bt.read_rtr1(path)
    ok = (tr.gpu_keys == {3, 515} and tr.tail_rank == 6 and tr.ecap == 16 and len(tr.windows) == 2
          and [x.phase for x in tr.windows] == [0, 1]
          and tr.windows[0].layers[0].status == {513: 0, 514: 1} and tr.windows[0].layers[0].victims == {514: 7}
          and tr.windows[0].ahead[2] == (4, [11, 12], [(1035, 7)]) and len(tr.snapshots) == 2)
    check('1. RTR1 writer -> reader round trip', ok)


def test_demand():
    rows = [[5, 6, 7, 8, 9, 10, 11, 12, 13, 14], [6, 5, 20, 21, 22, 23, 13, 24, 25, 26]]
    d = bt.demand_of(rows, 2, tail_rank=6, gpu_keys={2 * 512 + 7})
    # 13: rank 8 and 6 -> skipped; 11, 12, 14 rank >= 6 -> skipped; 24-26 rank >= 7 skipped; 7 GPU
    ok = d == [5, 6, 8, 9, 10, 20, 21, 22, 23]
    check('2. demand_of: GPU keys, tail skip, order', ok, str(d))


def test_ecap():
    rng = random.Random(7)
    bad = 0
    for _ in range(300):
        T = rng.randint(2, 8)
        rows = [rng.sample(range(512), 10) for _ in range(T)]
        if rng.random() < 0.3:
            rows = [rows[0]] + [r[:5] + rows[0][5:] for r in rows[1:]]
        out = bt.ecap_emulate(rows, 16)
        flat = [e for r in out for e in r]
        kept_ranks = {}
        for r in out:
            for j, e in enumerate(r):
                kept_ranks[e] = min(kept_ranks.get(e, 99), j)
        if len(set(flat)) > 16 or out[0] != rows[0]:
            bad += 1
            continue
        # every kept id keeps the best rank it had among the kept entries (rank fold)
        orig = {}
        for r in rows:
            for j, e in enumerate(r):
                if e in kept_ranks:
                    orig[e] = min(orig.get(e, 99), j)
        if any(kept_ranks[e] < orig[e] for e in kept_ranks):
            bad += 1
    check('3. ecap_emulate: <= 16 distinct, row 0 kept, ranks not improved', bad == 0, f'{bad} bad of 300')


def test_pa():
    pred = [[(10, .3), (11, .2), (12, .1), (13, .05)], [(11, .4), (10, .2), (14, .1), (15, .05)]]
    c = bt.pa_candidates(pred, 3)
    # votes: 10: 10+9=19, 11: 9+10=19 (best rank 0 both) -> id order 10, 11; 12: 8 (rank 2), 14: 8 (rank 2) -> 12, 14
    ok = c == [10, 11, 12, 14]
    check('4. pa_candidates: votes, best rank, id; rank <= 2', ok, str(c))


def cost(r):
    return r['demand_reads'] + r['spills']          # a spill (no slot may be evicted) would fail the window live


def test_opt_bound():
    tr = synthetic(windows=50, seed=3, rows_max=2)
    bad, spills = [], 0
    for n in (800, 1600, 3200):
        slots = single_class_slots(n)
        ro = bs.run(tr, slots, BLOB, 'opt')
        o = cost(ro)
        spills += ro['spills']
        for pol, kw in (('cf', {}), ('lru', {}), ('lfu-decay', dict(decay_h=8.0)), ('cf', dict(power=2.0))):
            r = cost(bs.run(tr, slots, BLOB, pol, **kw))
            if o > r:
                bad.append((n, pol, kw, o, r))
    check('5. Belady <= cf, lru, lfu-decay, cf-pow at 800/1600/3200 slots', not bad and spills == 0,
          f'{bad[:3]} spills {spills}')


def test_monotone():
    tr = synthetic(windows=50, seed=4, rows_max=2)
    bad = []
    for pol in ('opt', 'lru', 'cf'):
        prev = None
        for n in (800, 1200, 1600, 2400, 3200):
            r = cost(bs.run(tr, single_class_slots(n), BLOB, pol))
            if prev is not None and r > prev * 1.005:
                bad.append((pol, n, prev, r))
            prev = r
    check('6. more slots never cost reads (opt, lru, cf)', not bad, str(bad))


def brute_force(seq, n_slots):
    """Minimum misses for a key sequence, uniform slots, forced admission, nothing protected."""
    best = [len(seq)]

    def go(i, cache, misses):
        if misses >= best[0]:
            return
        if i == len(seq):
            best[0] = misses
            return
        k = seq[i]
        if k in cache:
            go(i + 1, cache, misses)
            return
        if len(cache) < n_slots:
            go(i + 1, cache | {k}, misses + 1)
            return
        for v in cache:
            go(i + 1, (cache - {v}) | {k}, misses + 1)
    go(0, frozenset(), 0)
    return best[0]


def test_belady_exact():
    rng = random.Random(11)
    bad = 0
    for case in range(40):
        n = rng.randint(2, 3)
        seq = [rng.randrange(6) for _ in range(rng.randint(8, 13))]
        tr = bt.Trace(windows=[bt.Window(index=i, layers=[bt.Layer(layer=0, rows=[[e] + [500 + j for j in range(9)]])])
                               for i, e in enumerate(seq)])
        # one demanded expert per window (tail rank 1 skips ranks 1-9), so nothing is protected at a reservation
        sim = bs.run(tr, single_class_slots(n), BLOB, 'opt', tail_rank=1)['demand_reads']   # rank 0 only
        if sim != brute_force(seq, n):
            bad += 1
    check('7. Belady == exhaustive search on 40 tiny cases', bad == 0, f'{bad} differ')


def test_cpp(tmp):
    cc = shutil.which('g++')
    if cc is None or not (R9_INC / 'strata/core/demand_slots.hpp').exists():
        print('SKIP 8. no g++ or no r9 header')
        return
    exe = tmp / 'bpt_replay'
    subprocess.run([cc, '-std=c++20', '-O2', '-I', str(R9_INC), str(HERE / 'bpt_replay.cpp'), '-o', str(exe)], check=True)
    tr = synthetic(windows=40, seed=9)
    classes = sorted(set(bt.read_layout(REPO / 'ps5/results/q38-iq3s-tune4-2026-11-06/native-experts-source.txt')))
    blob = [classes[l % len(classes)] for l in range(48)]
    rng = random.Random(5)
    slots = [(blob[k // 512], k) for k in sorted(rng.sample(range(48 * 512), 900))] + \
            [(blob[l % 48], -1) for l in range(200)]
    env = dict(os.environ, STRATA_PS5_DECODE_HOT_MIB='768', STRATA_PS5_DEMAND_BESTFIT='1')
    bad = []
    for ra in (0, 4):
        fx = tmp / f'fx{ra}.txt'
        bs.export_fixture(tr, slots, blob, fx, ra_limit=ra)
        import json
        c = json.loads(subprocess.run([str(exe), str(fx)], capture_output=True, text=True, env=env, check=True).stdout)
        p = bs.run(tr, slots, blob, 'cf', ra_limit=ra)
        for k in ('demand_reads', 'ra_reads', 'hits', 'victims_hash'):
            if c[k] != p[k]:
                bad.append((ra, k, c[k], p[k]))
    check('8. Python cf == engine DemandSlots, 7 capacity classes, read-ahead 0 and 4', not bad, str(bad))


def main():
    tmp = Path(tempfile.mkdtemp(prefix='bpt-selftest-'))
    test_roundtrip(tmp)
    test_demand()
    test_ecap()
    test_pa()
    test_opt_bound()
    test_monotone()
    test_belady_exact()
    test_cpp(tmp)
    print(f'{sum(RESULTS)}/{len(RESULTS)} passed')
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == '__main__':
    main()
