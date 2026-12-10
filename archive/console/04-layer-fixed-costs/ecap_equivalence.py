#!/usr/bin/env python3
"""ECAP: the serial kernel of q38-iq3s-tune5-ecap-rank.hip against the parallel form of ps5_lf.hip.

Round 2, spec 04 (11 Nov 2026). Pure Python, no GPU. It checks that the parallel reformulation used by
ps5lf::ecap_fast / ps5lf::router_tail gives the same (ids, w) as the engine's ecap_redirect kernel on
random windows with duplicates, ties and zero weights, for T = 2..8, caps 11..79 and both rank_fold
settings.  Run:  python3 -I ecap_equivalence.py [cases]

serial()   = a line-by-line transcription of ecap_redirect (thread 0 does everything).
parallel() = the formulation of the new kernel:
  1. every extra entry j (k <= j < n) gets its rank in the order (w descending, j ascending);
     selected iff rank < cap - k; kept[k + rank] = ids[j];
  2. ranks[q] for each kept q as in the serial kernel (independent per q);
  3. the fold is serial over j, but each step finds the first good attempt with a "ballot":
     all attempts are tested at once and the smallest successful attempt wins.
"""
import random
import sys


def serial(ids, w, n, k, cap, rank_fold):
    ids = list(ids)
    w = list(w)
    if n <= k or cap <= k or cap >= n:
        return ids, w
    kept = []
    verdict = [-1] * n
    for i in range(k):
        kept.append(ids[i])
    for _s in range(cap - k):
        best = -1
        for j in range(k, n):
            if verdict[j] == -1 and (best < 0 or w[j] > w[best]):
                best = j
        if best < 0:
            break
        verdict[best] = -2
        kept.append(ids[best])
    count = len(kept)
    ranks = []
    for q in range(count):
        r = 99
        for j in range(n):
            if (j < k or verdict[j] == -2) and ids[j] == kept[q]:
                r = min(r, j % k)
        ranks.append(r)
    fold = 0
    for j in range(k, n):
        if verdict[j] != -1:
            continue
        target = fold % count
        if rank_fold:
            for attempt in range(count):
                cand = (fold + attempt) % count
                if ranks[cand] <= j % k:
                    target = cand
                    break
        verdict[j] = target
        fold = target + 1
    for i in range(n):
        if verdict[i] >= 0:
            ids[i] = kept[verdict[i]]
            w[i] = 0.0
    return ids, w


def parallel(ids, w, n, k, cap, rank_fold):
    ids = list(ids)
    w = list(w)
    if n <= k or cap <= k or cap >= n:
        return ids, w
    extra = cap - k
    kept = [None] * cap
    verdict = [-1] * n
    for i in range(k):
        kept[i] = ids[i]
    # step 1: one thread per extra entry, no dependence between threads
    for j in range(k, n):
        r = 0
        for i in range(k, n):
            if w[i] > w[j] or (w[i] == w[j] and i < j):
                r += 1
        if r < extra:
            verdict[j] = -2
            kept[k + r] = ids[j]
    count = cap
    # step 2: one thread per kept slot
    ranks = []
    for q in range(count):
        r = 99
        for j in range(n):
            if (j < k or verdict[j] == -2) and ids[j] == kept[q]:
                r = min(r, j % k)
        ranks.append(r)
    # step 3: serial over j; the attempts of one j tested together (a wave ballot), first success wins
    fold = 0
    for j in range(k, n):
        if verdict[j] != -1:
            continue
        f = fold if fold < count else fold - count          # fold % count, fold in [0, count]
        target = f
        if rank_fold:
            ok = []
            for a in range(count):                          # lane a of the wave
                cand = f + a
                cand = cand - count if cand >= count else cand
                ok.append(ranks[cand] <= j % k)
            if any(ok):
                a = ok.index(True)                          # ffs(ballot)
                cand = f + a
                target = cand - count if cand >= count else cand
        verdict[j] = target
        fold = target + 1
    for i in range(n):
        if verdict[i] >= 0:
            ids[i] = kept[verdict[i]]
            w[i] = 0.0
    return ids, w


def window(rng, T, K=10, mode=0):
    ids, w = [], []
    for _t in range(T):
        pool = list(range(512))
        rng.shuffle(pool)
        ids.extend(pool[:K])
        if mode == 0:
            w.extend(float(rng.randrange(17)) / 32.0 for _ in range(K))       # ties and zeros (the engine probe)
        elif mode == 1:
            w.extend(rng.random() for _ in range(K))
        else:
            v = sorted((rng.random() for _ in range(K)), reverse=True)
            s = sum(v)
            w.extend(x / s for x in v)                                       # softmax-like, descending by rank
    if mode != 1 and rng.random() < 0.34:
        for i in range(K, T * K):                                             # every row routes like row 0
            ids[i] = ids[i % K]
    if rng.random() < 0.2:                                                    # a few shared experts across rows
        for i in range(K, T * K):
            if rng.random() < 0.5:
                ids[i] = ids[rng.randrange(K)]
    return ids, w


def main():
    cases = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    rng = random.Random(3545512)
    bad = 0
    done = 0
    for c in range(cases):
        T = rng.choice([2, 3, 4, 5, 6, 7, 8])
        n = T * 10
        cap = rng.choice([11, 12, 16, 16, 16, 20, 24, 40, n - 1, n, n + 5])
        rank_fold = rng.random() < 0.7
        ids, w = window(rng, T, mode=c % 3)
        a = serial(ids, w, n, 10, cap, rank_fold)
        b = parallel(ids, w, n, 10, cap, rank_fold)
        done += 1
        if a != b:
            bad += 1
            if bad <= 5:
                print('MISMATCH', T, cap, rank_fold, ids, w, a, b)
    print(f'{done} windows, {bad} mismatches (T 2..8, caps 11..n+5, rank_fold on/off, ties, zeros, duplicates)')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
