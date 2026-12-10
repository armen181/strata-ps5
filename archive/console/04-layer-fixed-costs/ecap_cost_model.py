#!/usr/bin/env python3
"""Cost model of the engine's serial entry-cap kernel (ecap_redirect), round 2 spec 04 section 2.2.

Counts the dependent memory operations thread 0 performs per call (selection reads w[j], ranks read ids[j], the fold
reads the private ranks[] array) and the integer divisions (j % k, (fold + attempt) % count), on softmax-like
windows with ECAP 16 and the rank fold, then prices them at a few load latencies (cycles at 2004 MHz) plus ~30
cycles per division. Read-only, no GPU.  python3 -I ecap_cost_model.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecap_equivalence import window  # noqa: E402

rng = random.Random(7)
K, cap = 10, 16
for T in (2, 3, 4, 5):
    n = T * K
    sel_it, rank_it = (cap - K) * (n - K), cap * n
    att = []
    for _ in range(2000):
        ids, w = window(rng, T, mode=2)
        verdict = [-1] * n
        kept = ids[:K]
        for _s in range(cap - K):
            best = -1
            for j in range(K, n):
                if verdict[j] == -1 and (best < 0 or w[j] > w[best]):
                    best = j
            verdict[best] = -2
            kept.append(ids[best])
        ranks = [min([j % K for j in range(n) if (j < K or verdict[j] == -2) and ids[j] == e] or [99]) for e in kept]
        fold = tot = 0
        for j in range(K, n):
            if verdict[j] != -1:
                continue
            target = fold % cap
            for a in range(cap):
                tot += 1
                c = (fold + a) % cap
                if ranks[c] <= j % K:
                    target = c
                    break
            verdict[j] = target
            fold = target + 1
        att.append(tot)
    fa = sum(att) / len(att)
    loads, divs = sel_it + rank_it + fa, rank_it + 2 * fa
    cost = ', '.join(f'{(loads * lat + divs * 30) / 2004.0:.0f} us at {lat}' for lat in (120, 250, 400))
    print(f'T={T} n={n}: selection {sel_it}, ranks {rank_it}, fold attempts {fa:.0f} -> {loads:.0f} dependent loads, '
          f'{divs:.0f} divisions; {cost} cycles a load')
