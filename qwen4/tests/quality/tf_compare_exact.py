#!/usr/bin/env python3
"""tf_compare_exact.py LP_A LP_B: two STRATA_LOGPOS logs of the same requests in the same order (teacher forcing).  Per row:
the target's log-probability (9 decimals), the top token and its log-probability, the end-of-turn log-probability, the top 64
`id:logprob` (6 decimals) and, when both logs have it, the hash of all 248,320 logits.  Prints how many rows agree exactly on
each, the largest differences, the mean NLL of the text (A and B) and the KL(A || B) over A's top 64."""
import math
import sys


def load(path):
    rows = []
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if len(f) < 8:
            continue
        h = f[-1][2:] if f[-1].startswith("h:") else None
        topk = [x for x in f[8:] if not x.startswith("h:")]
        rows.append((int(f[0]), int(f[1]), f[2], int(f[3]), f[4], f[6], topk, h))
    return rows


def segs(rows):   # a request starts where the position falls back
    out, cur, last = [], [], -1
    for r in rows:
        if r[0] <= last and cur:
            out.append(cur); cur = []
        cur.append(r); last = r[0]
    if cur:
        out.append(cur)
    return out


def main():
    A, B = load(sys.argv[1]), load(sys.argv[2])
    n = min(len(A), len(B))
    if len(A) != len(B):
        print(f"WARNING: row counts differ: {len(A)} vs {len(B)}")
    same_pos = same_lp = same_top = same_topk = same_extra = 0
    hash_n = hash_same = 0
    dmax_lp = 0.0
    nll_a = nll_b = 0.0
    kl = 0.0
    first_diff = None
    for i in range(n):
        a, b = A[i], B[i]
        same_pos += (a[0], a[1]) == (b[0], b[1])
        same_lp += a[2] == b[2]
        same_top += (a[3], a[4]) == (b[3], b[4])
        same_extra += a[5] == b[5]
        same_topk += a[6] == b[6]
        if a[7] is not None and b[7] is not None:
            hash_n += 1
            hash_same += a[7] == b[7]
        la, lb = float(a[2]), float(b[2])
        nll_a -= la; nll_b -= lb
        dmax_lp = max(dmax_lp, abs(la - lb))
        pa = {int(x.split(":")[0]): float(x.split(":")[1]) for x in a[6]}
        pb = {int(x.split(":")[0]): float(x.split(":")[1]) for x in b[6]}
        floor = min(pb.values()) if pb else -30.0
        for t, lpa in pa.items():
            kl += math.exp(lpa) * (lpa - pb.get(t, floor))
        if first_diff is None and (a[2] != b[2] or a[6] != b[6] or (a[7] and b[7] and a[7] != b[7])):
            first_diff = (i, a[0], a[2], b[2])
    print(f"rows compared            {n}  (requests: {len(segs(A))} / {len(segs(B))})")
    print(f"same position + target   {same_pos}/{n}")
    print(f"target log-prob exact    {same_lp}/{n}   (largest |difference| {dmax_lp:.3e})")
    print(f"top token + log-prob     {same_top}/{n}")
    print(f"end-of-turn log-prob     {same_extra}/{n}")
    print(f"top-64 list exact        {same_topk}/{n}")
    print(f"all-logit hash equal     {hash_same}/{hash_n}" + ("" if hash_n else "  (not in both logs)"))
    print(f"mean NLL                 A {nll_a / max(n, 1):.6f}  B {nll_b / max(n, 1):.6f}  (difference {(nll_b - nll_a) / max(n, 1):+.3e})")
    print(f"KL(A||B) over top-64     {kl / max(n, 1):.3e} per token")
    print("first difference         " + ("none" if first_diff is None else f"row {first_diff[0]} pos {first_diff[1]}: {first_diff[2]} vs {first_diff[3]}"))
    for k, (sa, sb) in enumerate(zip(segs(A), segs(B))):
        m = min(len(sa), len(sb))
        eq = sum(sa[j][2] == sb[j][2] and sa[j][6] == sb[j][6] for j in range(m))
        print(f"  request {k + 1}: {m} rows, {eq} identical")


if __name__ == "__main__":
    main()
