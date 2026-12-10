#!/usr/bin/env python3
"""Offline analysis of STRATA_SPEC_TRACE files (round-2 spec 01, 11 Nov 2026). No GPU, no server.

  python3 -I draft_trace_analysis.py TRACE [TRACE ...] [--spec-min-p 0.5] [--cap 4]
          [--shortlist FILE ...] [--prompt-ids FILE] [--think-end ID] [--write-shortlist OUT --base FILE]

A serve trace line (generate.cpp, r9 line ~18895) is
  R p T a sfx ms k match | p0 .. p6 | d0 .. d6 | lookup draft (k ids) | committed tokens outv[0..a]
for the window at sequence position p: T rows (the MTP rows plus --lookup-chain rows), a accepted, sfx 1 when the window
came from the suffix drafter, ms the round time (verify + commit + the next draft), p_j / d_j the MTP drafts the window
was built from (zeros past the drafts the chain computed). '# request ...' starts a request.

What it prints:
  1. windows, the MTP window size T_mtp, drafts computed per window (= draft passes), acceptance by depth;
  2. P(draft j correct | its probability), for every COMPUTED draft, also those the window did not hold. "Correct" is
     judged against the committed text: the target's pick at a position is the token the text holds there (S: exact
     while the text is a function of the seed alone; ECAP / tail skip make it approximate);
  3. window rules simulated on the same drafts (per-depth thresholds, a product threshold, "keep the stopping draft"),
     priced with ms = c0 + c1 * T fitted on the trace. A rule that needs a draft the chain did not compute counts it
     as rejected (a lower bound; run with STRATA_PS5_MTP_NOGATE=1 so that every chain computes all of its drafts);
  4. for each --shortlist: the share of committed tokens outside it, with and without the context (the prompt ids
     from --prompt-ids and every token committed earlier), and the accepted drafts it would lose (a lower bound on
     the acceptance cost: it ignores the shift of the coupled draw when a token outside the list had mass).
"""
from __future__ import annotations

import argparse
import array
import itertools
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def parse(paths):
    reqs = []
    for path in paths:
        cur = None
        for line in Path(path).read_text().splitlines():
            if line.startswith('#'):
                cur = []
                reqs.append(cur)
                continue
            if not line.startswith('R '):
                continue
            parts = line.split('|')
            if len(parts) < 5:
                continue
            head = parts[0].split()
            p, T, a, sfx, ms, k, match = int(head[1]), int(head[2]), int(head[3]), int(head[4]), float(head[5]), int(head[6]), int(head[7])
            probs = [float(x) for x in parts[1].split()]
            drafts = [int(x) for x in parts[2].split()]
            committed = [int(x) for x in parts[4].split()]
            if cur is None:
                cur = []
                reqs.append(cur)
            cur.append(dict(p=p, T=T, a=a, sfx=sfx, ms=ms, probs=probs, drafts=drafts, committed=committed))
    return reqs


def stream_of(rounds):
    s = {}
    for r in rounds:
        for i, t in enumerate(r['committed']):
            s[r['p'] + 1 + i] = t
    return s


def n_computed(r):
    n = 0
    while n < len(r['probs']) and r['probs'][n] > 0.0:
        n += 1
    return n


def correct_prefix(r, s, n):
    """How many of the first n drafts match the committed text (None where the text is unknown)."""
    c = 0
    for j in range(n):
        t = s.get(r['p'] + 1 + j)
        if t is None or t != r['drafts'][j]:
            break
        c += 1
    return c


def t_rule_threshold(probs, n, taus, cap):
    T = 1
    while T < cap and T - 1 < len(taus) and (T - 1) < len(probs) and probs[T - 1] >= taus[T - 1]:
        T += 1
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('traces', nargs='+')
    ap.add_argument('--spec-min-p', type=float, default=0.5)
    ap.add_argument('--cap', type=int, default=4, help='the MTP window cap S_mtp (best6: 4)')
    ap.add_argument('--shortlist', nargs='*', default=[])
    ap.add_argument('--prompt-ids', help='JSON list or whitespace-separated ints: the prompt tokens of the traced request')
    ap.add_argument('--think-end', type=int, help='the </think> token id: splits the stats into thinking and answer')
    ap.add_argument('--write-shortlist', help='write --base plus every committed token id of the traces (int32 ids)')
    ap.add_argument('--base', help='the shortlist file --write-shortlist extends')
    a = ap.parse_args()

    reqs = [r for r in parse(a.traces) if r]
    rounds = []
    for rq in reqs:
        s = stream_of(rq)
        first = True
        for r in rq:
            r['stream'] = s
            r['first'] = first
            first = False
            rounds.append(r)
    mtp = [r for r in rounds if not r['sfx'] and not r['first'] and n_computed(r) > 0]
    print(f'{len(reqs)} request(s), {len(rounds)} windows, {len(mtp)} MTP windows (no suffix window, not the first)')
    if not mtp:
        return

    # ---- 1. sizes, passes, acceptance by depth
    tm = Counter()
    ncomp = Counter()
    tested, ok = Counter(), Counter()
    for r in mtp:
        n = n_computed(r)
        ncomp[n] += 1
        T_mtp = t_rule_threshold(r['probs'], n, [a.spec_min_p] * 8, a.cap)
        tm[T_mtp] += 1
        acc = min(r['a'], T_mtp - 1)
        for d in range(T_mtp - 1):
            if d <= acc:
                tested[d] += 1
                ok[d] += d < acc
    W = len(mtp)
    print('\n1. MTP window size T_mtp (rule p_j >= %.2f, cap %d):' % (a.spec_min_p, a.cap),
          ', '.join(f'T={t}: {c / W:.3f}' for t, c in sorted(tm.items())))
    print('   drafts computed per window (= draft passes):', ', '.join(f'{n}: {c / W:.3f}' for n, c in sorted(ncomp.items())),
          f'| mean {sum(n * c for n, c in ncomp.items()) / W:.3f}')
    print('   E[T_mtp - 1] = %.3f drafts in the window' % (sum((t - 1) * c for t, c in tm.items()) / W))
    print('   acceptance by depth (accepted/tested):', '  '.join(f'd{d} {ok[d]}/{tested[d]} = {ok[d] / max(1, tested[d]):.3f}'
                                                        for d in sorted(tested)))
    gated = any(n_computed(r) < a.cap - 1 for r in mtp)
    if gated:
        print('   note: some chains stopped early (the host gate): rules that extend them are lower bounds; '
              'trace a STRATA_PS5_MTP_NOGATE=1 run for the full table')

    # ---- 2. correctness of every computed draft by depth and probability
    buckets = [0.0, 0.3, 0.5, 0.7, 0.9, 1.01]
    tab = defaultdict(lambda: [0, 0])
    stop_ok = [0, 0]
    for r in mtp:
        n = n_computed(r)
        c = correct_prefix(r, r['stream'], n)
        for j in range(n):
            if j > c:
                break   # draft j is judged only when every earlier draft was right
            b = next(i for i in range(len(buckets) - 1) if buckets[i] <= r['probs'][j] < buckets[i + 1])
            tab[(j, b)][0] += 1
            tab[(j, b)][1] += j < c
        T_mtp = t_rule_threshold(r['probs'], n, [a.spec_min_p] * 8, a.cap)
        if n >= T_mtp and T_mtp - 1 < n and c >= T_mtp - 1:   # the stopping draft was computed and reachable
            stop_ok[0] += 1
            stop_ok[1] += c >= T_mtp
    print('\n2. P(draft j correct | probability bucket), drafts reached (all earlier drafts right):')
    for j in range(a.cap - 1):
        cells = []
        for b in range(len(buckets) - 1):
            t, k = tab[(j, b)]
            if t:
                cells.append(f'[{buckets[b]:.1f},{min(1.0, buckets[b + 1]):.1f}) {k}/{t}={k / t:.2f}')
        print(f'   d{j}: ' + '  '.join(cells))
    if stop_ok[0]:
        print(f'   the stopping draft (computed, below the gate, outside the window) was right {stop_ok[1]}/{stop_ok[0]} '
              f'= {stop_ok[1] / stop_ok[0]:.2f} of the times it was reached')

    # ---- 3. window rules on the same drafts, priced by a linear window-cost fit
    xs = [r['T'] for r in rounds if not r['first']]
    ys = [r['ms'] for r in rounds if not r['first']]
    if len(set(xs)) >= 2:
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        c1 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        c0 = my - c1 * mx
    else:
        c0, c1 = statistics.fmean(ys), 0.0
    print(f'\n3. window cost fit: ms = {c0:.2f} + {c1:.2f} * T (all windows; the slope prices a row)')

    def score(rule):
        tok = ms = 0.0
        unknown = 0
        for r in mtp:
            n = n_computed(r)
            T = rule(r, n)
            if T - 1 > n:
                unknown += 1
            c = correct_prefix(r, r['stream'], min(T - 1, n))
            tok += 1 + c
            ms += c0 + c1 * T
        return tok / len(mtp), ms / len(mtp), tok / ms, unknown
    base = score(lambda r, n: t_rule_threshold(r['probs'], n, [a.spec_min_p] * 8, a.cap))
    rules = []
    grid = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    for taus in itertools.product(grid, repeat=max(1, a.cap - 1)):
        rules.append((f'tau {"/".join(f"{t:.1f}" for t in taus)}',
                      lambda r, n, taus=taus: t_rule_threshold(r['probs'], n, list(taus), a.cap)))
    for th in (0.2, 0.3, 0.4, 0.5, 0.6):
        def prod_rule(r, n, th=th):
            T, c = 1, 1.0
            while T < a.cap and T - 1 < n and (c := c * r['probs'][T - 1]) >= th:
                T += 1
            return T
        rules.append((f'product >= {th:.1f}', prod_rule))
    def keep_stop(r, n):   # also verify the first draft below the gate (index T - 1), when the chain computed it
        T = t_rule_threshold(r['probs'], n, [a.spec_min_p] * 8, a.cap)
        return min(a.cap, T + 1) if T - 1 < n else T
    rules.append(('keep the stopping draft', keep_stop))
    scored = sorted(((score(f), name) for name, f in rules), key=lambda x: -x[0][2])
    print(f'   today (p >= {a.spec_min_p}): {base[0]:.3f} tokens/window, {base[1]:.1f} ms, {base[2] * 1000:.2f} tokens/s')
    for (tw, ms, tpms, unk), name in scored[:8]:
        print(f'   {name:28s} {tw:.3f} tokens/window, {ms:.1f} ms, {tpms * 1000:.2f} tokens/s '
              f'({100 * (tpms / base[2] - 1):+.1f}%){"  [" + str(unk) + " windows need uncomputed drafts]" if unk else ""}')

    # ---- 4. shortlists
    prompt = []
    if a.prompt_ids:
        txt = Path(a.prompt_ids).read_text()
        prompt = json.loads(txt) if txt.lstrip().startswith('[') else [int(x) for x in txt.split()]
    stream_tokens = []
    for rq in reqs:
        s = rq[0]['stream']
        stream_tokens.append([s[k] for k in sorted(s)])
    for path in a.shortlist:
        S = set(array.array('i', Path(path).read_bytes()))
        out = tot = out_ctx = 0
        for toks in stream_tokens:
            seen = set(prompt)
            for t in toks:
                tot += 1
                out += t not in S
                out_ctx += t not in S and t not in seen
                seen.add(t)
        lost = lost_ctx = offered = 0
        for r in mtp:
            n = n_computed(r)
            T = t_rule_threshold(r['probs'], n, [a.spec_min_p] * 8, a.cap)
            c = correct_prefix(r, r['stream'], T - 1)
            offered += T - 1
            ctx = set(prompt) | {v for k, v in r['stream'].items() if k <= r['p']}
            kS = next((j for j in range(c) if r['drafts'][j] not in S), c)
            kC = next((j for j in range(c) if r['drafts'][j] not in S and r['drafts'][j] not in ctx), c)
            lost += c - kS
            lost_ctx += c - kC
        print(f'\n4. shortlist {path}: {len(S)} ids; committed tokens outside it {out}/{tot} = {out / max(1, tot):.4f}, '
              f'outside it and the context {out_ctx / max(1, tot):.4f}')
        print(f'   accepted drafts lost at least: {lost / len(mtp):.3f} per window ({100 * lost / max(1, offered):.2f} '
              f'points of acceptance); with the context slots {lost_ctx / len(mtp):.3f} ({100 * lost_ctx / max(1, offered):.2f} points)')

    if a.write_shortlist:
        ids = set(array.array('i', Path(a.base).read_bytes())) if a.base else set()
        for toks in stream_tokens:
            ids.update(toks)
        Path(a.write_shortlist).write_bytes(array.array('i', sorted(ids)).tobytes())
        print(f'\nwrote {a.write_shortlist}: {len(ids)} ids')


if __name__ == '__main__':
    main()
