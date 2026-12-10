#!/usr/bin/env python3
"""Lockstep comparison of two STRATA_SPEC_TRACE files (round-2 spec 01, 11 Nov 2026): is a change draft-neutral?

  python3 -I -B trace_compare.py REF.trace NEW.trace

Use it when two runs that should give the same drafts (STRATA_PS5_MTP_NOGATE=1 against the switch off, or r12gd with the
switches off against r9) do not end with the same text. On this engine a timing change alone can change the text: the
read-ahead and the cache decide what is cached, and STRATA_ROUTE_TAIL_SKIP depends on it (round-1 00-README section 3;
e.g. k0 and k0-prof, seed 7: 676/855 and 677/859 drafts). That is not a drafter bug. A drafter bug shows as different
DRAFTS (or probabilities, or window sizes) for the same committed history.

For each request pair the windows are walked in order while the committed text so far is the same:
  * same p, same history -> the window size T and the drafts and probabilities that both traces computed must be equal
    (a NOGATE trace holds more drafts after the stopping one: only the drafts both hold are compared);
  * the first window whose committed tokens differ, with equal drafts, is a different TARGET pick: the runs diverged
    for a non-drafter reason from there on, and the comparison of that request stops.
Exit 0: no drafter difference before the first divergence. Exit 1: a drafter difference (a bug, or a non-neutral change).
"""
import sys
from pathlib import Path


def requests(path):
    reqs, cur = [], None
    for line in Path(path).read_text().splitlines():
        if line.startswith('#'):
            cur = []
            reqs.append(cur)
        elif line.startswith('R '):
            parts = line.split('|')
            h = parts[0].split()
            r = dict(p=int(h[1]), T=int(h[2]), a=int(h[3]), sfx=int(h[4]),
                     probs=[float(x) for x in parts[1].split()], drafts=[int(x) for x in parts[2].split()],
                     committed=[int(x) for x in parts[4].split()])
            if cur is None:
                cur = []
                reqs.append(cur)
            cur.append(r)
    return [r for r in reqs if r]


def n_computed(r):
    n = 0
    while n < len(r['probs']) and r['probs'][n] > 0.0:
        n += 1
    return n


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__.strip().splitlines()[0] + '\n\n  python3 -I -B trace_compare.py REF.trace NEW.trace')
    ref, new = requests(sys.argv[1]), requests(sys.argv[2])
    bad = 0
    for i, (ra, rb) in enumerate(zip(ref, new)):
        same = 0
        verdict = f'identical for all {min(len(ra), len(rb))} windows'
        for wa, wb in zip(ra, rb):
            if wa['p'] != wb['p']:
                verdict = f'positions differ at window {same} (p {wa["p"]} vs {wb["p"]}) after equal windows: unexpected'
                bad += 1
                break
            n = min(n_computed(wa), n_computed(wb))
            dp = max((abs(x - y) for x, y in zip(wa['probs'][:n], wb['probs'][:n])), default=0.0)
            if wa['T'] != wb['T'] or wa['drafts'][:n] != wb['drafts'][:n] or dp > 1e-3:
                # The verify's final residual can differ without a different token (a tail-skip decision taken on
                # another cache state), and the drafts follow it: run both arms with STRATA_ROUTE_TAIL_SKIP=0 to rule
                # that out before calling this a drafter bug.
                verdict = (f'DRAFTER DIFFERENCE at window {same} (p {wa["p"]}) after {same} equal windows: T '
                           f'{wa["T"]}/{wb["T"]}, drafts {wa["drafts"][:n]} / {wb["drafts"][:n]}, '
                           f'probs {wa["probs"][:n]} / {wb["probs"][:n]}')
                bad += 1
                break
            if wa['committed'] != wb['committed']:
                verdict = (f'equal drafts for {same + 1} windows; the target picks diverge at p {wa["p"]} '
                           f'({wa["committed"]} vs {wb["committed"]}): not a drafter difference')
                break
            same += 1
        print(f'request {i}: {verdict}')
    if len(ref) != len(new):
        print(f'request counts differ: {len(ref)} vs {len(new)}')
    print('DRAFTER-NEUTRAL' if bad == 0 else 'NOT DRAFTER-NEUTRAL')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
