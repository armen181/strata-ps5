#!/usr/bin/env python3
"""Summarize an arm bracket from q38_quick_check / q38_arms output (round-2 spec 01).

  python3 summarize_bracket.py --control d05off --seeds 7,11,13,19 d05off d05sl d05slng d05all

Reads <checks>/<arm>-p8k-1000-s<seed>.json and .engine.log from the console work dir
(/data/build/q38-iq3s-rebuild-20261110/checks unless --checks DIR). For each arm prints, per seed and as a
mean, the decode t/s, the draft ms per window, the tokens per window and the draft acceptance, then the
difference against the control on every seed (wins counted).

Nothing here decides adoption: the gates (A1-A8) also need the 32K/64K runs, retrieval and quality.
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

DEFAULT_CHECKS = Path('/data/build/q38-iq3s-rebuild-20261110/checks')
TIMING = re.compile(
    r'strata decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = .*?'
    r'\bdraft ([\d.]+)')
ACCEPT = re.compile(r'drafts accepted (\d+) of (\d+) \(([\d.]+)\)')


def read_arm(checks: Path, arm: str, fixture: str, tokens: int, seed: int) -> dict | None:
    base = checks / f'{arm}-{fixture}-{tokens}-s{seed}'
    out = {'arm': arm, 'seed': seed}
    js = base.with_suffix('.json')
    if js.exists():
        try:
            summary = json.loads(js.read_text()).get('summary') or {}
        except (OSError, ValueError):
            summary = {}
        out['decode'] = summary.get('decode_tps')
        out['prefill'] = summary.get('prefill_tps')
        out['mb_per_tok'] = summary.get('decode_mb_per_tok')
        out['min_available'] = summary.get('min_available')
        out['error'] = summary.get('error')
        out['answer'] = (summary.get('answer_sha256') or '')[:12]
    log = base.with_suffix('.engine.log')
    if log.exists():
        text = log.read_text(errors='replace')
        m = ACCEPT.search(text)
        if m:
            out['accepted'], out['offered'] = int(m.group(1)), int(m.group(2))
            out['accept_pct'] = 100.0 * int(m.group(1)) / max(1, int(m.group(2)))
        t = TIMING.search(text)
        if t:
            out['windows'] = int(t.group(1))
            out['tokens_per_window'] = float(t.group(3))
            out['ms_per_window'] = float(t.group(4))
            out['draft_ms'] = float(t.group(5))
    if 'decode' not in out and 'draft_ms' not in out:
        return None
    return out


def fmt(v, spec='.2f', suffix=''):
    return '—' if v is None else format(v, spec) + suffix


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('arms', nargs='+')
    ap.add_argument('--control', required=True)
    ap.add_argument('--seeds', default='7,11,13,19', help='comma-separated seeds (default 7,11,13,19)')
    ap.add_argument('--fixture', default='p8k')
    ap.add_argument('--tokens', type=int, default=1000)
    ap.add_argument('--checks', type=Path, default=DEFAULT_CHECKS)
    a = ap.parse_args()
    a.seeds = [int(x) for x in str(a.seeds).replace(' ', ',').split(',') if x]
    if a.control not in a.arms:
        a.arms = [a.control] + a.arms

    rows = {}
    for arm in a.arms:
        for s in a.seeds:
            r = read_arm(a.checks, arm, a.fixture, a.tokens, s)
            if r:
                rows[(arm, s)] = r
    if not rows:
        print(f'no results under {a.checks} for {a.fixture}/{a.tokens}', file=sys.stderr)
        return 2

    print(f'{a.fixture}, {a.tokens} tokens, seeds {", ".join(map(str, a.seeds))}\n')
    print(f'{"arm":10s} {"seed":>5s} {"decode":>8s} {"draft ms":>9s} {"tok/win":>8s} {"accept":>8s} {"MB/tok":>7s} {"answer":>13s}')
    for arm in a.arms:
        got = [rows[(arm, s)] for s in a.seeds if (arm, s) in rows]
        for r in got:
            print(f'{arm:10s} {r["seed"]:5d} {fmt(r.get("decode")):>8s} {fmt(r.get("draft_ms")):>9s} '
                  f'{fmt(r.get("tokens_per_window")):>8s} {fmt(r.get("accept_pct"), ".1f", "%"):>8s} '
                  f'{fmt(r.get("mb_per_tok"), ".1f"):>7s} {r.get("answer", ""):>13s}')
        if len(got) > 1:
            def mean(key):
                vals = [r[key] for r in got if r.get(key) is not None]
                return statistics.mean(vals) if vals else None
            print(f'{"":10s} {"mean":>5s} {fmt(mean("decode")):>8s} {fmt(mean("draft_ms")):>9s} '
                  f'{fmt(mean("tokens_per_window")):>8s} {fmt(mean("accept_pct"), ".1f", "%"):>8s} '
                  f'{fmt(mean("mb_per_tok"), ".1f"):>7s}')
        print()

    ctrl = rows.get((a.control, a.seeds[0]))
    if ctrl is not None:
        print(f'against {a.control} (per seed; "win" counts decode t/s):')
        for arm in a.arms:
            if arm == a.control:
                continue
            pairs = [(rows.get((a.control, s)), rows.get((arm, s))) for s in a.seeds]
            pairs = [(c, t) for c, t in pairs if c and t and c.get('decode') and t.get('decode')]
            if not pairs:
                print(f'  {arm}: no paired seeds')
                continue
            gains = [100.0 * (t['decode'] / c['decode'] - 1.0) for c, t in pairs]
            ddraft = [t['draft_ms'] - c['draft_ms'] for c, t in pairs if c.get('draft_ms') and t.get('draft_ms')]
            dacc = [t['accept_pct'] - c['accept_pct'] for c, t in pairs if c.get('accept_pct') and t.get('accept_pct')]
            wins = sum(t['decode'] > c['decode'] for c, t in pairs)
            print(f'  {arm}: decode {statistics.mean(gains):+.2f}% (mean), wins {wins}/{len(pairs)}; '
                  f'draft {statistics.mean(ddraft):+.2f} ms' if ddraft else
                  f'  {arm}: decode {statistics.mean(gains):+.2f}% (mean), wins {wins}/{len(pairs)}',
                  end='')
            if dacc:
                print(f'; acceptance {statistics.mean(dacc):+.2f} points')
            else:
                print()
    return 0


if __name__ == '__main__':
    sys.exit(main())
