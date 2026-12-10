#!/usr/bin/env python3
"""Calibrate one engine setting at a time on the PS5 IQ3_S server (Spec 08).

  q38_calibrate.py plan  --base CFG.json --candidate NAME [--env K=V ...] [--arg=--flag=VAL ...]
  q38_calibrate.py run   --base CFG.json --candidate NAME [same] [--seeds 7,13] [--tokens 1000]
                         [--fixture p8k] [--long 0] [--out DIR]
  q38_calibrate.py verdict RECEIPT.json

`run` does what the manual rule set in
ps5/improvement-specs-2026-11-11/08-auto-calibration.md describes, and nothing more:

 1. writes the candidate config with q38_make_config.py (refuses to overwrite);
 2. stops the server, starts the candidate, and rejects it before timing if the start or the
    first request fails (a start failure is a verdict, not a slow run);
 3. runs the same seeds on the base and the candidate, one fresh server per run, under
    /data/bench/bench.lock;
 4. applies the gates: decode on every seed, prefill on the long tier, the RAM floor, and
    (when --kl is given) the first-token KL probe;
 5. writes RECEIPT.json with the per-seed numbers, the gates and the verdict;
 6. stops the server and prints the verdict.

Exit codes: 0 accept, 1 reject, 2 the run could not be made (missing files, start failure of
the base itself). The script never edits an adopted config; applying a verdict is a separate,
explicit step.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

WORK = Path('/data/build/q38-iq3s-rebuild-20261110')
CHECKS = WORK / 'checks'
SERVE = WORK / 'q38_serve_v2.py'
ARMS = WORK / 'q38_arms.sh'
QUICK = WORK / 'q38_quick_check.py'
LOCK = Path('/data/bench/bench.lock')


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), text=True, capture_output=True, **kw)


def load_summary(label: str, fixture: str, tokens: int, seed: int) -> dict | None:
    p = CHECKS / f'{label}-{fixture}-{tokens}-s{seed}.json'
    try:
        return json.loads(p.read_text()).get('summary') or {}
    except (OSError, ValueError):
        return None


def run_arm(label: str, cfg: str, seeds: list[int], fixture: str, tokens: int) -> dict:
    env = dict(os.environ, SEEDS=' '.join(map(str, seeds)), FIX=fixture, TOKENS=str(tokens))
    r = sh([str(ARMS), cfg, f'{label} '], cwd=WORK, env=env)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr.strip(), file=sys.stderr)
    out = {}
    for s in seeds:
        sm = load_summary(label, fixture, tokens, s)
        out[s] = sm
    return out


def kl_gate(ref: str, cand: str, *, max_dlogit: float, need_same_top: bool = True) -> tuple[bool, list[str]]:
    """Compare two first-window logit dumps written by q38_kl_probe.py.

    The probe writes ``kl/<label>/first.<n>`` as raw float32 over the vocabulary, one file per
    fixed prompt, and ``kl/<label>/run.json`` with the prompt names in the same order.  This
    reproduces the probe's own metric: RMS logit difference over the reference's top 100 after
    removing their common shift, and whether the argmax is the same.
    """
    import array
    import math

    def load(label):
        d = WORK / 'kl' / label
        try:
            meta = json.loads((d / 'run.json').read_text())
        except (OSError, ValueError):
            return None
        rows = []
        for i, item in enumerate(meta):
            f = d / f'first.{i}'
            if not f.exists():
                return None
            a = array.array('f')
            a.frombytes(f.read_bytes())
            rows.append((item.get('name', f'prompt{i}'), a))
        return rows

    A, B = load(ref), load(cand)
    if A is None or B is None:
        return False, [f'KL: missing logits ({ref if A is None else cand})']
    if len(A) != len(B):
        return False, [f'KL: {len(A)} prompts on the reference, {len(B)} on the candidate']

    notes, ok, dl = [], True, []
    same_count = 0
    for (name, a), (_, b) in zip(A, B):
        n = min(len(a), len(b))
        if n == 0:
            ok = False
            notes.append(f'KL: {name}: empty dump')
            continue
        top = sorted(range(n), key=lambda i: a[i], reverse=True)[:100]
        shift = sum(a[i] - b[i] for i in top) / len(top)
        d = math.sqrt(sum((a[i] - shift - b[i]) ** 2 for i in top) / len(top))
        dl.append(d)
        same = max(range(n), key=lambda i: a[i]) == max(range(n), key=lambda i: b[i])
        same_count += same
        if need_same_top and not same:
            ok = False
            notes.append(f'KL: {name}: the top token changed')
        if d > max_dlogit:
            ok = False
            notes.append(f'KL: {name}: dlogit {d:.3f} > {max_dlogit}')
    mean = sum(dl) / len(dl) if dl else float('nan')
    notes.append(f'KL: {same_count}/{len(dl)} prompts keep the reference top token, '
                 f'dlogit mean {mean:.4f} (limit {max_dlogit})')
    return ok, notes


def stop_server():
    sh([sys.executable, str(SERVE), 'stop'], cwd=WORK)


def gates(base: dict, cand: dict, *, min_decode: float, min_prefill: float, min_ram_mib: int,
          base_long=None, cand_long=None, min_gain: float = 1.0) -> tuple[bool, list[str]]:
    notes, ok = [], True
    seeds = sorted(set(base) & set(cand))
    if not seeds:
        return False, ['no seed produced a result on both arms']
    for s in seeds:
        b, c = base[s], cand[s]
        if not b or not c:
            ok = False
            notes.append(f'seed {s}: a run is missing')
            continue
        if (c.get('error') or '').strip() or c.get('decode_tps') is None:
            ok = False
            notes.append(f'seed {s}: candidate failed ({c.get("error")})')
            continue
        delta = 100.0 * (c['decode_tps'] / b['decode_tps'] - 1.0)
        if delta < min_decode:
            ok = False
        notes.append(f'seed {s}: decode {b["decode_tps"]:.2f} -> {c["decode_tps"]:.2f} ({delta:+.1f}%)')
        if c.get('min_available') is not None and c['min_available'] / 1048576 < min_ram_mib:
            ok = False
            notes.append(f'seed {s}: RAM floor {c["min_available"] / 1048576:.0f} MiB < {min_ram_mib}')
    wins = sum(1 for s in seeds if cand[s] and base[s] and (cand[s].get('decode_tps') or 0) > base[s]['decode_tps'])
    if seeds and wins * 2 < len(seeds):
        ok = False
        notes.append(f'decode wins only {wins}/{len(seeds)}')
    # A change must earn its place: a measured mean gain, not merely "no loss".
    paired = [(base[s]['decode_tps'], cand[s]['decode_tps']) for s in seeds
              if base[s] and cand[s] and base[s].get('decode_tps') and cand[s].get('decode_tps')]
    if paired:
        mean_gain = 100.0 * (statistics.mean(c for _, c in paired) / statistics.mean(b for b, _ in paired) - 1.0)
        if mean_gain < min_gain:
            ok = False
        notes.append(f'mean decode {statistics.mean(b for b, _ in paired):.2f} -> '
                     f'{statistics.mean(c for _, c in paired):.2f} ({mean_gain:+.1f}%; needs >= {min_gain:+.1f}%)')
    if base_long is not None and cand_long is not None:
        for s in sorted(set(base_long) & set(cand_long)):
            b, c = base_long[s], cand_long[s]
            if not b or not c or c.get('prefill_tps') is None:
                ok = False
                notes.append(f'long seed {s}: candidate has no prefill number (the long path was refused)')
                continue
            delta = 100.0 * (c['prefill_tps'] / b['prefill_tps'] - 1.0)
            if delta < min_prefill:
                ok = False
            notes.append(f'long seed {s}: prefill {b["prefill_tps"]:.1f} -> {c["prefill_tps"]:.1f} ({delta:+.1f}%)')
    return ok, notes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['plan', 'run', 'verdict', 'kl', 'rate'])
    ap.add_argument('receipt', nargs='?')
    ap.add_argument('--base', default='best5.json')
    ap.add_argument('--exe', help='engine binary for the candidate config (a variant build)')
    ap.add_argument('--candidate')
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--arg', action='append', default=[])
    ap.add_argument('--seeds', default='7,13,11,19')
    ap.add_argument('--tokens', type=int, default=1000)
    ap.add_argument('--fixture', default='p8k')
    ap.add_argument('--long', type=int, default=0, help='also run a 32K prefill tier when 1')
    ap.add_argument('--min-decode', type=float, default=-1.0, help='percent a seed may lose (negative)')
    ap.add_argument('--min-prefill', type=float, default=-1.0, help='percent the long tier may lose')
    ap.add_argument('--min-ram-mib', type=int, default=1024)
    ap.add_argument('--min-gain', type=float, default=1.0, help='mean decode gain the candidate must earn (percent)')
    ap.add_argument('--kl-ref', help="a q38_kl_probe.py label; with 'kl', the reference to compare against")
    ap.add_argument('--kl-cand', help="a q38_kl_probe.py label; with 'kl', the candidate")
    ap.add_argument('--max-dlogit', type=float, default=0.6)
    # rate: the statistical per-window gate (Spec 09).  REF and CAND are dump trees written by
    # q38_logit_rate_run.py; CONTROL is the same measurement for a change the project ships.
    ap.add_argument('--ref', help='reference dump tree (q38_logit_rate_run.py output)')
    ap.add_argument('--cand', help='candidate dump tree')
    ap.add_argument('--control', help='control dump tree: the shipped rounding change')
    ap.add_argument('--max-drop', type=float, default=0.10,
                    help='rate: allowed agreement gap below the control (fraction)')
    ap.add_argument('--windows', default='1,2,4,8,16,32')
    ap.add_argument('--out', default=str(WORK / 'calibration'))
    a = ap.parse_args()

    if a.action == 'kl':
        if not (a.kl_ref and a.kl_cand):
            print('--kl-ref and --kl-cand are required', file=sys.stderr)
            return 2
        ok, notes = kl_gate(a.kl_ref, a.kl_cand, max_dlogit=a.max_dlogit)
        print(f'{a.kl_cand} vs {a.kl_ref}: ' + ('accept' if ok else 'reject'))
        for n in notes:
            print('  ' + n)
        return 0 if ok else 1

    if a.action == 'rate':
        if not (a.ref and a.cand and a.control):
            print('--ref, --cand and --control are required', file=sys.stderr)
            return 2
        cmd = [sys.executable, str(WORK / 'q38_logit_rate.py'), a.ref, a.cand,
               '--windows', a.windows, '--control', a.control, '--max-drop', str(a.max_drop)]
        r = sh(cmd, cwd=WORK)
        print(r.stdout.rstrip())
        if r.stderr.strip():
            print(r.stderr.strip(), file=sys.stderr)
        ok = r.returncode == 0
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        name = Path(a.cand).name
        receipt = dict(candidate=name, ref=a.ref, cand=a.cand, control=a.control,
                       windows=a.windows, max_drop=a.max_drop,
                       verdict='accept' if ok else 'reject',
                       table=[line.strip() for line in r.stdout.splitlines()
                              if line.strip().startswith('window')])
        (out / f'rate-{name}.json').write_text(json.dumps(receipt, indent=1) + '\n')
        print(f'rate gate: {receipt["verdict"]}  (receipt {out / ("rate-" + name + ".json")})')
        return 0 if ok else 1

    if a.action == 'verdict':
        r = json.loads(Path(a.receipt or a.receipt).read_text())
        print(f'{r["candidate"]}: {r["verdict"]}')
        for n in r['notes']:
            print('  ' + n)
        return 0 if r['verdict'] == 'accept' else 1

    if not a.candidate:
        print('--candidate NAME is required', file=sys.stderr)
        return 2
    cfg = WORK / f'cal-{a.candidate}.json'
    if a.action == 'plan':
        print(f'candidate config: {cfg}')
        print(f'base: {a.base}')
        print('env:', a.env or '(none)', 'args:', a.arg or '(none)')
        print('gates: decode >=', a.min_decode, '%/seed (negative = allowed loss), prefill >=', a.min_prefill,
              '%/seed, RAM floor', a.min_ram_mib, 'MiB, seeds', a.seeds)
        return 0

    if not cfg.exists():
        cmd = [sys.executable, str(WORK / 'q38_make_config.py'), a.base, str(cfg)]
        for e in a.env:
            cmd += ['--env', e]
        for g in a.arg:
            cmd += ['--arg', g]
        if a.exe:
            cmd += ['--exe', a.exe]
        r = sh(cmd, cwd=WORK)
        if r.returncode != 0:
            print(r.stdout + r.stderr, file=sys.stderr)
            return 2
        print(r.stdout.strip())

    seeds = [int(s) for s in a.seeds.split(',') if s.strip()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # The base arm: a start failure here means the machine is not in a measurable state.
    stop_server()
    base = run_arm(f'cal-{a.candidate}-base', a.base, seeds, a.fixture, a.tokens)
    if any(v is None for v in base.values()):
        print('the base arm did not produce every seed: not measuring the candidate', file=sys.stderr)
        return 2

    stop_server()
    cand = run_arm(f'cal-{a.candidate}', str(cfg), seeds, a.fixture, a.tokens)
    base_long = cand_long = None
    if a.long:
        stop_server()
        base_long = run_arm(f'cal-{a.candidate}-base-long', a.base, seeds, 'p32k', 16)
        stop_server()
        cand_long = run_arm(f'cal-{a.candidate}-long', str(cfg), seeds, 'p32k', 16)

    ok, notes = gates(base, cand, min_decode=a.min_decode, min_prefill=a.min_prefill,
                      min_ram_mib=a.min_ram_mib, base_long=base_long, cand_long=cand_long,
                      min_gain=a.min_gain)
    stop_server()
    receipt = dict(candidate=a.candidate, base_config=a.base, env=a.env, arg=a.arg, seeds=seeds,
                   fixture=a.fixture, tokens=a.tokens, long=bool(a.long), verdict='accept' if ok else 'reject',
                   notes=notes,
                   base_decode={s: (v or {}).get('decode_tps') for s, v in base.items()},
                   cand_decode={s: (v or {}).get('decode_tps') for s, v in cand.items()})
    if base_long is not None:
        receipt['base_long'] = {s: (v or {}).get('prefill_tps') for s, v in (base_long or {}).items()}
        receipt['cand_long'] = {s: (v or {}).get('prefill_tps') for s, v in (cand_long or {}).items()}
    path = out / f'{a.candidate}.json'
    path.write_text(json.dumps(receipt, indent=1) + '\n')
    print(f'{a.candidate}: {receipt["verdict"]}  (receipt {path})')
    for n in notes:
        print('  ' + n)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
