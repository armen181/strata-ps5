#!/usr/bin/env python3
"""T1 decomposition of the long-context decode gap (round-2 spec 05).

  python3 t1_report.py checks/LABEL_8K checks/LABEL_64K [checks/LABEL_32K ...]

Each argument is a q38_quick_check / q38_long_check result path without extension (LABEL.json and LABEL.engine.log
are read). Prints, per run: decode t/s, reasoning tokens and t/s, code t/s, tokens/window, ms/window, the host split
(GPU-reach wait, per-layer plan, draft), the QSA stages (scores+topk, kv-resolve, attention, waitB of the QSA layers),
the GDN waitB, MB/token, the KV-streaming hit rate, min MemAvailable and the memory-pressure stall during decode;
then the difference of every later run against the first. Read the result with section 3.4 of the spec.
"""
import json
import re
import sys
from pathlib import Path


def stall_during_decode(res):
    samples = res.get('samples') or []
    with_stall = [s for s in samples if 'mem_full_stall_us' in s]
    if len(with_stall) < 2:
        return None
    # decode: the second half of the request is decode for a 1,000-token run after a long prompt; use the samples
    # after the last big prefill read (nvme bytes flatten) - approximated by the last 40% of the samples
    k = int(len(with_stall) * 0.6)
    return (with_stall[-1]['mem_full_stall_us'] - with_stall[k]['mem_full_stall_us']) / 1000.0


def row(base):
    res = json.loads(Path(base + '.json').read_text())
    log = Path(base + '.engine.log').read_text(errors='replace')
    sm = res.get('summary') or {}
    r = dict(label=Path(base).name, decode=sm.get('decode_tps'), rtok=sm.get('reasoning_tokens'),
             think=sm.get('reasoning_tps'), code=sm.get('code_tps'), mbtok=sm.get('decode_mb_per_tok'),
             minavail=(sm.get('min_available') or 0) // 1048576, stall_ms=stall_during_decode(res))
    m = re.findall(r'decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = .*?'
                   r'GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+).*?draft ([\d.]+)', log)
    if m:
        w = m[-1]
        r.update(windows=int(w[0]), T=float(w[1]), tau=float(w[2]), ms=float(w[3]), reach=float(w[4]),
                 plan=float(w[5]), draft=float(w[6]))
    g = re.findall(r'GDN layers:(.*?)\| QSA layers:(.*?)\| total', log)
    if g:
        gdn, qsa = g[-1]
        def stage(text, name):
            mm = re.search(re.escape(name) + r' ([\d.]+)', text)
            return float(mm.group(1)) if mm else None
        r.update(sc_topk=stage(qsa, 'scores+topk'), resolve=stage(qsa, 'kv-resolve'), attn=stage(qsa, 'attention'),
                 waitB_qsa=stage(qsa, 'waitB'), waitB_gdn=stage(gdn, 'waitB'))
    k = re.findall(r'KV streaming: ([\d.]+)% of (\d+) block reads hit VRAM, ([\d.]+) MiB read from RAM', log)
    if k:
        r.update(kv_hit=float(k[-1][0]), kv_mib=float(k[-1][2]))
    r['refusals'] = len(re.findall(r'cannot grow|not admitted|refused|OVERFLOW|layer-major off', log))
    return r


def main():
    rows = [row(a) for a in sys.argv[1:]]
    keys = ['decode', 'rtok', 'think', 'code', 'tau', 'ms', 'reach', 'plan', 'draft', 'sc_topk', 'resolve', 'attn',
            'waitB_qsa', 'waitB_gdn', 'mbtok', 'kv_hit', 'kv_mib', 'minavail', 'stall_ms', 'refusals']
    print('label'.ljust(34) + ''.join(k.rjust(10) for k in keys))
    for r in rows:
        print(r['label'][:33].ljust(34) + ''.join((f'{r[k]:10.2f}' if isinstance(r.get(k), float) else
                                                   f'{r.get(k)!s:>10}') for k in keys))
    if len(rows) > 1:
        print('difference against the first run:')
        for r in rows[1:]:
            line = r['label'][:33].ljust(34)
            for k in keys:
                a, b = rows[0].get(k), r.get(k)
                line += f'{b - a:+10.2f}' if isinstance(a, (int, float)) and isinstance(b, (int, float)) else ' ' * 9 + '-'
            print(line)
    return 0


if __name__ == '__main__':
    sys.exit(main())
