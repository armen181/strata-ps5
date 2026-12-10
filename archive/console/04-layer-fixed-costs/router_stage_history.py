#!/usr/bin/env python3
"""The router stage (router+plan+bell minus hc-read0, per layer) in every profiled engine log under ps5/.

Round 2 spec 04 (11 Nov 2026), section 3.2. Read-only. Run from anywhere:
    python3 -I router_stage_history.py [PS5_DIR]
hc-read1 is the same kernel as hc-read0, so "rpb - hc0" is router GEMV + top-10 + entry cap + doorbell + their gaps.
"""
import os
import re
import subprocess
import sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')
root = os.path.abspath(root)
out = subprocess.run(['grep', '-rl', 'router+plan+bell', root], capture_output=True, text=True).stdout.split('\n')
files = [p for p in out if p and not p.endswith(('.md', '.cpp', '.py'))]
rx_stage = re.compile(r'strata decode GPU stages \(ms/window\): GDN layers:(.*?)\| QSA layers:(.*?)\| total ([0-9.]+) '
                      r'ms/window over (\d+) windows')
rx_time = re.compile(r'strata decode timing: (\d+) windows, avg T ([0-9.]+), ([0-9.]+) tokens/window, ([0-9.]+) ms/window')


def get(s, name):
    m = re.search(re.escape(name) + r' ([0-9.]+)', s)
    return float(m.group(1)) if m else 0.0


seen = {}
for p in sorted(files):
    last_t = None
    for ln in open(p, errors='replace').read().split('\n'):
        mt = rx_time.search(ln)
        if mt:
            last_t = mt.groups()
            continue
        ms = rx_stage.search(ln)
        if not ms:
            continue
        g, q, _tot, nw = ms.groups()
        key = (g.strip()[:200], nw)
        if key in seen:
            continue
        T = float(last_t[1]) if last_t else -1.0
        seen[key] = (os.path.relpath(p, root), T, last_t[3] if last_t else '?', get(g, 'hc-read0') / 36e-3,
                     get(g, 'router+plan+bell') / 36e-3, get(q, 'hc-read0') / 12e-3, get(q, 'router+plan+bell') / 12e-3,
                     int(nw))
        last_t = None
print(f'{"log":72s} {"avg T":>5s} {"ms/w":>7s} | GDN hc0  rpb  rpb-hc0 | QSA hc0  rpb  rpb-hc0 (us per layer)')
for r in sorted(seen.values(), key=lambda r: r[1]):
    print(f'{r[0][:72]:72s} {r[1]:5.2f} {r[2]:>7s} | {r[3]:6.1f} {r[4]:6.1f} {r[4] - r[3]:6.1f} | {r[5]:6.1f} {r[6]:6.1f} '
          f'{r[6] - r[5]:6.1f}  (n={r[7]})')
