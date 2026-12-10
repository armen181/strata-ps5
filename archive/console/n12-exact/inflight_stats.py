#!/usr/bin/env python3
"""Decode-phase SSD occupancy from inflight_probe output and the quick-check JSON (n12, 12 Nov 2026).
    python3 inflight_stats.py PROBE.txt CHECK.json"""
import json, re, sys
probe, check = sys.argv[1], sys.argv[2]
d = json.load(open(check))
s = d['summary']; smp = d['samples']
t0 = smp[0]['t']
a = t0 + s['ttft'] + 1.0          # decode start (+1 s margin)
b = t0 + s['wall'] - 1.0          # decode end (-1 s margin)
ev = []
for line in open(probe):
    if line.startswith('#'):
        m = re.search(r'start_ns (\d+) end_ns (\d+)', line)
        ps, pe = int(m.group(1)) / 1e9, int(m.group(2)) / 1e9
        continue
    t, v = line.split(); ev.append((int(t) / 1e9, int(v)))
a, b = max(a, ps), min(b, pe)        # only the probed part of the decode
# time-weighted occupancy inside [a, b]
hist = {}; idle_gaps = []; busy = 0.0; tot = 0.0; area = 0.0
cur_gap = None
for (t, v), (tn, _) in zip(ev, ev[1:] + [(b, 0)]):
    lo, hi = max(t, a), min(tn, b)
    if hi <= lo:
        continue
    dt = hi - lo; tot += dt; area += v * dt
    hist[min(v, 64) // 8] = hist.get(min(v, 64) // 8, 0) + dt
    if v == 0:
        cur_gap = (cur_gap or 0) + dt
    else:
        busy += dt
        if cur_gap is not None:
            idle_gaps.append(cur_gap); cur_gap = None
print(f'decode window analysed: {tot:.1f} s ({a - t0:.1f}..{b - t0:.1f} s after the request); decode {s.get("decode_tps")} t/s, '
      f'{s.get("decode_mb_per_tok")} MB/token, {s.get("decode_read_gbs")} GB/s average')
print(f'SSD busy (>=1 read request in flight): {100 * busy / tot:.1f}% of the time; mean requests in flight {area / tot:.1f} '
      f'(256 KiB each); read rate while busy {s.get("decode_read_gbs", 0) / max(busy / tot, 1e-9):.2f} GB/s')
print('time share by requests in flight: ' + ', '.join(f'{8 * k}-{8 * k + 7}: {100 * v / tot:.1f}%' for k, v in sorted(hist.items())))
if idle_gaps:
    idle_gaps.sort()
    n = len(idle_gaps); su = sum(idle_gaps)
    q = lambda p: idle_gaps[min(n - 1, int(p * n))] * 1e3
    print(f'idle gaps: {n} ({n / tot:.0f}/s), total {su:.2f} s; median {q(0.5):.3f} ms, p90 {q(0.9):.3f} ms, p99 {q(0.99):.3f} ms, max {idle_gaps[-1] * 1e3:.1f} ms')
