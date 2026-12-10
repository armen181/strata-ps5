#!/usr/bin/env python3
"""Summarise batch P (RAM kept free vs SSD reads) from its log: per floor, the two-seed means and the extremes.
    python3 ram_balance.py q38-n12-batch-p.log"""
import re
import sys
from collections import defaultdict

rows = defaultdict(list)
for line in open(sys.argv[1]):
    m = re.match(r'xP(\d+) s(\d+) decode ([\d.]+) think ([\d.]+) MB/tok ([\d.]+) min_avail_MiB (\d+) sha (\w+) err (\S+)', line)
    if not m:
        continue
    floor, seed = int(m.group(1)), int(m.group(2))
    hot = re.search(r'-> hot (\d+) MiB', line)
    sw = re.search(r'swap in/out (\S+) / (\S+) majflt (\S+) allocstall (\S+) psi some/full ms ([\d.]+) / ([\d.]+)', line)
    rows[floor].append(dict(seed=seed, dec=float(m.group(3)), think=float(m.group(4)), mb=float(m.group(5)),
                            avail=int(m.group(6)), sha=m.group(7), hot=int(hot.group(1)) if hot else None,
                            swin=sw.group(1) if sw else '?', swout=sw.group(2) if sw else '?',
                            psi=float(sw.group(5)) if sw else None))
print('floor | keep | hot ext MiB | decode t/s | thinking t/s | SSD MB/token | min MemAvailable | swap in/out | stall ms')
for f in sorted(rows, reverse=True):
    r = rows[f]
    mean = lambda k: sum(x[k] for x in r) / len(r)  # noqa: E731
    print(f'{f:5d} | {f + 192:4d} | {"/".join(str(x["hot"]) for x in r):>11} | {mean("dec"):6.2f} | {mean("think"):6.2f} | '
          f'{mean("mb"):6.1f} | {min(x["avail"] for x in r):5d} MiB | {"/".join(x["swin"] + ":" + x["swout"] for x in r)} | '
          f'{"/".join(str(x["psi"]) for x in r)}  shas {",".join(sorted(set(x["sha"] for x in r)))}')
