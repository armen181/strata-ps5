#!/usr/bin/env python3
"""Parse dk_bench logs into a table: old vs new variants per (shape, type, T)."""
import re, sys, collections
rows = collections.OrderedDict()
for path in sys.argv[1:]:
    for line in open(path):
        m = re.match(r"(\S+)\s+(\S+)\s+(\d+)\s+(\d+)\s+(\d+) \| old\s+([\d.]+) us\s+([\d.]+) GB/s \(mmvq\s+([\d.]+)\) err ([\d.e+-]+)(.*)", line)
        if not m:
            continue
        key = (m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5)))
        d = rows.setdefault(key, {'old': [], 'mmvq': [], 'err_old': float(m.group(9))})
        d['old'].append(float(m.group(6)))
        d['mmvq'].append(float(m.group(8)))
        for v in re.finditer(r"\| (\w+)\s+([\d.]+) us\s+([\d.]+) GB/s x[\d.]+(?: best\s+([\d.]+)\(ks(\d)\))? err ([\d.e+-]+)", m.group(10)):
            name = v.group(1)
            d.setdefault(name, []).append((float(v.group(2)), float(v.group(4)) if v.group(4) else None,
                                           int(v.group(5)) if v.group(5) else None, float(v.group(6))))
for key, d in rows.items():
    out = f"{key[0]:8} {key[1]:6} {key[2]:5}x{key[3]:<6} T{key[4]} old {min(d['old']):7.1f}"
    for name in sorted(k for k in d if k not in ('old', 'mmvq', 'err_old')):
        best = min((b or a) for a, b, k, e in d[name])
        ks = [k for a, b, k, e in d[name] if (b or a) == best][0]
        auto = min(a for a, b, k, e in d[name])
        out += f" | {name} auto {auto:7.1f} best {best:7.1f}(ks{ks}) x{min(d['old'])/best:4.2f}"
    print(out)
