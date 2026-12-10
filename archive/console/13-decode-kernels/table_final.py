#!/usr/bin/env python3
"""Markdown table: engine (q8_1 + native_mmvq) vs ps5mmv::dense() per shape, type and T, from dk_bench logs."""
import re, sys
rows = {}
for path in sys.argv[1:]:
    for line in open(path):
        m = re.match(r"(\S+)\s+(\S+)\s+(\d+)\s+(\d+)\s+(\d+) \| old\s+([\d.]+) us\s+([\d.]+) GB/s \(mmvq\s+([\d.]+)\) err ([\d.e+-]+)(.*)", line)
        if not m:
            continue
        key = (m.group(1), m.group(2), int(m.group(3)), int(m.group(4)))
        T = int(m.group(5))
        f = re.search(r"\| final\s+([\d.]+) us\s+([\d.]+) GB/s x[\d.]+ err ([\d.e+-]+)", m.group(10))
        d = rows.setdefault(key, {})
        old = (float(m.group(6)), float(m.group(7)), float(m.group(9)))
        new = (float(f.group(1)), float(f.group(2)), float(f.group(3))) if f else None
        if T not in d or (new and (d[T][1] is None or new[0] < d[T][1][0])):
            d[T] = (old, new)
print("| shape (n_in x n_out) | type | T=1 | T=2 | T=3 | T=4 | T=5 | T=8 | error engine / new (T=4) |")
print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
for key, d in rows.items():
    cells = []
    for T in (1, 2, 3, 4, 5, 8):
        if T not in d: cells.append("-"); continue
        old, new = d[T]
        cells.append(f"{old[0]:.0f} → {new[0]:.0f}" if new else f"{old[0]:.0f} → -")
    e = d.get(4)
    err = f"{e[0][2]:.1e} / {e[1][2]:.1e}" if e and e[1] else "-"
    print(f"| {key[0]} {key[2]}x{key[3]} | {key[1]} | " + " | ".join(cells) + f" | {err} |")
