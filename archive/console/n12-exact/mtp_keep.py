#!/usr/bin/env python3
"""From a drafter usage profile ("strata mtp hist: c0 ... c511", patch mtp-keep with STRATA_PS5_MTP_HIST=1) write keep
lists of the N most-picked experts and print how much of the drafter's routing each keeps (n12, 12 Nov 2026).
    python3 mtp_keep.py HIST.txt OUTDIR [N ...]"""
import sys
from pathlib import Path
line = Path(sys.argv[1]).read_text().strip().splitlines()[-1]
counts = [int(x) for x in line.split(':', 1)[1].split()]
assert len(counts) == 512, len(counts)
total = sum(counts)
order = sorted(range(512), key=lambda e: -counts[e])
print(f'{total} picks; experts never picked: {sum(1 for c in counts if c == 0)}')
out = Path(sys.argv[2])
for n in [int(x) for x in sys.argv[3:]] or [256, 320, 384]:
    keep = sorted(order[:n])
    cov = sum(counts[e] for e in keep) / max(total, 1)
    (out / f'mtp_keep_{n}.txt').write_text(' '.join(map(str, keep)) + '\n')
    print(f'keep {n}: {100 * cov:.1f}% of the picks; saves {(512 - n) * 1382400 / 2**20:.0f} MiB')
