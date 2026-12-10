#!/usr/bin/env python3
"""Print the Spec 02 result tables (markdown) from results/experiments.json."""
import json
from pathlib import Path

d = json.load(open(Path(__file__).resolve().parent / 'results/experiments.json'))['rows']


def row(trace, base, hot, policy='cf', ra=0, protect='window', guard=None, requota=None):
    for r in d:
        if (r['trace'], r['base_gib'], r['hot_mib'], r['policy'], r['ra'], r['protect'], r['ra_guard']) == \
                (trace, base, hot, policy, ra, protect, guard) and (requota is None or bool(r.get('requota')) == requota):
            return r


print('| Hot extension | Slots | Demand-only MB/token | With read-ahead 4: MB/token | of which demand | vs served |')
print('| ---: | ---: | ---: | ---: | ---: | ---: |')
served = row('d3', 3.9, 768, ra=4)['mb_per_token']
for hot in (0, 256, 512, 768, 1024, 1280, 1536, 2048, 2304):
    a, b = row('d3', 3.9, hot), row('d3', 3.9, hot, ra=4)
    print(f"| {hot} MiB | {a['slots']:,} | {a['mb_per_token']:.2f} | {b['mb_per_token']:.2f} | "
          f"{b['demand_mb_per_token']:.2f} | {100 * (b['mb_per_token'] / served - 1):+.1f}% |")
print()
print('| Policy (victim rule) | d3, RA 0 | d3, RA 4 (total) | d3, RA 4 (demand) | p40 | t4 |')
print('| --- | ---: | ---: | ---: | ---: | ---: |')
for hot in (768, 1280):
    base = {k: row(*k[:3], 'cf', k[3]) for k in [('d3', 3.9, hot, 0), ('d3', 3.9, hot, 4), ('p40', 3.9, hot, 0), ('t4', 3.9, hot, 0)]}
    for pol, prot in [('lru', 'window'), ('lfu-decay-4', 'window'), ('lfu-decay-16', 'window'), ('lfu-decay-64', 'window'),
                      ('cf-pow-0.5', 'window'), ('cf-pow-2', 'window'), ('cf', 'layer'), ('opt', 'window'), ('opt', 'layer')]:
        cells = []
        for k in [('d3', 3.9, hot, 0), ('d3', 3.9, hot, 4, 'total'), ('d3', 3.9, hot, 4, 'demand'), ('p40', 3.9, hot, 0), ('t4', 3.9, hot, 0)]:
            r = row(k[0], k[1], k[2], pol, k[3], prot)
            b = base[k[:4]]
            if r is None:
                cells.append('-')
                continue
            if len(k) == 5 and k[4] == 'demand':
                cells.append(f"{100 * (r['demand_reads'] / b['demand_reads'] - 1):+.1f}%")
            else:
                cells.append(f"{100 * ((r['demand_reads'] + r['ra_reads']) / (b['demand_reads'] + b['ra_reads']) - 1):+.1f}%")
        name = pol + (' (per-layer protection)' if prot == 'layer' else '')
        print(f"| {hot} MiB: {name} | " + ' | '.join(cells) + ' |')
