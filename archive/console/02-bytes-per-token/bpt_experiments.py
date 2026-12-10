#!/usr/bin/env python3
"""Run the Spec 02 offline experiments on the local traces and write results/ (CPU only, ~5 minutes).

  python3 bpt_experiments.py [--quick]

Traces (all already in the repository):
  d3    improvement-specs-2026-11-11/src/data/gpu-pred.tsv  8K prompt + 1,000 tokens, seed 7, ECAP 16, tail skip 6,
        demand only (no read-ahead ran), layers 1..47, with the GPU's next-layer predictions (variant 0)
  p40   results/q38-iq3s-thinking40-20261107/raw/predictor/p40-game.routing  game/thinking, post-ECAP, 48 layers
  t4    results/q38-iq3s-tune4-2026-11-06/raw/trace-routing.bin  2K code, pre-ECAP (ECAP emulated by rank: E)
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

def _repo_root() -> Path:
    """The repository root: the nearest ancestor that holds ps5/engine-src/r9 (this folder can be copied
    next to the builder on the console, or kept at ps5/02-bytes-per-token in the repository)."""
    for parent in (HERE, *HERE.parents):
        if (parent / 'ps5/engine-src/r9').is_dir():
            return parent
    return HERE.parents[3]

sys.path.insert(0, str(HERE))
import bpt_sim as bs  # noqa: E402
import bpt_trace as bt  # noqa: E402

REPO = _repo_root()
R4 = REPO / 'ps5/results/q38-iq3s-tune4-2026-11-06'
TRACES = {
    'd3': (REPO / 'ps5/improvement-specs-2026-11-11/src/data/gpu-pred.tsv', 'predtsv', None, 999),
    'p40': (REPO / 'ps5/results/q38-iq3s-thinking40-20261107/raw/predictor/p40-game.routing', 'legacy', None, None),
    't4': (R4 / 'raw/trace-routing.bin', 'legacy', 16, None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default=str(HERE / 'results'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    blob = bt.read_layout(R4 / 'native-experts-source.txt')
    prof = bt.read_profile(R4 / 'expert-profile-source.bin')
    rows = []

    def go(name, tr, base, hot, policy='cf', tokens=None, **kw):
        slots, gpu = bt.build_slots(prof, blob, base, hot)
        tr.gpu_keys = gpu
        extra = {}
        if kw.pop('requota', False):
            slots, extra = bs.requota_slots(tr, slots, blob)
        pol, pk = policy, {}
        if policy.startswith('lfu-decay-'):
            pol, pk = 'lfu-decay', dict(decay_h=float(policy.split('-')[-1]))
        elif policy.startswith('cf-pow-'):
            pol, pk = 'cf', dict(power=float(policy.split('-')[-1]))
        t0 = time.time()
        r = bs.run(tr, slots, blob, policy=pol, tokens=tokens, **pk, **kw)
        r.pop('per_window_reads')
        r.update(trace=name, base_gib=base, hot_mib=hot, policy=policy, seconds=round(time.time() - t0, 1),
                 protect=kw.get('protect', 'window'), ra=kw.get('ra_limit', 0), ra_guard=kw.get('ra_guard'),
                 requota=extra.get('requota'), classes_before=extra.get('current'))
        rows.append(r)
        print(f"{name:4s} {base:4.2f}+{hot:5d} slots {r['slots']:5d} {policy:13s} prot {r['protect']:6s} "
              f"ra {r['ra']} guard {r['ra_guard']} reads {r['demand_reads']:6d} ra_reads {r['ra_reads']:6d} "
              f"used {r['ra_used']:6d} total {r['total_bytes'] / 1e9:7.2f} GB"
              + (f" {r['mb_per_token']:.2f} MB/tok" if tokens else ''), flush=True)
        return r

    traces = {}
    for name, (path, kind, ecap, tokens) in TRACES.items():
        if path.exists():
            traces[name] = (bt.load(path, kind, ecap), tokens)
    d3, tok = traces['d3']
    # A. validation and capacity curve (cf, demand only and with read-ahead 4)
    go('d3', d3, 3.5, 0, tokens=tok)
    caps = [(3.9, 0), (3.9, 256), (3.9, 512), (3.8, 768), (3.9, 768), (3.9, 1024), (3.9, 1280), (3.9, 1536),
            (3.9, 2048), (3.9, 2304)]
    if a.quick:
        caps = [(3.9, 768), (3.9, 1280)]
    for base, hot in caps:
        go('d3', d3, base, hot, tokens=tok)
        go('d3', d3, base, hot, tokens=tok, ra_limit=4)
    # B. policy gaps at the served capacity and at the 1,280 MiB profile
    pols = ['lru', 'opt', 'lfu-decay-4', 'lfu-decay-16', 'lfu-decay-64', 'cf-pow-0.5', 'cf-pow-2']
    if a.quick:
        pols = ['lru', 'opt']
    for base, hot in [(3.9, 768), (3.9, 1280)]:
        for ra in (0, 4):
            for p in pols:
                go('d3', d3, base, hot, p, tokens=tok, ra_limit=ra)
            go('d3', d3, base, hot, 'cf', tokens=tok, ra_limit=ra, protect='layer')
            go('d3', d3, base, hot, 'opt', tokens=tok, ra_limit=ra, protect='layer')
    # C. read-ahead guard: do not evict a slot scoring above G for a guess
    for g in ([0.5, 1.0, 2.0, 4.0] if not a.quick else [1.0]):
        go('d3', d3, 3.9, 768, tokens=tok, ra_limit=4, ra_guard=g)
    # D. capacity classes re-split for decode (same bytes)
    go('d3', d3, 3.9, 768, tokens=tok, requota=True)
    # E. other workloads (no predictions: demand only)
    for name in ('p40', 't4'):
        if name not in traces:
            continue
        tr, _ = traces[name]
        for base, hot in [(3.9, 768), (3.9, 1280)]:
            for p in ['cf', 'lru', 'opt', 'lfu-decay-16', 'cf-pow-0.5']:
                go(name, tr, base, hot, p)
            go(name, tr, base, hot, 'opt', protect='layer')
        if not a.quick:
            for base, hot in [(3.9, 0), (3.9, 512), (3.9, 1024), (3.9, 1536), (3.9, 2304)]:
                go(name, tr, base, hot)
    (out / 'experiments.json').write_text(json.dumps(dict(
        scope='Offline replay (S). Bytes only; no SSD or GPU timing. d3 lacks layer 0 (the diagnostic skips it).',
        rows=rows), indent=1) + '\n')


if __name__ == '__main__':
    main()
