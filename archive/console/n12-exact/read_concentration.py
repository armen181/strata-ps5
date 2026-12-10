#!/usr/bin/env python3
"""How concentrated are the SSD reads of exact decode? (n12, 12 Nov 2026)

Reads RTR1 routing traces (spec 02's recorder, STRATA_PS5_ROUTE_TRACE) and counts, per expert key (layer * 512 +
expert), the blob reads that went to the SSD during decode windows: demand reads (status 1), spills (status 3) and
read-ahead reservations ('A' records). It then sorts the keys by read count and prints how much of the read traffic
the hottest N experts carry and how many GB they occupy, i.e. the file span a frequency-ordered layout would put that
traffic into. The measured speed-by-span curve (nvme_readbench, 8 reads in flight) turns that into an estimate.

    python3 -B read_concentration.py TRACE.rtr [TRACE.rtr ...]
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02-bytes-per-token'))
import bpt_trace as BT  # noqa: E402

# nvme_readbench, 2 MiB random reads, 8 in flight, 12 Nov (idle server): span GB -> GB/s
CURVE = [(1, 6.64), (2, 6.64), (4, 6.62), (8, 6.34), (16, 5.76), (32, 5.38), (50, 5.36)]


def rate_at(span_gb):
    if span_gb <= CURVE[0][0]:
        return CURVE[0][1]
    for (a, ra), (b, rb) in zip(CURVE, CURVE[1:]):
        if span_gb <= b:
            return ra + (rb - ra) * (span_gb - a) / (b - a)
    return CURVE[-1][1]


def main(paths):
    reads = Counter()
    blob = None
    decode_windows = 0
    for p in paths:
        tr = BT.read_rtr1(p)
        blob = tr.blob_bytes
        for w in tr.windows:
            if w.phase != 1:
                continue
            decode_windows += 1
            for L in w.layers:
                for key, st in (L.status or {}).items():
                    if st in (1, 3):
                        reads[key] += 1
            for layer, (_limit, _cand, res) in (w.ahead or {}).items():
                for key, _vic in res:
                    reads[key] += 1
    size = lambda key: blob[key // 512]  # noqa: E731
    total_reads = sum(reads.values())
    total_bytes = sum(n * size(k) for k, n in reads.items())
    print(f'{len(paths)} trace(s), {decode_windows} decode windows, {total_reads} blob reads, '
          f'{total_bytes / 1e9:.1f} GB, {len(reads)} distinct experts read ({sum(size(k) for k in reads) / 1e9:.1f} GB)')
    ranked = sorted(reads.items(), key=lambda kv: -kv[1])
    print('hottest N experts | share of read bytes | their size (span if packed together) | read speed at that span')
    acc_bytes = acc_span = 0
    marks = {250, 500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000, len(ranked)}
    for i, (k, n) in enumerate(ranked, 1):
        acc_bytes += n * size(k)
        acc_span += size(k)
        if i in marks:
            print(f'{i:>6} | {100 * acc_bytes / total_bytes:5.1f}% | {acc_span / 1e9:6.1f} GB | {rate_at(acc_span / 1e9):.2f} GB/s')
    # Estimated mean speed if the experts were laid out hottest first: the hot part's reads see the hot span's speed,
    # the rest see the full-file speed (a simple two-zone model; the drive's mapping cache is shared, so this is an
    # optimistic bound for the hot zone and a pessimistic one for the cold zone).
    best = None
    for cut in (1000, 2000, 3000, 4000, 6000, 8000):
        if cut > len(ranked):
            break
        hot_b = sum(n * size(k) for k, n in ranked[:cut])
        span = sum(size(k) for k, _ in ranked[:cut]) / 1e9
        t = hot_b / rate_at(span) + (total_bytes - hot_b) / CURVE[-1][1]
        eff = total_bytes / t
        print(f'two-zone model, hot zone = top {cut} ({span:.1f} GB, {100 * hot_b / total_bytes:.0f}% of bytes): '
              f'{eff:.2f} GB/s vs {CURVE[-1][1]:.2f} today (+{100 * (eff / CURVE[-1][1] - 1):.0f}%)')
        best = max(best or 0, eff)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
