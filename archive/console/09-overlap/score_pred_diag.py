#!/usr/bin/env python3
"""Score the STRATA_PS5_PRED_DIAG run offline (09-overlap-design.md, section 3.5).

    python3 -I score_pred_diag.py gpu-pred.tsv [cpu-probe.tsv]

gpu-pred.tsv   STRATA_PS5_PRED_DIAG_FILE: one row per scored (window, layer, variant).
cpu-probe.tsv  STRATA_PS5_PREDICT_PROBE from the same run (the patched probe, with its vote_ids column).

For every rule it prints, per layer: the reads the rule would issue (uncached predictions only), the share of them
the layer then really reads ("precision"), the share that are at least misses (the tail skip may drop them), and
the share of the layer's reads they cover ("coverage").  Rows of the two files are matched by (gen, layer); both
count windows the same way (one per dispatch of layer 0).  Nothing here is a measurement of speed.
"""
import sys
from collections import defaultdict

BUDGETS = (1, 2, 3, 4)
BANDS = ((1, 11), (12, 23), (24, 35), (36, 47))


def ids(field):
    return [int(x) for x in field.split(",") if x != ""]


def rows_of(field):
    out = []
    for row in field.split("|"):
        r = []
        for item in row.split(","):
            if item == "":
                continue
            e, w = item.split(":")
            r.append((int(e), int(w) / 1000.0))
        out.append(r)
    return out


class Tally:
    def __init__(self):
        self.layers = 0
        self.issued = 0
        self.read_hit = 0
        self.miss_hit = 0
        self.reads = 0

    def add(self, chosen, read, missed):
        self.layers += 1
        self.issued += len(chosen)
        self.read_hit += sum(1 for e in chosen if e in read)
        self.miss_hit += sum(1 for e in chosen if e in missed)
        self.reads += len(read)

    def line(self, name):
        L = max(1, self.layers)
        p = self.read_hit / self.issued if self.issued else 0.0
        m = self.miss_hit / self.issued if self.issued else 0.0
        c = self.read_hit / self.reads if self.reads else 0.0
        return f"  {name:34s} {self.issued / L:5.2f}/layer  precision {p:.3f}  (misses {m:.3f})  coverage {c:.3f}"

    def precision(self):
        return self.read_hit / self.issued if self.issued else 0.0

    def coverage(self):
        return self.read_hit / self.reads if self.reads else 0.0


def gpu_choices(pred_rows, cached, budget, max_rank=None, min_w=None):
    score, best, wmax = defaultdict(int), {}, defaultdict(float)
    for row in pred_rows:
        for j, (e, w) in enumerate(row[:10]):
            score[e] += 10 - j
            best[e] = min(best.get(e, 99), j)
            wmax[e] = max(wmax[e], w)
    order = sorted(score, key=lambda e: (-score[e], best[e], e))
    out = []
    for e in order:
        if e in cached:
            continue
        if max_rank is not None and best[e] > max_rank:
            continue
        if min_w is not None and wmax[e] < min_w:
            continue
        out.append(e)
        if len(out) == budget:
            break
    return out


def main():
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        return 2
    gpu = {}   # (gen, layer, variant) -> record
    with open(sys.argv[1]) as f:
        head = f.readline().rstrip("\n").split("\t")
        col = {name: i for i, name in enumerate(head)}
        for line in f:
            x = line.rstrip("\n").split("\t")
            if len(x) < len(head):
                continue
            key = (int(x[col["gen"]]), int(x[col["layer"]]), int(x[col["variant"]]))
            read = set(ids(x[col["read_ids"]]))
            gpu[key] = {
                "read": read,
                "missed": read | set(ids(x[col["skipped_miss_ids"]])),
                "cached": set(ids(x[col["pred_cached_ids"]])) | set(ids(x[col["cached_ids"]])),
                "rows": rows_of(x[col["pred_rows"]]),
            }
    rules = []
    for b in BUDGETS:
        rules.append((f"votes{b}", dict(budget=b)))
    for b in (2, 4):
        rules.append((f"rank<=4 votes{b}", dict(budget=b, max_rank=4)))
        rules.append((f"rank<=2 votes{b}", dict(budget=b, max_rank=2)))
        rules.append((f"weight>=0.10 votes{b}", dict(budget=b, min_w=0.10)))
    variants = sorted({k[2] for k in gpu})
    result = {}
    for v in variants:
        name = "v0 partial residual" if v == 0 else "v1 full residual"
        print(f"GPU prediction {name}: {sum(1 for k in gpu if k[2] == v)} layers")
        for rname, kw in rules:
            t = Tally()
            band = [Tally() for _ in BANDS]
            for (gen, layer, vv), r in gpu.items():
                if vv != v:
                    continue
                chosen = gpu_choices(r["rows"], r["cached"], **kw)
                t.add(chosen, r["read"], r["missed"])
                for bi, (lo, hi) in enumerate(BANDS):
                    if lo <= layer <= hi:
                        band[bi].add(chosen, r["read"], r["missed"])
            print(t.line(rname))
            if rname == "votes2":
                print("    by layer: " + "; ".join(f"{lo}-{hi} precision {bt.precision():.3f} coverage {bt.coverage():.3f}"
                                               for (lo, hi), bt in zip(BANDS, band)))
            result[(v, rname)] = t
    cpu = None
    if len(sys.argv) == 3:
        cpu = {b: Tally() for b in BUDGETS}
        with open(sys.argv[2]) as f:
            head = f.readline().rstrip("\n").split("\t")
            col = {name: i for i, name in enumerate(head)}
            if "vote_ids" not in col:
                print("the CPU probe has no vote_ids column (an unpatched probe): no CPU comparison")
                cpu = None
            else:
                for line in f:
                    x = line.rstrip("\n").split("\t")
                    if len(x) < len(head) or x[col["have"]] != "1":
                        continue
                    key = (int(x[col["gen"]]), int(x[col["layer"]]), 0)
                    if key not in gpu:
                        continue
                    votes = ids(x[col["vote_ids"]])
                    misses = set(ids(x[col["miss_ids"]]))
                    for b in BUDGETS:
                        cpu[b].add(votes[:b], gpu[key]["read"], misses)
        if cpu is not None:
            print("CPU lookahead (layer L's FFN input, router L+1), the same layers")
            for b in BUDGETS:
                print(cpu[b].line(f"votes{b}"))
    g2 = result.get((0, "votes2"))
    if g2 is not None:
        c2 = cpu[2].precision() if cpu is not None else None
        ok = g2.precision() >= 0.60 and g2.coverage() >= 0.30 and (c2 is None or g2.precision() >= c2 + 0.15)
        bad = g2.precision() < 0.45
        verdict = "GO: build the prefetch" if ok else ("NO-GO" if bad else "UNCLEAR: look at the gated rules and by layer")
        cs = f", CPU votes2 precision {c2:.3f}" if c2 is not None else ""
        print(f"decision (GPU v0 votes2 precision >= 0.60, coverage >= 0.30 and >= CPU + 0.15): {verdict} "
              f"[GPU votes2 precision {g2.precision():.3f}, coverage {g2.coverage():.3f}{cs}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
