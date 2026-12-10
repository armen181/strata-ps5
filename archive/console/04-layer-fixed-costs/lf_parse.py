#!/usr/bin/env python3
"""Summarise round-2 spec 04 runs: speed, text identity, the router-stage split and the host histograms.

    python3 -I lf_parse.py CHECKS_DIR LABEL [LABEL ...]

CHECKS_DIR is the console's /data/build/q38-iq3s-rebuild-20261110/checks (q38_quick_check.py writes LABEL.json and
q38_arms.sh copies the engine log to LABEL.engine.log). A LABEL may be a glob such as 'c1-p8k-1000-s*'.
Prints, per label: decode t/s, tokens/window, ms/window, avg T, answer_sha256 (first 12 hex), the GPU stage
values that matter here (hc-read0, router+plan+bell, waitA, waitB per layer), the "strata ps5 lf split" lines and the
last "strata ps5 lf host" line. Then, for labels that share a seed, whether their answers are identical.
"""
import glob
import json
import re
import sys
from pathlib import Path

RX_TIME = re.compile(r'strata decode timing: (\d+) windows, avg T ([0-9.]+), ([0-9.]+) tokens/window, ([0-9.]+) ms/window'
                     r'.*?GPU-reach wait ([0-9.]+) \+ per-layer host ([0-9.]+) \[plan ([0-9.]+)')
RX_STAGE = re.compile(r'strata decode GPU stages \(ms/window\): GDN layers:(.*?)\| QSA layers:(.*?)\| total')
RX_SPLIT = re.compile(r'strata ps5 lf split: T=(\d) (GDN|QSA) layers=(\d+) us/layer: hc-read1 ([0-9.]+) router-gemv '
                      r'([0-9.]+) top10 ([0-9.]+) ecap ([0-9.]+) bell ([0-9.]+)')


def stage(text, name):
    m = re.search(re.escape(name) + r' ([0-9.]+)', text)
    return float(m.group(1)) if m else 0.0


def seed_of(label):
    m = re.search(r'-s(\d+)$', label)
    return m.group(1) if m else '?'


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    d = Path(sys.argv[1])
    labels = []
    for pat in sys.argv[2:]:
        hits = sorted(Path(p).name[:-5] for p in glob.glob(str(d / (pat + '.json'))))
        labels.extend(hits or [pat])
    answers = {}
    for lab in labels:
        js = d / (lab + '.json')
        log = d / (lab + '.engine.log')
        summ = json.loads(js.read_text()) if js.exists() else {}
        s = summ.get('summary', summ)
        sha = (summ.get('answer_sha256') or '')[:12]
        answers.setdefault(seed_of(lab), []).append((lab, summ.get('answer_sha256')))
        text = log.read_text(errors='replace') if log.exists() else ''
        t = RX_TIME.findall(text)
        g = RX_STAGE.findall(text)
        line = f'{lab}: decode {s.get("decode_tps", "?")} t/s'
        if t:
            w, avg_t, tpw, msw, reach, host, plan = t[-1]
            line += f', {tpw} tok/window, {msw} ms/window, avg T {avg_t}, GPU-reach {reach} + host {host} (plan {plan})'
        line += f', answer {sha or "?"}'
        print(line)
        if g:
            gd, qd = g[-1]
            print('   per layer (us): GDN hc-read0 %.1f rpb %.1f waitA %.1f waitB %.1f | QSA hc-read0 %.1f rpb %.1f waitB %.1f'
                  % (stage(gd, 'hc-read0') / 36e-3, stage(gd, 'router+plan+bell') / 36e-3, stage(gd, 'waitA') / 36e-3,
                     stage(gd, 'waitB') / 36e-3, stage(qd, 'hc-read0') / 12e-3, stage(qd, 'router+plan+bell') / 12e-3,
                     stage(qd, 'waitB') / 12e-3))
        for m in RX_SPLIT.findall(text):
            T, kind, n, h1, gm, tk, ec, bl = m
            print(f'   split T={T} {kind} n={n}: hc-read1 {h1} gemv {gm} top10 {tk} ecap {ec} bell {bl} us')
        host = [ln for ln in text.splitlines() if 'strata ps5 lf host:' in ln]
        if host:
            print('   ' + host[-1][host[-1].index('strata ps5 lf host:'):][:600])
    print()
    for seed, rows in sorted(answers.items()):
        shas = {sha for _lab, sha in rows if sha}
        if not shas:
            verdict = 'no answer hashes for'
        elif len(rows) == 1:
            verdict = 'one label:'
        else:
            verdict = 'IDENTICAL' if len(shas) == 1 and all(sha for _lab, sha in rows) else 'DIFFERENT'
        print(f'seed {seed}: {verdict} answers over {", ".join(lab for lab, _ in rows)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
