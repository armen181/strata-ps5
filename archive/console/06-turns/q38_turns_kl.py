#!/usr/bin/env python3
"""First-token logits of a follow-up turn against a cold read of the same prompt (round-2 spec 06, section 7.2).

  q38_turns_kl.py REF_FILE CAND_FILE [CAND_FILE ...]

Each file is one STRATA_DUMP_FIRST_LOGITS dump (raw float32 x vocabulary, written at a request's first window). The
formulas are q38_kl_probe.py compare's: dlogit = RMS difference of the logits of the reference's top 100 tokens with
the common shift removed; KL in nats at temperature 1 over the whole vocabulary; kl_app at temperature 0.6 over the
reference's top 40; top-1 same or not. Typical use (dump numbering restarts with every server; no --warm):

  REF  = kl/K06-C2/first.0      (a fresh server, turn 2's request alone: q38_turns_check.py --replay ... --replay-turn 2)
  A0   = kl/K06-A0/first.1      (best6: turn 2 of the 3-turn run, today's reuse)
  A1   = kl/K06-A1/first.1      (mode C + fold: turn 2 of the 3-turn run)
  q38_turns_kl.py kl/K06-C2/first.0 kl/K06-A0/first.1 kl/K06-A1/first.1
"""
import sys

import numpy as np


def logsoftmax(x):
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def compare(r, v):
    lr, lv = logsoftmax(r), logsoftmax(v)
    kl = float((np.exp(lr) * (lr - lv)).sum())
    top = np.argsort(r)[-40:]
    ar, av = logsoftmax(r[top] / 0.6), logsoftmax(v[top] / 0.6)
    kapp = float((np.exp(ar) * (ar - av)).sum())
    t100 = np.argsort(r)[-100:]
    d = v[t100] - r[t100]
    d = d - d.mean()
    return float(np.sqrt((d * d).mean())), kl, kapp, bool(r.argmax() == v.argmax())


def main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    ref = np.fromfile(argv[1], dtype=np.float32).astype(np.float64)
    print(f'reference {argv[1]}: top-1 id {int(ref.argmax())}, p {float(np.exp(logsoftmax(ref).max())):.3f}')
    for path in argv[2:]:
        v = np.fromfile(path, dtype=np.float32).astype(np.float64)
        assert v.shape == ref.shape, f'{path}: {v.shape} against {ref.shape}'
        dl, kl, kapp, same = compare(ref, v)
        print(f'{path}: dlogit {dl:.4f}  kl {kl:.2e}  kl_app {kapp:.2e}  top-1 {"same" if same else "DIFF"}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
