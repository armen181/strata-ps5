#!/usr/bin/env python3
"""Bytes of dense weights each decode stage reads per verify window, from the GGUF tensor list (tensors1.tsv),
and the achieved GB/s against the measured profile (STRATA_VERIFY_PROFILE=1, ms per window, 3.47 rows a window)."""
import collections, sys
from pathlib import Path

here = Path(__file__).resolve().parent
rows = [l.rstrip('\n').split('\t') for l in open(here / 'tensors1.tsv')]
by = collections.defaultdict(int)       # (kind, tensor) -> bytes
fmt = collections.defaultdict(lambda: collections.Counter())
for name, typ, shape, nb in rows:
    if '_exps' in name:
        continue
    parts = name.split('.')
    if parts[0] == 'blk':
        layer = int(parts[1]); t = '.'.join(parts[2:])
        kind = 'qsa' if layer % 4 == 3 else 'gdn'
    else:
        kind, t = 'top', name
    by[(kind, t)] += int(nb)
    fmt[(kind, t)][typ] += int(nb)

def b(kind, *names):
    return sum(by[(kind, n)] for n in names)

hc_attn = ['hc_attn_down.weight', 'hc_attn_up.weight', 'hc_attn_inject.weight', 'hc_attn_norm.weight']
hc_ffn = ['hc_ffn_down.weight', 'hc_ffn_up.weight', 'hc_ffn_inject.weight', 'hc_ffn_norm.weight']
shexp = ['ffn_gate_shexp.weight', 'ffn_up_shexp.weight', 'ffn_down_shexp.weight', 'ffn_gate_inp_shexp.weight']
# (stage, kind, measured ms per window, tensors, critical path?)
stages = [
    ('hc-read0', 'gdn', 3.05, hc_attn, 1),
    ('q8+qkv gemv', 'gdn', 7.00, ['attn_qkv.weight'], 1),
    ('conv', 'gdn', 0.23, ['ssm_conv1d.weight'], 1),
    ('ab', 'gdn', 0.69, ['ssm_alpha.weight', 'ssm_beta.weight'], 1),
    ('z (gate) gemv', 'gdn', 4.21, ['attn_gate.weight'], 1),
    ('out-proj', 'gdn', 3.25, ['ssm_out.weight'], 1),
    ('router+plan+bell', 'gdn', 6.27, hc_ffn + ['ffn_gate_inp.weight'], 1),
    ('shared+quant', 'gdn', 2.99, shexp, 0),
    ('hc-read0', 'qsa', 0.88, hc_attn, 1),
    ('q8+kv-idx', 'qsa', 0.13, ['indexer.k_proj.weight'], 1),
    ('k/v+norm-rope', 'qsa', 0.51, ['attn_k.weight', 'attn_v.weight'], 1),
    ('q+q-idx', 'qsa', 3.05, ['attn_q.weight', 'indexer.q_proj.weight'], 1),
    ('out-proj', 'qsa', 1.10, ['attn_output.weight'], 1),
    ('router+plan+bell', 'qsa', 2.09, hc_ffn + ['ffn_gate_inp.weight'], 1),
    ('shared+quant', 'qsa', 0.98, shexp, 0),
    ('head', 'top', 4.31, ['output.weight', 'output_hc_down.weight', 'output_hc_up.weight', 'output_hc_norm.weight'], 1),
]
tot_ms = tot_b = 0
print(f"{'stage':18} {'kind':4} {'ms/win':>7} {'MB/win':>8} {'GB/s':>6}  formats (MB)")
for st, kind, ms, names, crit in stages:
    nbytes = b(kind, *names)
    c = collections.Counter()
    for n in names:
        c.update(fmt[(kind, n)])
    fm = ', '.join(f"{k} {v/1e6:.1f}" for k, v in c.most_common())
    print(f"{st:18} {kind:4} {ms:7.2f} {nbytes/1e6:8.1f} {nbytes/1e6/ms:6.1f}  {fm}{'' if crit else '  (off the critical path)'}")
    tot_ms += ms; tot_b += nbytes
print(f"{'total':18} {'':4} {tot_ms:7.2f} {tot_b/1e6:8.1f} {tot_b/1e6/tot_ms:6.1f}")
