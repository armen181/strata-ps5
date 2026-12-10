#!/usr/bin/env python3
"""Per-window time of the quantized dense projections (GDN qkv / z / out, QSA k / v / q / out, the head) with the
engine's kernels and with ps5mmv::dense(), from the console microbenchmarks (logs/r9-final.log; head T >= 5 from
logs/r8-v4-q6k.log, v4r2 ks1, the policy the fixed pick() uses), summed over the 48 layers with each layer's real
tensor format (tensors1.tsv). Old = q8_1 image + native_mmvq, one image per input as the engine makes it."""
import collections, re, sys
from pathlib import Path
here = Path(__file__).resolve().parent

def parse(path):
    d = {}
    for line in open(path):
        m = re.match(r"(\S+)\s+(\S+)\s+(\d+)\s+(\d+)\s+(\d+) \| old\s+([\d.]+) us\s+([\d.]+) GB/s \(mmvq\s+([\d.]+)\) err ([\d.e+-]+)(.*)", line)
        if not m:
            continue
        key = (m.group(1), m.group(2), int(m.group(5)))
        e = d.setdefault(key, {})
        e['old'] = min(e.get('old', 1e9), float(m.group(6)))
        e['mm'] = min(e.get('mm', 1e9), float(m.group(8)))
        for v in re.finditer(r"\| (\w+)\s+([\d.]+) us\s+[\d.]+ GB/s x[\d.]+(?: best\s+([\d.]+)\(ks(\d)\))? err", m.group(10)):
            name, auto, best = v.group(1), float(v.group(2)), v.group(3)
            e[name] = min(e.get(name, 1e9), auto)
            if best:
                e[name + '_best'] = min(e.get(name + '_best', 1e9), float(best))
    return d

fin = parse(here / 'logs/r9-final.log')
sweep = parse(here / 'logs/r8-v4-q6k.log')
for T in (5, 6, 7, 8):   # head/5 with the fixed policy (ks 1, RR 2) = the v4r2 ks1 sweep point
    fin[('head/5', 'Q6_K', T)]['final'] = sweep[('head/5', 'Q6_K', T)]['v4r2_best']

fmt = collections.defaultdict(collections.Counter)
for name, typ, shape, nb in (l.rstrip('\n').split('\t') for l in open(here / 'tensors1.tsv')):
    p = name.split('.')
    if p[0] == 'blk':
        fmt['.'.join(p[2:])][typ] += 1

def t(shape, typ, T, which):
    if shape == 'attn_q' and typ == 'Q4_K':   # not measured: qkv Q4_K scaled by rows
        return t('qkv', 'Q4_K', T, which) * 12288 / 10240
    if shape == 'attn_kv':
        typ = 'Q6_K'   # 21 of 24 k / v are Q6_K; the rest taken as Q6_K
    if shape == 'shexp':
        pass
    return fin[(shape, typ, T)][which]

def window(T, new):
    tot = collections.OrderedDict()
    def proj(stage, shape, tensor, first):
        s = 0.0
        for typ, n in fmt[tensor].items():
            if new: s += n * t(shape, typ, T, 'final')
            else: s += n * t(shape, typ, T, 'old' if first else 'mm')
        tot[stage] = tot.get(stage, 0.0) + s
    proj('GDN qkv', 'qkv', 'attn_qkv.weight', True)
    proj('GDN z', 'gate', 'attn_gate.weight', False)
    proj('GDN out', 'ssm_out', 'ssm_out.weight', True)
    proj('QSA k/v', 'attn_kv', 'attn_k.weight', True)
    proj('QSA k/v', 'attn_kv', 'attn_v.weight', False)
    proj('QSA q', 'attn_q', 'attn_q.weight', False)
    proj('QSA out', 'ssm_out', 'attn_output.weight', True)
    tot['head'] = 5 * t('head/5', 'Q6_K', T, 'final' if new else 'mm') + (0 if new else fin[('head/5', 'Q6_K', T)]['old'] - fin[('head/5', 'Q6_K', T)]['mm'])
    return tot

prof = {'GDN qkv': 7.00, 'GDN z': 4.21, 'GDN out': 3.25, 'QSA k/v': 0.51, 'QSA q': 3.05, 'QSA out': 1.10, 'head': 4.31}
print("ms per verify window (sum over layers); 3.47 = 0.53 x T3 + 0.47 x T4; profile = run C (STRATA_VERIFY_PROFILE)")
print(f"{'stage':9} | {'profile':>7} | {'old T3':>7} {'old T4':>7} {'old3.47':>7} | {'new T3':>7} {'new T4':>7} {'new3.47':>7} | {'saved':>6}")
o3, o4, n3, n4 = window(3, False), window(4, False), window(3, True), window(4, True)
S = {k: 0.0 for k in ('p', 'o', 'n')}
for k in o3:
    o = 0.53 * o3[k] + 0.47 * o4[k]
    n = 0.53 * n3[k] + 0.47 * n4[k]
    S['p'] += prof[k]; S['o'] += o / 1e3; S['n'] += n / 1e3
    print(f"{k:9} | {prof[k]:7.2f} | {o3[k]/1e3:7.2f} {o4[k]/1e3:7.2f} {o/1e3:7.2f} | {n3[k]/1e3:7.2f} {n4[k]/1e3:7.2f} {n/1e3:7.2f} | {(o-n)/1e3:6.2f}")
print(f"{'total':9} | {S['p']:7.2f} | {'':7} {'':7} {S['o']:7.2f} | {'':7} {'':7} {S['n']:7.2f} | {S['o']-S['n']:6.2f}")
print("(profile 'GDN qkv' and 'QSA q' include the q8_1 image and, for QSA q, the BF16 indexer query; 'QSA k/v' includes norm/rope)")

# ---- STRATA_B6_MMVQ_ROWS=2 (an engine switch, bitwise the default kernels' output) from logs/r12-b6r2-all.log
b6 = parse(here / 'logs/r12-b6r2-all.log')
def window_b6(T):
    tot = collections.OrderedDict()
    def tt(shape, typ, which):
        if shape == 'attn_q' and typ == 'Q4_K':
            return tt('qkv', 'Q4_K', which) * 12288 / 10240
        if shape == 'attn_kv':
            typ = 'Q6_K'
        return b6[(shape, typ, T)][which]
    def proj(stage, shape, tensor, first):
        tot[stage] = tot.get(stage, 0.0) + sum(n * tt(shape, typ, 'old' if first else 'mm') for typ, n in fmt[tensor].items())
    proj('GDN qkv', 'qkv', 'attn_qkv.weight', True)
    proj('GDN z', 'gate', 'attn_gate.weight', False)
    proj('GDN out', 'ssm_out', 'ssm_out.weight', True)
    proj('QSA k/v', 'attn_kv', 'attn_k.weight', True)
    proj('QSA k/v', 'attn_kv', 'attn_v.weight', False)
    proj('QSA q', 'attn_q', 'attn_q.weight', False)
    proj('QSA out', 'ssm_out', 'attn_output.weight', True)
    h = b6[('head/5', 'Q6_K', T)]
    tot['head'] = 5 * h['mm'] + h['old'] - h['mm']
    return tot
b3, b4 = window_b6(3), window_b6(4)
print("\nSTRATA_B6_MMVQ_ROWS=2 (engine switch, bitwise the default), same weighting:")
S0 = S1 = 0.0
for k in b3:
    a = (0.53 * o3[k] + 0.47 * o4[k]) / 1e3
    b = (0.53 * b3[k] + 0.47 * b4[k]) / 1e3
    S0 += a; S1 += b
    print(f"{k:9} | default {a:5.2f} | B6=2 {b:5.2f} | saved {a - b:5.2f}")
print(f"{'total':9} | default {S0:5.2f} | B6=2 {S1:5.2f} | saved {S0 - S1:5.2f}")
