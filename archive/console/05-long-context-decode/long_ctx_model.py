#!/usr/bin/env python3
"""Round-2 spec 05: the RAM and time model of decode at long context (static, no console access).

  python3 -I long_ctx_model.py            prints the tables used in 05-long-context-decode.md sections 3 and 4

Every input is labelled M (measured, with the file), C (computed from the source) or E (estimate).
Nothing here is a measurement: the outputs are estimates (E) to be checked by tasks T1/T2 of the spec.
"""

MiB = 1 << 20

# ---- KV bytes per cell (C: ffa80d7 kv_stream.cu kv_block_bytes, kv_q8.hpp KV_Q8_GROUP=64, kv_q4.hpp block_q4_0 = 18 B)
N_KV_HEADS, HEAD_DIM, PAGE = 2, 256, 4
K8V4_PER_CELL_LAYER = N_KV_HEADS * (HEAD_DIM + HEAD_DIM // 64 * 2 + HEAD_DIM // 32 * 18)       # 512+16+288 = 816
Q4Q4_PER_CELL_LAYER = N_KV_HEADS * (HEAD_DIM // 32 * 18) * 2                                  # 576
I8I8_PER_CELL_LAYER = N_KV_HEADS * (HEAD_DIM + HEAD_DIM // 64 * 2) * 2                        # 1056
DRAFTER_PER_CELL = I8I8_PER_CELL_LAYER          # the MTP ring's host copy is INT8 under --kv k8v4 (layer.cpp comment)
QSA_LAYERS = 12
B_CELL = QSA_LAYERS * K8V4_PER_CELL_LAYER + DRAFTER_PER_CELL                                  # 10,848 B
assert K8V4_PER_CELL_LAYER == 816 and B_CELL == 10848
# M check: "lazy host copy grown to 73728 cells (+593 MiB, 0.74 GiB pinned)" (g1-p64k-64.engine.log)
assert abs(73728 * B_CELL / (1 << 30) - 0.745) < 0.01
assert abs((73728 - 16384) * B_CELL / MiB - 593) < 1.0

INIT, STEP = 16384, 8192        # STRATA_KV_HOST_LAZY_INIT / _STEP defaults (lazy-kv patch)
MAX_CELLS = 131072


def pinned_cells(cells):
    """cells the lazy copy holds after growing to `cells` (rounded up to a step, at least INIT, at most MAX)"""
    c = max(INIT, (cells + STEP - 1) // STEP * STEP)
    return min(c, MAX_CELLS)


def kv_mib(cells):
    return pinned_cells(cells) * B_CELL / MiB


# ---- measured anchors (M) for the RAM model
# 8K decode-phase MemAvailable before the hot extension: B1536 (8K, 1,536 MiB hot) had its minimum at 930 MiB
# (round-1 spec 04 section 10), and its prefill floor is best6's 1,127-1,154 MiB, so the 930 MiB minimum is in decode.
DEC_AVAIL_8K_BEFORE_HOT = 930 + 1536            # E from M: 2,466 MiB (complement 3.9 GiB, KV 16,384 cells)
# 64K, chunked prefill (layer-major declined): request minimum 740 MiB with no hot extension admitted (spec 04 s10)
PREFILL_FLOOR_64K = 740                          # M (the minimum must be in the prefill: decode had more)
PREFILL_FLOOR_32K_LM = 840                       # M 830-850 (spec 04 s6), layer-major admitted
GUARD = 512                                      # server guard / q38_quick_check --min-available-mib
LAZY_FLOOR = 512                                 # STRATA_KV_HOST_LAZY_FLOOR_MIB default
RESERVE = 768                                    # STRATA_PS5_RAM_RESERVE_MIB in best5/best6
LM_EXTRA = 568532992 / MiB                       # M: layer-major projected additional device bytes


def dec_avail_before_hot(cells, complement_gib=3.9):
    return DEC_AVAIL_8K_BEFORE_HOT - (kv_mib(cells) - kv_mib(9256)) + (3.9 - complement_gib) * 1024


def prefill_floor_chunked(cells, complement_gib=3.9):
    return PREFILL_FLOOR_64K - (kv_mib(cells) - kv_mib(65792)) + (3.9 - complement_gib) * 1024


def hot_today(avail, size=768):
    """best6 rule: admitted only if avail >= size + RESERVE (else refused; HOT_FALLBACK retries 768)"""
    if avail >= size + RESERVE:
        return size
    if size > 768 and avail >= 768 + RESERVE:
        return 768
    return 0


def hot_adapt(avail, kv_future_mib, max_mib, floor=1024):
    """C1 rule (STRATA_PS5_HOT_ADAPT=1): what fits above the floor after the request's remaining KV, 32 MiB steps"""
    size = int((avail - floor - kv_future_mib) // 32 * 32)
    size = min(size, max_mib)
    return size if size >= 256 else 0


def ram_table():
    rows = []
    for name, prompt in (('8K', 8192), ('32K', 32768), ('64K', 65536), ('100K', 100000), ('120K', 120000),
                         ('126K', 126000)):
        cells = prompt + 1000 + 64
        kv = kv_mib(prompt + 256)
        row = dict(ctx=name, cells=pinned_cells(prompt + 256), kv_mib=round(kv))
        for prof, comp, hmax in (('best6', 3.9, 768), ('L34', 3.4, 1792), ('L30', 3.0, 2304)):
            pf = prefill_floor_chunked(prompt + 256, comp)
            da = dec_avail_before_hot(cells, comp)
            hot = hot_today(da) if prof == 'best6' else hot_adapt(da, kv_mib(cells) - kv_mib(prompt + 256), hmax)
            row[prof] = dict(prefill_floor=round(pf), dec_before_hot=round(da), hot=hot,
                             cache_gib=round(comp + hot / 1024 * 805017600 / (768 * MiB), 2),
                             dec_avail=round(da - hot))
        rows.append(row)
    return rows


# ---- time model (round-2 README section 4)
MS_PER_MB = 0.173                                # M (report 07): 90% of 1 / 5.16 GB/s
W8K, TAU8K = 84.3, 3.0                           # M: best6 35.6 t/s at ~3.0 tokens/window -> 84.3 ms/window
QSA_8K = dict(scores_topk=0.44, resolve=0.21, attention=1.39)   # M best3-prof (345 windows, T 3.45)


def qsa_growth(cells):
    """E: extra ms/window of the context-dependent QSA work over 8K (low, high)"""
    blocks = cells / 4
    b8 = 9256 / 4
    # scorer: keys once per window per layer at ~400 GB/s (512 B a block) + per (block,row) shuffle work (3x the bytes)
    sc_lo = (blocks - b8) * 512 / 400e9 * 1e3 * 12
    sc_hi = sc_lo * 3
    # one-CTA radix top-k per row: per pass ~ (blocks/1024) keys a thread; 4 passes; LDS atomics 2-8 cycles each
    tk_lo = (blocks - b8) / 1024 * 4 * 2 / 2.0e9 * 1e3 * 12 * 16     # 16: ~16 cycles a key incl. load+compare
    tk_hi = tk_lo * 4
    rs_lo, rs_hi = (0.03, 0.1) if cells > 16384 else (0.0, 0.0)
    rs_lo, rs_hi = rs_lo * min(cells / 65536, 2), rs_hi * min(cells / 65536, 2)
    return sc_lo + tk_lo + rs_lo, sc_hi + tk_hi + rs_hi


def main():
    print(f'KV bytes per cell: K8V4 {K8V4_PER_CELL_LAYER} B/layer, all layers + drafter {B_CELL} B; '
          f'Q4/Q4 {Q4Q4_PER_CELL_LAYER}, INT8/INT8 {I8I8_PER_CELL_LAYER}')
    print('\nKV pinned (MiB) at a prompt of N tokens (+256 at admission):')
    for n in (8192, 16384, 32768, 65536, 100000, 120000, 126000, 131072 - 256):
        print(f'  {n:>7} -> {pinned_cells(n + 256):>7} cells  {kv_mib(n + 256):7.0f} MiB'
              f'   (Q4/Q4: {pinned_cells(n + 256) * (12 * Q4Q4_PER_CELL_LAYER + DRAFTER_PER_CELL) / MiB:6.0f},'
              f' INT8/INT8: {pinned_cells(n + 256) * (12 * I8I8_PER_CELL_LAYER + DRAFTER_PER_CELL) / MiB:6.0f})')
    print('\nRAM model (E), MiB; prefill floor = chunked prefill minimum; guard 512:')
    for r in ram_table():
        line = f"  {r['ctx']:>5} cells {r['cells']:>6} KV {r['kv_mib']:>5}"
        for p in ('best6', 'L34', 'L30'):
            v = r[p]
            line += (f" | {p}: floor {v['prefill_floor']:>5} dec-before-hot {v['dec_before_hot']:>5} hot {v['hot']:>5}"
                     f" cache {v['cache_gib']:.2f} GiB dec-avail {v['dec_avail']:>5}")
        print(line)
    print('\nAdmission-time growth (lazy-kv rule: avail >= need + 512) is checked by T2; see the spec, section 3.5.')
    print('\nQSA growth over 8K (E, ms/window, low..high):')
    for n in (32768, 65536, 100000, 131072):
        lo, hi = qsa_growth(n)
        print(f'  {n:>7} cells: +{lo:.2f} .. +{hi:.2f}')
    print('\nTime model check (E against M):')
    for name, mbtok, tau, meas in (('64K 1000 tok, hot 768 (spec04 s10)', 106.5, 3.0, 28.93),
                                    ('64K 1000 tok, 1280 refused', 117.4, 3.0, 27.74),
                                    ('32K first 64 tok (best4)', 160.2, 2.56, None),
                                    ('64K first 64 tok (g1)', 178.8, 2.46, None)):
        dmb = mbtok * tau - 108.7 * TAU8K
        lo, hi = qsa_growth(65536 if '64K' in name else 32768)
        w = W8K + dmb * MS_PER_MB + (lo + hi) / 2
        print(f'  {name}: MB/window {mbtok * tau:.0f} (8K {108.7 * TAU8K:.0f}) -> window {w:.1f} ms, '
              f'{tau / w * 1000:.2f} t/s' + (f'  measured {meas}' if meas else ''))
    print('  64K measured 28.93 t/s at tau 3.0 would need a window of', round(3.0 / 28.93 * 1000, 1), 'ms;'
          ' at an 84 ms window it needs tau', round(28.93 * 84.3 / 1000, 2))
    window_table()


def mb_of_cache(gib):
    """E: MB/token against the total cache, linear between measured points (M): 3.9 GiB 117.4 (64K, extension
    refused), 4.65 GiB ~107.6 (best6: 108.7 at 8K, 106.5 at 64K), 5.15 GiB 103.0 (best7), 5.4 GiB 101.0 (B1536)"""
    pts = [(3.9, 117.4), (4.65, 107.6), (5.15, 103.0), (5.4, 101.0)]
    if gib <= pts[0][0]:
        return pts[0][1]
    for (a, x), (b, y) in zip(pts, pts[1:]):
        if gib <= b:
            return x + (y - x) * (gib - a) / (b - a)
    return pts[-1][1]


def window_table():
    """The per-context window table of spec section 3.4 (E)"""
    qsa = {8: 0.0, 32: 0.22, 64: 0.52, 100: 0.84, 128: 1.12}          # the middle of qsa_growth()
    a2 = {64: 0.3, 100: 0.45, 128: 0.55}
    rows = [('best6', {8: 4.65, 32: 4.65, 64: 4.65, 100: 3.9, 128: 3.9}, 0.0, 0.0),
            ('L34 + A1', {8: 5.15, 32: 5.06, 64: 4.71, 100: 4.37, 128: 4.12}, 0.6, 0.0),
            ('L34 + A1 + A2', {8: 5.15, 32: 5.06, 64: 4.71, 100: 4.37, 128: 4.12}, 0.6, 1.0),
            ('the same, floor 768 at 100K+', {8: 5.15, 32: 5.06, 64: 4.71, 100: 4.62, 128: 4.37}, 0.6, 1.0)]
    w64 = 84.3 + (106.5 - 108.7) * MS_PER_MB * TAU8K + qsa[64]
    fac = 28.93 / (TAU8K / w64 * 1000)
    print(f'\nWindow per context (E), tau 3.0; in brackets scaled by {fac:.3f} to the measured 64K text:')
    for name, cache, a1, use_a2 in rows:
        line = f'  {name:30s}'
        for k in (8, 32, 64, 100, 128):
            mbt = 106.5 if (name == 'best6' and k == 64) else 108.7 if (name == 'best6' and k == 8) else mb_of_cache(cache[k])
            w = 84.3 + (mbt - 108.7) * MS_PER_MB * TAU8K + qsa[k] - a1 - a2.get(k, 0.0) * use_a2
            line += f' | {k}K {w:5.1f} ms {TAU8K / w * 1000:4.1f} t/s ({TAU8K / w * 1000 * fac:4.1f})'
        print(line)


if __name__ == '__main__':
    main()
