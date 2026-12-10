#!/usr/bin/env python3
"""Routing traces for the PS5 expert-cache simulator (Spec 02, round 2, 11 Nov 2026).

CPU only. Reads no model weights and talks to no GPU or console.

Three inputs become one in-memory trace (a list of Window objects):

  RTR1      the recorder of patch `route-trace` (STRATA_PS5_ROUTE_TRACE=<file>); format below
  legacy    `--dump-routing` records: int32 layer, int32 k, k int32 ids, k float32 weights (one per row)
  predtsv   the STRATA_PS5_PRED_DIAG_FILE table (gpu-pred.tsv): actual rows, live cached/read sets and the
            GPU's next-layer prediction rows (layers 1..47 only; layer 0 is not scored by the diagnostic)

RTR1 format (little endian). File header, then tagged records; a record is one tag byte + its body.
  header : b'RTR1' u16 version=1 u16 n_layers u16 n_expert u8 k u8 tail_rank u8 ecap u8 flags
           u32 blob_bytes[n_layers] u16 n_gpu, u16 gpu_keys[n_gpu]
  'Q'    : request start           u32 request, u8 freq_reset
  'S'    : slot table snapshot     u8 reason (0 request start, 1 hot extension admitted, 2 released), u32 n_slots,
                                   then n_slots x (u32 capacity, u16 owner_key or 0xFFFF)
  'W'    : window start            u32 window, u8 phase (255: unknown; the reader marks windows after a reason-1
                                   snapshot as decode, earlier ones of the request as prompt tail)
  'L'    : one layer of a window   u8 layer, u8 n_tok, u16 ids[n_tok*k] (rank order, after ECAP),
                                   u16 n_demand, n_demand x (u16 key, u8 status, u16 victim or 0xFFFF)
           status: 0 hit, 1 read (miss), 2 joined (read-ahead in flight), 3 spill, 4 hit on a landed read-ahead
  'A'    : read-ahead reservation  u8 layer, u8 limit, u16 n_cand, u16 cand[n_cand] (expert ids, pa order),
                                   u8 n_res, n_res x (u16 key, u16 victim or 0xFFFF)
  'a'    : read-ahead completion   u8 layer, u8 ok, u32 microseconds
  'w'    : weights of the last 'L' u8 layer, u8 n_tok, u16 weight_x10000[n_tok*k] (optional: STRATA_PS5_ROUTE_TRACE_W)
A key is layer * n_expert + expert. 0xFFFF means none.
"""
import csv
import struct
from dataclasses import dataclass, field
from pathlib import Path

NONE16 = 0xFFFF
N_LAYERS, N_EXPERT, K = 48, 512, 10


@dataclass
class Layer:
    layer: int
    rows: list                      # list of rows, each a list of k expert ids in rank order (after ECAP)
    status: dict = None             # optional live status per key: 0 hit, 1 read, 2 joined, 3 spill, 4 hit-ahead
    victims: dict = None            # optional live victim per read key
    pred_cand: list = None          # optional ordered read-ahead candidates (expert ids) for this layer
    pred_rows: list = None          # optional raw predicted rows [(id, weight), ...] per row
    live_cached: set = None         # optional live cached set (predtsv), expert ids
    live_read: set = None           # optional live read set (predtsv), expert ids
    ahead: list = None              # optional live read-ahead reservations [(key, victim)]


@dataclass
class Window:
    index: int
    phase: int = 1                  # 0 prompt tail, 1 decode
    layers: list = field(default_factory=list)
    request: int = 0
    ahead: dict = field(default_factory=dict)   # layer -> (limit, candidates, [(key, victim)]) from RTR1 'A'


@dataclass
class Trace:
    windows: list
    blob_bytes: list = None
    gpu_keys: set = field(default_factory=set)
    tail_rank: int = 6
    ecap: int = 16
    snapshots: list = field(default_factory=list)   # [(window index it precedes, [(capacity, owner_key or -1)])]
    source: str = ''
    has_layer0: bool = True


# ------------------------------------------------------------------ demand extraction (mirrors expert_source.cpp)
def demand_of(rows, layer, tail_rank=6, gpu_keys=frozenset(), n_expert=N_EXPERT):
    """The experts a layer demands from the RAM cache, in the order expert_pool_dispatch_multi builds demand_ids:
    distinct ids in entry order (row-major), minus GPU-resident ones, minus those every row routes at rank
    >= tail_rank (STRATA_ROUTE_TAIL_SKIP; with STRATA_PS5_TAIL_COLD_ONLY unset the skip ignores the RAM cache)."""
    order, minr = [], {}
    for row in rows:
        for j, e in enumerate(row):
            if e < 0 or e >= n_expert:
                continue
            if e not in minr:
                minr[e] = j
                order.append(e)
            elif j < minr[e]:
                minr[e] = j
    out = []
    for e in order:
        if layer * n_expert + e in gpu_keys:
            continue
        if tail_rank and minr[e] >= tail_rank:
            continue
        out.append(e)
    return out


def ecap_emulate(rows, cap=16, k=K):
    """Approximate STRATA_PS5_VERIFY_ECAP=cap with rank fold for a pre-ECAP trace whose weights are zero:
    row 0 is kept; the cap-k best draft entries by rank (then row, then position) are kept; the rest fold onto a
    kept id whose best rank is <= the entry's rank (the GPU kernel ranks draft entries by weight, which the
    legacy serve trace does not carry: this is the estimate E in the spec)."""
    n = len(rows) * k
    if len(rows) <= 1 or cap <= k or cap >= n:
        return [list(r) for r in rows]
    flat = [e for r in rows for e in r]
    keep = [i < k for i in range(n)]
    order = sorted(range(k, n), key=lambda i: (i % k, i // k))
    for i in order[:cap - k]:
        keep[i] = True
    kept = [flat[i] for i in range(n) if keep[i]]
    ranks = []
    for e in kept:
        ranks.append(min(i % k for i in range(n) if keep[i] and flat[i] == e))
    out, fold = list(flat), 0
    for i in range(k, n):
        if keep[i]:
            continue
        target = fold % len(kept)
        for attempt in range(len(kept)):
            c = (fold + attempt) % len(kept)
            if ranks[c] <= i % k:
                target = c
                break
        out[i] = kept[target]
        fold = target + 1
    return [out[r * k:(r + 1) * k] for r in range(len(rows))]


def pa_candidates(pred_rows, layer, gpu_keys=frozenset(), rule='rank2', minw=0.0, n_expert=N_EXPERT):
    """expert_source.cpp pa_candidates (r9 lines 3925-3957): votes 10-rank summed over rows, best rank, max weight;
    keep rank<=2 (rank2), rank<=4 (rank4), weight>=0.10 (weight10) or weight>=minw; order votes desc, best rank asc,
    id asc (minw: weight desc first)."""
    c = {}
    for row in pred_rows[:16]:
        for j, (e, w) in enumerate(row[:10]):
            if e < 0 or e >= n_expert or layer * n_expert + e in gpu_keys:
                continue
            s = c.setdefault(e, [0, 99, 0.0])
            s[0] += 10 - j
            s[1] = min(s[1], j)
            s[2] = max(s[2], w)
    keep = []
    for e, (sc, br, mw) in c.items():
        ok = mw >= minw if minw > 0 else (br <= 4 if rule == 'rank4' else mw >= 0.10 if rule == 'weight10' else br <= 2)
        if ok:
            keep.append(e)
    if minw > 0:
        keep.sort(key=lambda e: (-c[e][2], -c[e][0], c[e][1], e))
    else:
        keep.sort(key=lambda e: (-c[e][0], c[e][1], e))
    return keep


# ------------------------------------------------------------------ static inputs
def read_profile(path):
    data = Path(path).read_bytes()
    if len(data) < 24 or data[:4] != b'STRP':
        raise ValueError('missing STRP profile header')
    version, nl, ne, slots, n = struct.unpack_from('<5I', data, 4)
    if (version, nl, ne) != (1, N_LAYERS, N_EXPERT) or len(data) < 24 + 4 * n:
        raise ValueError('expected a 48 x 512 STRP v1 profile')
    return [struct.unpack_from('<HH', data, 24 + 4 * i) for i in range(n)]


def read_layout(path):
    """native-experts-source.txt: '# ...' then 'layer gu_type d_type offset blob_bytes ...' per layer."""
    sizes = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        c = line.split()
        sizes[int(c[0])] = int(c[4])
    if sorted(sizes) != list(range(N_LAYERS)):
        raise ValueError('expected 48 layer blob sizes')
    return [sizes[l] for l in range(N_LAYERS)]


def build_slots(profile, blob_bytes, base_gib, hot_mib, gpu_slots=2):
    """The demand cache's slot table at decode start (mirrors expert_source.cpp):
    base  = --resident-budget-gib filled by profile rank, skipping the GPU-held first pairs; a pair that does not fit
            is skipped and the fill continues (lines 4544-4554); DemandSlots::init orders slots by key (line 3743);
    hot   = STRATA_PS5_DECODE_HOT_MIB: capacities cycle layer 0..47 until the next one does not fit (lines 3662-3667),
            appended empty after the base slots (append_empty_region).
    Returns [(capacity, owner_key or -1)] in slot order."""
    gpu = {l * N_EXPERT + e for l, e in profile[:gpu_slots]}
    budget = int(base_gib * (1 << 30))
    at, held = 0, []
    for l, e in profile:
        key = l * N_EXPERT + e
        if key in gpu:
            continue
        b = blob_bytes[l]
        if b > budget - at:
            continue
        held.append(key)
        at += b
    held.sort()
    slots = [(blob_bytes[k // N_EXPERT], k) for k in held]
    req, actual, l = int(hot_mib) << 20, 0, 0
    while hot_mib > 0:
        n = blob_bytes[l]
        if n > req - actual:
            break
        slots.append((n, -1))
        actual += n
        l = (l + 1) % N_LAYERS
    return slots, gpu


# ------------------------------------------------------------------ readers
def read_legacy(path, ecap=None):
    """`--dump-routing` serve trace: one record per row; a layer group is consecutive records of one layer."""
    data = Path(path).read_bytes()
    groups, off = [], 0
    while off < len(data):
        layer, k = struct.unpack_from('<ii', data, off)
        off += 8
        ids = list(struct.unpack_from('<%di' % k, data, off))
        off += 8 * k
        if not groups or groups[-1][0] != layer:
            groups.append((layer, []))
        groups[-1][1].append(ids)
    windows, w = [], None
    for layer, rows in groups:
        if layer == 0 or w is None:
            w = Window(index=len(windows))
            windows.append(w)
        if ecap:
            rows = ecap_emulate(rows, ecap)
        w.layers.append(Layer(layer=layer, rows=rows))
    return Trace(windows=windows, source=str(path))


def _ids(s):
    return [int(x) for x in s.split(',') if x]


def read_predtsv(path, variant='0'):
    """STRATA_PS5_PRED_DIAG_FILE table. Layer 0 is absent (the diagnostic returns at L == 0)."""
    windows, cur = [], None
    with open(path) as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if r['variant'] != variant:
                continue
            gen, layer = int(r['gen']), int(r['layer'])
            if cur is None or cur.index != gen:
                cur = Window(index=gen)
                windows.append(cur)
            rows = [_ids(x) for x in r['actual_rows'].split('|') if x]
            pred = []
            for row in r['pred_rows'].split('|'):
                items = [x for x in row.split(',') if x]
                if items:
                    pred.append([(int(a), int(b) / 1000.0) for a, b in (it.split(':') for it in items)])
            cur.layers.append(Layer(layer=layer, rows=rows, pred_rows=pred,
                                    live_cached=set(_ids(r['cached_ids'])), live_read=set(_ids(r['read_ids']))))
    return Trace(windows=windows, source=str(path), has_layer0=False)


def read_rtr1(path):
    data = Path(path).read_bytes()
    if data[:4] != b'RTR1':
        raise ValueError('not an RTR1 trace')
    version, nl, ne, k, tail, ecap, flags = struct.unpack_from('<HHHBBBB', data, 4)
    off = 14
    blob = list(struct.unpack_from('<%dI' % nl, data, off))
    off += 4 * nl
    (n_gpu,) = struct.unpack_from('<H', data, off)
    off += 2
    gpu = set(struct.unpack_from('<%dH' % n_gpu, data, off))
    off += 2 * n_gpu
    tr = Trace(windows=[], blob_bytes=blob, gpu_keys=gpu, tail_rank=tail, ecap=ecap, source=str(path))
    w, request, last, decode_from = None, 0, None, None
    while off < len(data):
        tag = data[off:off + 1]
        off += 1
        if tag == b'Q':
            request, _reset = struct.unpack_from('<IB', data, off)
            off += 5
            decode_from = None
        elif tag == b'S':
            reason, n = struct.unpack_from('<BI', data, off)
            off += 5
            snap = []
            for _ in range(n):
                cap, owner = struct.unpack_from('<IH', data, off)
                off += 6
                snap.append((cap, -1 if owner == NONE16 else owner))
            tr.snapshots.append((len(tr.windows), snap, reason))
            if reason == 1:
                decode_from = len(tr.windows)
        elif tag == b'W':
            idx, phase = struct.unpack_from('<IB', data, off)
            off += 5
            if phase == 255:
                phase = 1 if decode_from is not None and len(tr.windows) >= decode_from else 0
            w = Window(index=idx, phase=phase, request=request)
            tr.windows.append(w)
        elif tag == b'L':
            layer, n_tok = struct.unpack_from('<BB', data, off)
            off += 2
            ids = list(struct.unpack_from('<%dH' % (n_tok * k), data, off))
            off += 2 * n_tok * k
            (nd,) = struct.unpack_from('<H', data, off)
            off += 2
            status, victims = {}, {}
            for _ in range(nd):
                key, st, vic = struct.unpack_from('<HBH', data, off)
                off += 5
                status[key] = st
                if vic != NONE16:
                    victims[key] = vic
            last = Layer(layer=layer, rows=[ids[r * k:(r + 1) * k] for r in range(n_tok)], status=status,
                         victims=victims, ahead=[])
            if w is None:
                w = Window(index=0)
                tr.windows.append(w)
            w.layers.append(last)
        elif tag == b'A':
            layer, limit, nc = struct.unpack_from('<BBH', data, off)
            off += 4
            cand = list(struct.unpack_from('<%dH' % nc, data, off))
            off += 2 * nc
            (nr,) = struct.unpack_from('<B', data, off)
            off += 1
            res = []
            for _ in range(nr):
                key, vic = struct.unpack_from('<HH', data, off)
                off += 4
                res.append((key, None if vic == NONE16 else vic))
            # the reservation precedes the layer it is for: kept per window and layer
            if w is not None:
                w.ahead[layer] = (limit, cand, res)
        elif tag == b'a':
            off += 6
        elif tag == b'w':
            layer, n_tok = struct.unpack_from('<BB', data, off)
            off += 2 + 2 * n_tok * k
        else:
            raise ValueError(f'bad tag {tag!r} at {off - 1}')
    return tr


class Rtr1Writer:
    """Python writer of the RTR1 format (used by the self-test and to convert other traces)."""

    def __init__(self, path, blob_bytes, gpu_keys=(), tail_rank=6, ecap=16, k=K):
        self.f = open(path, 'wb')
        self.k = k
        self.f.write(b'RTR1' + struct.pack('<HHHBBBB', 1, len(blob_bytes), N_EXPERT, k, tail_rank, ecap, 0))
        self.f.write(struct.pack('<%dI' % len(blob_bytes), *blob_bytes))
        g = sorted(gpu_keys)
        self.f.write(struct.pack('<H', len(g)) + struct.pack('<%dH' % len(g), *g))

    def request(self, idx, reset=1):
        self.f.write(b'Q' + struct.pack('<IB', idx, reset))

    def snapshot(self, slots, reason=0):
        self.f.write(b'S' + struct.pack('<BI', reason, len(slots)))
        for cap, owner in slots:
            self.f.write(struct.pack('<IH', cap, NONE16 if owner < 0 else owner))

    def window(self, idx, phase=255):              # 255 as the engine writes it: the reader decides prompt/decode
        self.f.write(b'W' + struct.pack('<IB', idx, phase))

    def layer(self, layer, rows, demands=()):
        flat = [e for r in rows for e in r]
        self.f.write(b'L' + struct.pack('<BB', layer, len(rows)) + struct.pack('<%dH' % len(flat), *flat))
        self.f.write(struct.pack('<H', len(demands)))
        for key, st, vic in demands:
            self.f.write(struct.pack('<HBH', key, st, NONE16 if vic is None or vic < 0 else vic))

    def ahead(self, layer, limit, cand, res):
        self.f.write(b'A' + struct.pack('<BBH', layer, limit, len(cand)) + struct.pack('<%dH' % len(cand), *cand))
        self.f.write(struct.pack('<B', len(res)))
        for key, vic in res:
            self.f.write(struct.pack('<HH', key, NONE16 if vic is None or vic < 0 else vic))

    def close(self):
        self.f.close()


def convert_to_rtr1(trace, slots, path, blob_bytes, ra_limit=4, ra_rule='rank2', tail_rank=6):
    """Write any trace as RTR1: one request, the given start slots as a reason-1 snapshot (decode starts there),
    per layer the rows, the derived demand list (status 0, outcomes unknown) and the read-ahead candidates."""
    w = Rtr1Writer(path, blob_bytes, gpu_keys=trace.gpu_keys, tail_rank=tail_rank, ecap=trace.ecap or 16)
    w.request(0, 1)
    w.snapshot(slots, reason=1)
    for i, win in enumerate(trace.windows):
        w.window(i)
        for L in win.layers:
            cand = None
            if L.pred_rows:
                cand = pa_candidates(L.pred_rows, L.layer, trace.gpu_keys, ra_rule)
            elif L.layer in win.ahead:
                cand = win.ahead[L.layer][1]
            if cand:
                w.ahead(L.layer, ra_limit, cand[:160], [])
            dem = demand_of(L.rows, L.layer, tail_rank, trace.gpu_keys)
            w.layer(L.layer, L.rows, [(L.layer * N_EXPERT + e, 0, None) for e in dem])
    w.close()


def load(path, kind=None, ecap=None):
    p = Path(path)
    kind = kind or ('rtr1' if p.read_bytes()[:4] == b'RTR1' else 'predtsv' if p.suffix == '.tsv' else 'legacy')
    if kind == 'rtr1':
        return read_rtr1(p)
    if kind == 'predtsv':
        return read_predtsv(p)
    return read_legacy(p, ecap=ecap)
