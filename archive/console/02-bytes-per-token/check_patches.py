#!/usr/bin/env python3
"""Check the Spec 02 patches against the r9 sources, without the console (CPU only, ~1 minute).

  python3 check_patches.py [--work DIR]

1. Applies route-trace, route-trace-w, hot-adaptive and cache-shape in that order (after the r9 list, as
   q38_variant_build.py would) to copies of ps5/engine-src/r9 files, asserting that every old text occurs exactly once
   at its turn; prints the r9 line of each anchor.
2. Compiles the recorder core (RT_CORE, with the route-trace-w addition) in a stand-alone test with the r9
   demand_slots.hpp, writes a trace and reads it back with bpt_trace.read_rtr1 (round trip).
3. Compiles bpt_replay.cpp against the PATCHED demand_slots.hpp and replays the d3 trace with STRATA_PS5_CF_SHAPE
   unset (must equal the unpatched header and the Python model) and =2 (must equal Python cf-pow-2 with delta 0.5).
Exit 0 when everything passes.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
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
import bpt_patch  # noqa: E402
import bpt_sim as bs  # noqa: E402
import bpt_trace as bt  # noqa: E402

REPO = _repo_root()
R9 = REPO / 'ps5/engine-src/r9'
ORDER = ['route-trace', 'route-trace-w', 'hot-adaptive', 'cache-shape']


def apply_all(work):
    texts, original, report = {}, {}, []
    for name in ORDER:
        for key, edits in bpt_patch.PATCHES[name]['edits']:
            if key not in texts:
                texts[key] = original[key] = (R9 / key).read_text()
            for edit in edits:
                old, new = edit[0], edit[1]
                want = edit[2] if len(edit) > 2 else 1
                n = texts[key].count(old)
                line = original[key][:original[key].find(old)].count('\n') + 1 if old in original[key] else None
                report.append(dict(patch=name, file=key, count=n, r9_line=line, anchor=old.splitlines()[0][:90]))
                if n != want:
                    raise SystemExit(f'FAIL {name}: {key}: anchor found {n} times, want {want}: {old[:120]!r}')
                texts[key] = texts[key].replace(old, new)
    for key, text in texts.items():
        out = work / key
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
    return report


TEST_MAIN = r'''
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "strata/core/demand_slots.hpp"
namespace strata::core {
int tail_skip_rank() { return 6; }
static float g_test_w[40];
static const int32_t* g_test_ids = nullptr;
const float* ps5_route_weights(const int32_t* ids) { return ids == g_test_ids ? g_test_w : nullptr; }
@CORE@
}  // namespace strata::core
using namespace strata::core;
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    setenv("STRATA_PS5_ROUTE_TRACE", argv[1], 1);
    setenv("STRATA_PS5_ROUTE_TRACE_W", "1", 1);
    setenv("STRATA_PS5_VERIFY_ECAP", "16", 1);
    std::vector<uint64_t> blob(48, 2046400), offsets(48 * 512, UINT64_MAX), sizes(48 * 512, 0);
    offsets[5] = 0; sizes[5] = 2046400; offsets[700] = 2046400; sizes[700] = 2046400;
    detail::DemandSlots s;
    if (!s.init(offsets, sizes, 2 * 2046400)) return 3;
    if (!ps5_rt_on() || !ps5_rt_open(blob.data(), 48, 512)) return 4;
    ps5_rt_request(true);
    ps5_rt_snapshot(s, 0);
    ps5_rt_window();
    int32_t rows[20];
    for (int i = 0; i < 20; ++i) rows[i] = (i * 37) % 512;
    for (int i = 0; i < 20; ++i) g_test_w[i] = 0.05f * (float) (i % 10);
    g_test_ids = rows;
    ps5_rt_rows(rows, 2, 10);
    const int32_t experts[3] = {0, 37, 74};
    const uint8_t st[3] = {0, 1, 4};
    const uint16_t vic[3] = {0xFFFF, 700, 0xFFFF};
    ps5_rt_layer(1, 512, experts, 3, st, vic);
    ps5_rt_rows(nullptr, 0, 0);
    const int32_t cand[5] = {9, 8, 7, 6, 5};
    const uint16_t res[2] = {1033, 1032}, rv[2] = {5, 0xFFFF};
    ps5_rt_ahead(2, 4, cand, 5, res, rv, 2);
    ps5_rt_ahead_done(2, true, 812);
    ps5_rt_window();
    ps5_rt_snapshot(s, 1);
    ps5_rt_window();
    rt_flush();
    std::fclose(g_rt.f);
    return 0;
}
'''


def roundtrip(work, cc):
    core = bpt_patch.RT_CORE
    for old, new in bpt_patch.PATCHES['route-trace-w']['edits'][1][1]:
        assert core.count(old) == 1, old[:60]
        core = core.replace(old, new)
    src = work / 'rt_test.cpp'
    src.write_text(TEST_MAIN.replace('@CORE@', core))
    exe = work / 'rt_test'
    subprocess.run([cc, '-std=c++20', '-O1', '-Wall', '-Wextra', '-Werror', '-I',
                    str(R9 / 'v/t5/tail-build/include'), str(src), '-o', str(exe)], check=True)
    trace = work / 'rt_test.rtr1'
    if trace.exists():
        trace.unlink()
    subprocess.run([str(exe), str(trace)], check=True)
    tr = bt.read_rtr1(trace)
    w0 = tr.windows[0]
    L = w0.layers[0]
    checks = {
        'header tail_rank 6, ecap 16, 48 blob sizes': tr.tail_rank == 6 and tr.ecap == 16 and len(tr.blob_bytes) == 48,
        'three windows, phases 0 0 1': [w.phase for w in tr.windows] == [0, 0, 1],
        'two snapshots of 2 slots, owners 5 and 700': [s[1] for s in tr.snapshots] == [[(2046400, 5), (2046400, 700)]] * 2,
        'layer 1 rows': L.layer == 1 and L.rows == [[(i * 37) % 512 for i in range(10)], [(i * 37) % 512 for i in range(10, 20)]],
        'demand keys, statuses, victims': L.status == {512: 0, 549: 1, 586: 4} and L.victims == {549: 700},
        'read-ahead record': w0.ahead.get(2) == (4, [9, 8, 7, 6, 5], [(1033, 5), (1032, None)]),
        # header 208, Q 6, S 18, W 6, L 60, w 43, A 24, a 7, W 6, S 18, W 6
        'exact file size (402 bytes)': trace.stat().st_size == 402,
    }
    return checks, trace.stat().st_size


def replay(work, cc):
    hdr_dir = work / 'v/t5/tail-build/include'
    exe_new, exe_old = work / 'replay_patched', work / 'replay_r9'
    for exe, inc, extra in ((exe_new, hdr_dir, []), (exe_old, R9 / 'v/t5/tail-build/include', [])):
        subprocess.run([cc, '-std=c++20', '-O2', '-Wall', '-Wextra', '-I', str(inc)] + extra +
                       [str(HERE / 'bpt_replay.cpp'), '-o', str(exe)], check=True)
    r4 = REPO / 'ps5/results/q38-iq3s-tune4-2026-11-06'
    tr = bt.read_predtsv(REPO / 'ps5/improvement-specs-2026-11-11/src/data/gpu-pred.tsv')
    blob = bt.read_layout(r4 / 'native-experts-source.txt')
    prof = bt.read_profile(r4 / 'expert-profile-source.bin')
    slots, gpu = bt.build_slots(prof, blob, 3.9, 768)
    tr.gpu_keys = gpu
    fx = work / 'fixture-d3-3.9-768-ra4.txt'
    bs.export_fixture(tr, slots, blob, fx, ra_limit=4)
    env = dict(os.environ, STRATA_PS5_DECODE_HOT_MIB='768', STRATA_PS5_DEMAND_BESTFIT='1')
    out = {}
    for label, exe, shape in (('r9', exe_old, None), ('patched-unset', exe_new, None), ('patched-shape2', exe_new, '2')):
        e = dict(env)
        if shape:
            e['STRATA_PS5_CF_SHAPE'] = shape
        out[label] = json.loads(subprocess.run([str(exe), str(fx)], capture_output=True, text=True, env=e,
                                               check=True).stdout)
    py = bs.run(tr, slots, blob, 'cf', ra_limit=4)
    orig = bs.Sim.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        self.delta = 0.5
    bs.Sim.__init__ = init
    try:
        py2 = bs.run(tr, slots, blob, 'cf', ra_limit=4, power=2.0)
    finally:
        bs.Sim.__init__ = orig
    keys = ('demand_reads', 'ra_reads', 'hits', 'victims_hash')
    checks = {
        'patched header, variable unset == r9 header': all(out['r9'][k] == out['patched-unset'][k] for k in keys),
        'r9 header == Python cf': all(out['r9'][k] == py[k] for k in keys),
        'patched header, STRATA_PS5_CF_SHAPE=2 == Python (count-0.5)/age^2': all(out['patched-shape2'][k] == py2[k] for k in keys),
    }
    return checks, out, dict(cf=py['demand_reads'] + py['ra_reads'], shape2=py2['demand_reads'] + py2['ra_reads'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--r9', default=None, help='the patched r9 variant (ps5/engine-src/r9 by default)')
    ap.add_argument('--work', default=None)
    ap.add_argument('--cc', default=shutil.which('g++') or 'g++')
    a = ap.parse_args()
    if a.r9 is not None:
        global R9
        R9 = Path(a.r9)
    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix='bpt-check-'))
    work.mkdir(parents=True, exist_ok=True)
    report = apply_all(work)
    for r in report:
        print(f"anchor ok  {r['patch']:13s} {r['file']:45s} r9 line {r['r9_line']}  {r['anchor']}")
    ok = True
    checks, size = roundtrip(work, a.cc)
    for k, v in checks.items():
        print(('PASS ' if v else 'FAIL ') + 'recorder round trip: ' + k)
        ok &= v
    checks, out, totals = replay(work, a.cc)
    for k, v in checks.items():
        print(('PASS ' if v else 'FAIL ') + 'replay: ' + k)
        ok &= v
    print('replay counters:', json.dumps(out))
    print(f"total reads d3 3.9+768 ra4: cf {totals['cf']}, CF_SHAPE=2 {totals['shape2']} "
          f"({100 * (totals['shape2'] / totals['cf'] - 1):+.2f}%)")
    print('patched files in', work)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
