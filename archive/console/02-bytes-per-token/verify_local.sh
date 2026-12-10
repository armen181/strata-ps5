#!/bin/bash
# verify_local.sh - every Spec 02 check that needs no PS5.
#
#   bash ps5/02-bytes-per-token/verify_local.sh
#
#   1. bpt_selftest.py          8 synthetic-trace tests of the model (incl. Belady vs exhaustive search)
#   2. check_patches.py         every anchor; recorder round trip; the engine's own header replays equal to r9
#                               with STRATA_PS5_CF_SHAPE unset and to the model with =2
#   3. bpt_experiments.py       the offline results (results/experiments.json; ~2 minutes)
#   4. the four patches with spec 01's three, applied in r9 order
#   5. whole-file syntax of the patched expert_source.cpp / verify.cpp with g++ (declaration-only HIP)
set -euo pipefail
cd "$(dirname "$0")/../.."

say() { printf '\n=== %s ===\n' "$*"; }
B=ps5/02-bytes-per-token

say '1. model self-test'
python3 -I -B $B/bpt_selftest.py | tail -3

say '2. patch anchors, recorder round trip, header replay'
python3 -I -B $B/check_patches.py | rg 'PASS|FAIL|replay counters|total reads'

say '3. offline experiments'
python3 -I -B $B/bpt_experiments.py > /tmp/bpt-experiments.out 2>&1
echo "experiments: $(wc -l < $B/results/experiments.json) unpacked lines, JSON written"
python3 -I -B $B/bpt_tables.py | head -12

say '4. the four patches with spec 01, in r9 order'
python3 - <<'PY'
import importlib.util, sys
from pathlib import Path
r9 = Path('ps5/engine-src/r9')
def load(p, n):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m
mtp = load('ps5/01-gpu-drafter/mtp_draft_patch.py', 'mtp')
bpt = load('ps5/02-bytes-per-token/bpt_patch.py', 'bpt')
order = [(mtp, 'mtp-nogate'), (mtp, 'mtp-sl'), (mtp, 'mtp-hcv2'),
         (bpt, 'route-trace'), (bpt, 'route-trace-w'), (bpt, 'hot-adaptive'), (bpt, 'cache-shape')]
texts = {}
for mod, name in order:
    for key, edits in mod.PATCHES[name]['edits']:
        t = texts.setdefault(key, (r9 / key).read_text())
        for e in edits:
            old, new = e[0], e[1]
            want = e[2] if len(e) > 2 else 1
            have = t.count(old)
            assert have == want, f'{name}: {key}: found {have}, want {want}: {old[:70]!r}'
            t = t.replace(old, new)
        texts[key] = t
out = Path('/tmp/bpt-verify'); out.mkdir(exist_ok=True)
(out / 'inc').mkdir(exist_ok=True)
for k, t in texts.items():
    p = out / Path(k).name
    p.write_text(t)
    if k.endswith('.hpp'):
        (out / 'inc' / p.name).write_text(t)
print('7 PATCHES APPLY IN ORDER: OK')
PY

say '5. whole-file syntax of the patched engine code'
if [ ! -d /tmp/bpt-base/include ]; then
    mkdir -p /tmp/bpt-base
    git archive ffa80d7 include | tar -x -C /tmp/bpt-base
fi
FLAGS='-std=c++20 -fsyntax-only -w -DSTRATA_USE_HIP=1 -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_VERIFY_MAX_T=16 -D__HIP_PLATFORM_AMD__=1 -DSTRATA_VERSION="0.1.56" -Ips5/01-gpu-drafter/host_emu/syntax -I/tmp/bpt-verify/inc -Ips5/engine-src/reconstruct-base/files/include -Ips5/engine-src/r9/v/t5/tail-build/include -Ips5/engine-src/r9/v/t5/df2-loan-build/include -Ips5/engine-src/r9/v/c4/stager-build/include -Ips5/engine-src/r9/v/i1/large-hot-build/include -I/tmp/bpt-base/include -I/tmp/bpt-base/include/strata/hip_compat -Ithird_party/ggml -include /tmp/bpt-base/include/strata/hip_compat/cuda_runtime.h'
for f in /tmp/bpt-verify/expert_source.cpp /tmp/bpt-verify/verify.cpp; do
    if g++ $FLAGS "$f"; then echo "${f##*/}: SYNTAX OK"; else echo "${f##*/}: FAILED"; exit 1; fi
done

say 'ALL SPEC 02 LOCAL CHECKS PASSED'
echo 'Console steps (bpt1 build, G0-G3 brackets) are not run here: see ps5/02-bytes-per-token/RESULTS.md.'
