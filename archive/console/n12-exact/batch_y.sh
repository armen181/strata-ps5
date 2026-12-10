#!/bin/bash
# n12 batch Y (13 Nov 2026): where the 12-bit read's GPU time goes. STRATA_VERIFY_PROFILE=1 (+ STRATA_PS5_LF_PROF=1) on
# the bf16 read (xVc, r36) and the 12-bit read (xWn, r37), seed 7, 300 tokens: the per-stage GPU ms per window.
# Then the kernels' register / scratch use (hcp2 vs hcp3) from the compiler.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
export LD_LIBRARY_PATH=/home/ps5/compat:${LD_LIBRARY_PATH}
python3 q38_serve_v2.py stop > /dev/null
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xYb xVc --env STRATA_VERIFY_PROFILE=1 --env STRATA_PS5_LF_PROF=1
mk xYh xWn --env STRATA_VERIFY_PROFILE=1 --env STRATA_PS5_LF_PROF=1
for a in xYb xYh; do
  python3 q38_serve_v2.py stop > /dev/null
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$a.json --wait 280 2>&1 | grep -q load_seconds || { echo "$a: START FAILED"; continue; }
  lab=n12y-$a-p8k-300-s7
  flock -w 900 /data/bench/bench.lock timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 300 --seed 7 --timeout 260 > /dev/null 2>&1
  echo "== $a"
  grep -h "decode GPU stages\|decode timing\|lf split" checks/$lab.engine.log | cut -c1-900
done
python3 q38_serve_v2.py stop > /dev/null
D=/data/build/q38-variants-20261110/r37/v/t5/ecap-rank-build
CMD=$(python3 -c "
import json; v=json.load(open('/data/build/q38-variants-20261110/r37/variant.json'))
c=[c for c in v['commands'] if 'ps5_hc_v2.hip' in ' '.join(c if isinstance(c,list) else [c])]
print(' '.join(c[0]) if c and isinstance(c[0],list) else (c[0] if c else ''))" 2>/dev/null)
echo "compile command found: ${CMD:0:120}"
cd $D && /opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 -I/data/build/Strata-q38-serve-20261104/include -x hip -c ps5_hc_v2.hip -o /tmp/n12y_hcv2.o -Rpass-analysis=kernel-resource-usage 2>&1 | grep -E "Function Name|VGPRs:|ScratchSize|Occupancy|SGPRs:" | grep -B1 -A3 "persist_kernelILi3ELb0E" | head -40
cd /data/build/q38-iq3s-rebuild-20261110
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xVh}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xVh})"
echo "BATCH-Y-DONE $(date +%H:%M:%S)"
