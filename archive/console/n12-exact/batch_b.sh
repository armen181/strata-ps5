#!/bin/bash
# n12 batch B (12 Nov 2026): the exact config on r23 (slot fix), quality harness on every item, speed, and a
# prefill check of GPU_MAX_HW_QUEUES. Run on the console from the rebuild folder; holds the bench lock per step.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
R23=/data/build/q38-variants-20261110/r23/v/t5/combohc-build/strata
X="--env STRATA_ROUTE_TAIL_SKIP=0 --unset-env STRATA_PS5_VERIFY_ECAP --unset-env STRATA_PS5_ECAP_RANK_FOLD"
[ -e xE.json ] || python3 q38_make_config.py t06-c-keep.json xE.json --exe $R23 $X --env STRATA_PS5_HOT_LARGE_EXTRA=64 > /dev/null
python3 q38_serve_v2.py stop > /dev/null
echo "== TF R0c $(date +%H:%M:%S)"
flock -w 900 /data/bench/bench.lock python3 q38_quality2.py tf TF-R0c --config "$PWD/xE.json" --set tfs 2>&1 | grep -v "rows in"
python3 q38_quality2.py tf-compare tfs TF-R0a TF-R0c 2>&1 | head -4
echo "== speed $(date +%H:%M:%S)"
SEEDS="7 13" ./q38_arms.sh xE.json "n12xe "
echo "== prefill queues $(date +%H:%M:%S)"
SEEDS=7 TOKENS=16 ./q38_arms.sh xE.json "n12q1 " "n12q2 --env GPU_MAX_HW_QUEUES=2" "n12q4 --env GPU_MAX_HW_QUEUES=4"
for q in q1 q2 q4; do grep -h "prefill timing (layer-major)" checks/n12$q-p8k-16-s7.engine.log | head -1 | cut -c1-400; done
python3 q38_serve_v2.py stop > /dev/null
echo "BATCH-B-DONE $(date +%H:%M:%S)"
