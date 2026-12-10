#!/bin/bash
# n12 batch C (12 Nov 2026): exact config on r24 (spill pool), quality harness on every item, the full comparison,
# exact speed, and the prefill gain of the header fold. Run from the rebuild folder.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
R24=/data/build/q38-variants-20261110/r24/v/t5/combohc-build/strata
X="--env STRATA_ROUTE_TAIL_SKIP=0 --unset-env STRATA_PS5_VERIFY_ECAP --unset-env STRATA_PS5_ECAP_RANK_FOLD"
[ -e xS.json ] || python3 q38_make_config.py t06-c-keep.json xS.json --exe $R24 $X --env STRATA_PS5_SPILL_POOL=16 > /dev/null
python3 q38_serve_v2.py stop > /dev/null
echo "== TF R0d $(date +%H:%M:%S)"
flock -w 900 /data/bench/bench.lock python3 q38_quality2.py tf TF-R0d --config "$PWD/xS.json" --set tfs 2>&1 | grep -v "rows in"
python3 -c "import json;d=json.load(open('quality2/tf/TF-R0d/done.json'));print({k:v['ok'] for k,v in d.items()})"
grep -h "spill" quality2/tf/TF-R0d/engine.stderr.txt | head -5
for c in R0a L E T; do echo "######## R0d vs $c"; python3 q38_quality2.py tf-compare tfs TF-R0d TF-$c 2>&1 | sed -n 3,20p; done
echo "== speed $(date +%H:%M:%S)"
SEEDS="7 13" ./q38_arms.sh xS.json "n12xs "
grep -h "spill" checks/n12xs-p8k-1000-s*.engine.log | head -4
echo "== prefill fold $(date +%H:%M:%S)"
SEEDS=7 TOKENS=16 ./q38_arms.sh xS.json "n12f0 " "n12f1 --env STRATA_PS5_TURN_FOLD=1" \
    "n12r128 --env STRATA_STAGER_RING=128" "n12r256 --env STRATA_STAGER_RING=256" \
    "n12r256f --env STRATA_STAGER_RING=256 --env STRATA_PS5_TURN_FOLD=1"
for q in f0 f1 r128 r256 r256f; do echo "-- $q"; grep -h "prefill timing\|strata prefill: layer-major (layers" checks/n12$q-p8k-16-s7.engine.log | cut -c1-230;
    grep -h "strata prefill: layer-major (layers" checks/n12$q-p8k-16-s7.engine.log | grep -o "host:.*" | cut -c1-200; done
python3 q38_serve_v2.py stop > /dev/null
echo "BATCH-C-DONE $(date +%H:%M:%S)"
