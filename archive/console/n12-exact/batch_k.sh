#!/bin/bash
# n12 batch K (12 Nov 2026): long-prompt safety of the decode/prefill changes. 16-token runs, seed 7.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
mk() { [ -e $1.json ] || python3 q38_make_config.py xJ.json $1.json "${@:2}" > /dev/null; }
mk xK64a --unset-env STRATA_STAGER_RING
mk xK64b --env STRATA_STAGER_RING=128
mk xK120 --unset-env STRATA_STAGER_RING --unset-env STRATA_PS5_HOT_ADAPT_FLOOR_MIB --unset-env STRATA_PS5_HOT_FLOOR_MIB
run() { SEEDS=7 TOKENS=16 FIX=$2 QC_TIMEOUT=1500 QC_INNER=1450 ./q38_arms.sh $1.json "n12k-$1 " > /dev/null 2>&1
  f=checks/n12k-$1-$2-16-s7
  echo "$1 $2: $(grep -h 'layer-major off\|strata prefill: layer-major (layers' $f.engine.log | cut -c1-110 | head -1) | hot $(grep -h -o '\-> [0-9]* MiB' $f.engine.log | head -1) | $(python3 -c "import json;d=json.load(open('$f.json'));s=d.get('summary',d);r=d.get('result',d);print('prefill',s.get('prefill_tps'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'err',r.get('error'))")"; }
run xK64a p64k
run xK64b p64k
run xK120 p120k
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/xJ.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (xJ)"
echo "BATCH-K-DONE $(date +%H:%M:%S)"
