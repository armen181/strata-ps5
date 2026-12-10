#!/bin/bash
# n12 batch O (12 Nov 2026): the chosen exact config (FINAL, with ring 128) at 64K and 120K prompts (16 tokens) for
# the layer-major admission and the RAM floor, then the LAN server on it.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
F=${FINAL:?set FINAL}
run() { SEEDS=7 TOKENS=16 FIX=$2 QC_TIMEOUT=1500 QC_INNER=1450 ./q38_arms.sh $1.json "n12o-$1 " > /dev/null 2>&1
  f=checks/n12o-$1-$2-16-s7
  echo "$1 $2: $(grep -h 'layer-major off\|strata prefill: layer-major (layers' $f.engine.log | cut -c1-110 | head -1) | hot $(grep -h -o '\-> [0-9]* MiB' $f.engine.log | head -1) | $(python3 -c "import json;d=json.load(open('$f.json'));s=d.get('summary',d);r=d.get('result',d);print('prefill',s.get('prefill_tps'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'err',r.get('error'))")"; }
run $F p64k
run $F p120k
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/$F.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted ($F)"
echo "BATCH-O-DONE $(date +%H:%M:%S)"
