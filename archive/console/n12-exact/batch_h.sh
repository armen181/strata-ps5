#!/bin/bash
# n12 batch H (12 Nov 2026): r26 = r24 + route-trace (recorder, opt-in, inserted before lf-host); record exact decode
# traces (seeds 7, 13); and a config-only bigger hot extension on r24. Run from the rebuild folder.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
python3 q38_serve_v2.py stop > /dev/null
P=$(python3 -c "
import json
p=json.load(open('/data/build/q38-variants-20261110/r24/variant.json'))['patches']
i=p.index('lf-prof'); p.insert(i,'route-trace'); p[p.index('spill-pool')]='spill-pool-rt'; print(' '.join(p))")
echo "patches: $P"
if [ ! -x /data/build/q38-variants-20261110/r26/v/t5/combohc-build/strata ]; then
  flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b \
      python3 q38_variant_build.py r26 $P > /data/build/q38-variant-r26.log 2>&1 || { echo "BUILD FAILED"; grep -E "anchor|Error|error:" /data/build/q38-variant-r26.log | head -5; Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/xG.json --host 0.0.0.0 --warm > /dev/null 2>&1; echo BATCH-H-DONE; exit 1; }
fi
grep -E '"sha256"' /data/build/q38-variant-r26.log | tail -1
mkdir -p /data/build/n12-traces
R26=/data/build/q38-variants-20261110/r26/v/t5/combohc-build/strata
[ -e xT.json ] || python3 q38_make_config.py xG.json xT.json --exe $R26 --env STRATA_PS5_ROUTE_TRACE=/data/build/n12-traces/xg-%p.rtr > /dev/null
[ -e xH.json ] || python3 q38_make_config.py xG.json xH.json --env STRATA_PS5_HOT_ADAPT_FLOOR_MIB=640 --env STRATA_PS5_HOT_FLOOR_MIB=640 --env STRATA_PS5_GTT_LIMIT_MIB=7150 > /dev/null
echo "== traces $(date +%H:%M:%S)"
SEEDS="7 13" ./q38_arms.sh xT.json "n12h1 "
ls -la /data/build/n12-traces/
echo "== bigger hot extension $(date +%H:%M:%S)"
SEEDS="7 13" ./q38_arms.sh xH.json "n12h2 "
for s in 7 13; do echo "h2 s$s: $(grep -h 'hot extension sized\|adaptive hot extension\|hot extension admitted' checks/n12h2-p8k-1000-s$s.engine.log | tr '\n' ' ' | cut -c1-400)"; done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/xG.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (xG)"
echo "BATCH-H-DONE $(date +%H:%M:%S)"
