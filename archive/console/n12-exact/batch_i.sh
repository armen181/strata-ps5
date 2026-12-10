#!/bin/bash
# n12 batch I (12 Nov 2026): r27 = r24 + cache-shape (spec 02) + hot-dev-margin (n12); exact decode, 4 arms x 2 seeds.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
restart() { python3 q38_serve_v2.py stop > /dev/null; Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/xG.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (xG)"; }
python3 q38_serve_v2.py stop > /dev/null
P="$(python3 -c "import json;print(' '.join(json.load(open('/data/build/q38-variants-20261110/r24/variant.json'))['patches']))") cache-shape hot-dev-margin"
echo "patches: $P"
B=/data/build/q38-variants-20261110/r27/v/t5/combohc-build/strata
if [ ! -x $B ]; then
  flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b \
      python3 q38_variant_build.py r27 $P > /data/build/q38-variant-r27.log 2>&1 || { echo "BUILD FAILED"; grep -E "anchor|rror:" /data/build/q38-variant-r27.log | head -5; restart; echo BATCH-I-DONE; exit 1; }
fi
grep -E '"sha256"' /data/build/q38-variant-r27.log | tail -1
python3 q38_make_config.py xG.json xI.json --exe $B > /dev/null
BIG="--env STRATA_PS5_HOT_DEV_MARGIN_MIB=off --env STRATA_PS5_GTT_LIMIT_MIB=7150 --env STRATA_PS5_HOT_ADAPT_FLOOR_MIB=768 --env STRATA_PS5_HOT_FLOOR_MIB=768"
SEEDS="7 13" ./q38_arms.sh xI.json "n12i0 " "n12i1 --env STRATA_PS5_CF_SHAPE=2" "n12i2 $BIG" "n12i3 --env STRATA_PS5_CF_SHAPE=2 $BIG"
for a in i0 i1 i2 i3; do for s in 7 13; do f=checks/n12$a-p8k-1000-s$s; echo "$a s$s: $(grep -h 'hot extension sized\|adaptive hot extension\|hot extension admitted\|policy: STRATA_PS5_CF_SHAPE\|refused' $f.engine.log | grep -o 'sized to [0-9]* MiB\|-> [0-9]* MiB\|admitted: [0-9]* slots\|CF_SHAPE=2\|refused[^;]*' | tr '\n' ' ') min_avail=$(python3 -c "import json;d=json.load(open('$f.json'));s=d.get('summary',d);r=d.get('result',d);print(s.get('min_available'), (r.get('answer_sha256') or '')[:12])")"; done; done
restart
echo "BATCH-I-DONE $(date +%H:%M:%S)"
