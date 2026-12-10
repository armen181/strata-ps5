#!/bin/bash
# n12 batch Z (13 Nov 2026): the 12-bit read with the pair layout (r38: two values per 32-bit decode step, ~38 integer
# operations per 8 values instead of ~100; a zero keeps its block verbatim - the projections hold none), and the draft
# threshold beyond 0.6.
#   xW6 (r37, control), xZh = xW6 on r38, xZ7 = xZh + --spec-min-p 0.7, xZ8 = xZh + --spec-min-p 0.8
# Interleaved (s7 6 h 7 8, s13 reversed). Exact: answers must equal (seed 7 23312b78..., seed 13 390ef457...).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
export LD_LIBRARY_PATH=/home/ps5/compat:${LD_LIBRARY_PATH}
python3 q38_serve_v2.py stop > /dev/null
PL="$(python3 -c 'import json;print(" ".join(json.load(open("/data/build/q38-variants-20261110/r37/variant.json"))["patches"]))')"
echo "== build r38 ($(date +%T))"
flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r38 $PL > /data/build/q38-n12-r38-build.log 2>&1
EXE=/data/build/q38-variants-20261110/r38/v/t5/combohc-build/strata
[ -x $EXE ] || { echo "r38 build FAILED: $(grep -m5 -i 'error:' /data/build/q38-n12-r38-build.log | cut -c1-300 | tr '\n' ' ')"; exit 1; }
echo "r38 $(date +%T) sha256 $(sha256sum $EXE | cut -c1-16)"
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xZh xW6 --exe $EXE
mk xZ7 xZh --arg=--spec-min-p=0.7
mk xZ8 xZh --arg=--spec-min-p=0.8
EL=/data/models/q38-iq3s-tune6-server/engine.log
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 280 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(tail -n 300 $EL | grep -h 'HC12\|error\|failed\|ERR' | tail -3 | cut -c1-240 | tr '\n' ' ')"; return; }
  h12=$(tail -n 300 $EL | grep -h 'STRATA_PS5_HC12=1' | cut -c1-200 | tr '\n' ' ')
  lab=n12z-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  gw=$(grep -oE "GPU-reach wait [0-9.]+ \+ per-layer host [0-9.]+" checks/$lab.engine.log 2>/dev/null | tail -1)
  acc=$(grep -h -oE "drafts accepted [0-9]+ of [0-9]+" checks/$lab.engine.log 2>/dev/null | tail -1)
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w | $gw | $acc"
  [ "$name" = xZh ] && [ "$s" = 7 ] && echo "   $h12"
}
for a in xW6 xZh xZ7 xZ8; do run $a 7; done
for a in xZ8 xZ7 xZh xW6; do run $a 13; done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xW6}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xW6})"
echo "BATCH-Z-DONE $(date +%H:%M:%S)"
