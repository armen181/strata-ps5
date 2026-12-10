#!/bin/bash
# n12 batch AA (13 Nov 2026): the bonus token's layer-0 experts read while the drafter runs (patch bonus-ahead).
# r39 = r38 + bonus-ahead.  xAc = $BASE on r39 (control, the variable unset); xA6 / xAx = + STRATA_PS5_BONUS_AHEAD=6 / 10.
# Interleaved (s7 c 6 x, s13 x 6 c). Exact: answers must equal (seed 7 23312b78..., seed 13 390ef457...).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
export LD_LIBRARY_PATH=/home/ps5/compat:${LD_LIBRARY_PATH}
B=${BASE:?set BASE}
python3 q38_serve_v2.py stop > /dev/null
PL="$(python3 -c 'import json;print(" ".join(json.load(open("/data/build/q38-variants-20261110/r38/variant.json"))["patches"]))') bonus-ahead"
echo "== build r39 ($(date +%T))"
flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r39 $PL > /data/build/q38-n12-r39-build.log 2>&1
EXE=/data/build/q38-variants-20261110/r39/v/t5/combohc-build/strata
[ -x $EXE ] || { echo "r39 build FAILED: $(grep -m5 -i 'error:' /data/build/q38-n12-r39-build.log | cut -c1-300 | tr '\n' ' ')"; exit 1; }
echo "r39 $(date +%T) sha256 $(sha256sum $EXE | cut -c1-16)"
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xAc $B --exe $EXE
mk xA6 xAc --env STRATA_PS5_BONUS_AHEAD=6
mk xAx xAc --env STRATA_PS5_BONUS_AHEAD=10
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 280 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED"; return; }
  lab=n12a-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  gw=$(grep -oE "GPU-reach wait [0-9.]+ \+ per-layer host [0-9.]+" checks/$lab.engine.log 2>/dev/null | tail -1)
  acc=$(grep -h -oE "drafts accepted [0-9]+ of [0-9]+" checks/$lab.engine.log 2>/dev/null | tail -1)
  ba=$(grep -h "bonus-ahead: 300" checks/$lab.engine.log 2>/dev/null | cut -c1-160)
  ra=$(grep -h "pred ahead: 300 windows" checks/$lab.engine.log 2>/dev/null | grep -oE "reads=[0-9]+ \([0-9.]+ per window|used=[0-9]+ \([0-9.]+ of" | tr '\n' ' ')
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w | $gw | $acc | $ra"
  [ -n "$ba" ] && echo "   $ba"
}
for a in xAc xA6 xAx; do run $a 7; done
for a in xAx xA6 xAc; do run $a 13; done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-$B}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-$B})"
echo "BATCH-AA-DONE $(date +%H:%M:%S)"
