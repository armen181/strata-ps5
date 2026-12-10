#!/bin/bash
# n12 batch Q (12 Nov 2026): toward 20 t/s exact decode (user request). r31 = r30 + pred-late-qd.
#   xQc   = xP768 on r31 (control: late reads wait for flag B)
#   xQ16  = + STRATA_PS5_PRED_AHEAD_LATE_QD=16 (late reads go when <= 16 requests, i.e. 2 reads, are in flight)
#   xQ24  = + LATE_QD=24 (3 reads)
#   xQ24n4 = + LATE_QD=24 and 4 late reads
#   xQg   = xP768 + STRATA_PS5_GTT_LIMIT_MIB=7400 + floors 640 (the hot extension may grow ~130 MiB; RAM floor ~780 MiB)
# Interleaved order. Exact: answers must equal (seed 7 23312b78..., seed 13 390ef457...).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
P=$PWD/n12-exact/inflight_probe
python3 q38_serve_v2.py stop > /dev/null
PL="$(python3 -c 'import json;print(" ".join(json.load(open("/data/build/q38-variants-20261110/r30/variant.json"))["patches"]))') pred-late-qd"
echo "== build r31 ($(date +%T))"
flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r31 $PL > /data/build/q38-n12-r31-build.log 2>&1
EXE=/data/build/q38-variants-20261110/r31/v/t5/combohc-build/strata
[ -x $EXE ] || { echo "r31 build FAILED: $(tail -3 /data/build/q38-n12-r31-build.log | tr '\n' ' ')"; exit 1; }
echo "r31 $(date +%T) sha256 $(sha256sum $EXE | cut -c1-16)"
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xQc xP768 --exe $EXE
mk xQ16 xQc --env STRATA_PS5_PRED_AHEAD_LATE_QD=16
mk xQ24 xQc --env STRATA_PS5_PRED_AHEAD_LATE_QD=24
mk xQ24n4 xQc --env STRATA_PS5_PRED_AHEAD_LATE_QD=24 --env STRATA_PS5_PRED_AHEAD_LATE=4
mk xQg xQc --env STRATA_PS5_GTT_LIMIT_MIB=7400 --env STRATA_PS5_HOT_FLOOR_MIB=640 --env STRATA_PS5_HOT_ADAPT_FLOOR_MIB=640
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 200 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 180 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED"; return; }
  lab=n12q-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock sh -c "( sleep 34; $P 20 checks/$lab.inflight.txt 0 ) & timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1; wait"
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  pa=$(grep -h "pred ahead:" checks/$lab.engine.log 2>/dev/null | tail -1 | grep -oE "\([0-9.]+ per window|\([0-9.]+ of the reads\)|stale=[0-9]+" | tr '\n' ' ')
  hot=$(grep -h -oE "GTT [0-9]+ MiB -> [0-9]+ MiB" checks/$lab.engine.log 2>/dev/null | tail -1)
  st=$(python3 n12-exact/inflight_stats.py checks/$lab.inflight.txt checks/$lab.json 2>/dev/null | grep -oE "busy \(>=1 read request in flight\): [0-9.]+%|read rate while busy [0-9.]+ GB/s" | tr '\n' ' ')
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w | ra $pa | $hot | $st"
}
for a in ${ARMS7:-xQc xQ16 xQ24 xQ24n4 xQg}; do run $a 7; done
for a in ${ARMS13:-xQg xQ24n4 xQ24 xQ16 xQc}; do run $a 13; done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xP768}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xP768})"
echo "BATCH-Q-DONE $(date +%H:%M:%S)"
