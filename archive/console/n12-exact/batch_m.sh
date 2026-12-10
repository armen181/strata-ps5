#!/bin/bash
# n12 batch M (12 Nov 2026): read-ahead that covers every predicted expert, exact decode. Batch L measured the SSD
# idle 17.8% of a window (one ~0.6 ms gap per layer) while the rank-0..2 read-ahead covers 21% of the misses at most.
#   xM1 = BASE + STRATA_PS5_PRED_AHEAD=8 + STRATA_PS5_PRED_AHEAD_MINW=1 (every predicted top-10 expert, heaviest first)
#   xM2 = xM1 + STRATA_PS5_PRED_AHEAD_ISSUE=afterB (issued when the layer's own reads have landed)
#   r28 = r27 + pred-limit16; xM3 = xM1 on r28 with PRED_AHEAD=12; xM4 = with 16
#   (20:09: xM1 lost (68% of its reads used, +25% bytes), so xM3/xM4 were pre-made on the console from xL1
#   instead: rank 0-4 rule, PRED_AHEAD=12 / 16 on r28; mk() keeps an existing config)
# Exact: every arm's answers must equal the control's (read-ahead never changes the arithmetic).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
BASE=${BASE:-xJ}
P=$PWD/n12-exact/inflight_probe
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 200 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 180 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED"; return; }
  lab=n12m-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock sh -c "( sleep 34; $P 20 checks/$lab.inflight.txt 0 ) & timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1; wait"
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window = .{0,120}" checks/$lab.engine.log 2>/dev/null | tail -1)
  pa=$(grep -h "pred ahead:" checks/$lab.engine.log 2>/dev/null | tail -1 | grep -oE "reads=[0-9]+ \([0-9.]+ per window[^)]*\) used=[0-9]+ \([0-9.]+ of the reads\)")
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'MB/tok',s.get('decode_mb_per_tok'),'GB/s',s.get('decode_read_gbs'),'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w | $pa"
  python3 n12-exact/inflight_stats.py checks/$lab.inflight.txt checks/$lab.json 2>&1 | sed 's/^/    /'
}
mk xM1 $BASE --env STRATA_PS5_PRED_AHEAD=8 --env STRATA_PS5_PRED_AHEAD_MINW=1
mk xM2 xM1 --env STRATA_PS5_PRED_AHEAD_ISSUE=afterB
run xM1 7; run xM1 13; run xM2 7; run xM2 13
python3 q38_serve_v2.py stop > /dev/null
echo "== hipMalloc rounding (server stopped): $(flock -w 900 /data/bench/bench.lock env LD_LIBRARY_PATH=/home/ps5/compat:/opt/rocm/lib n12-exact/alloc_round 300 2>&1 | tr '\n' ' ')"
PL="$(python3 -c 'import json;print(" ".join(json.load(open("/data/build/q38-variants-20261110/r27/variant.json"))["patches"]))') pred-limit16"
echo "== build r28 ($(date +%T))"
flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r28 $PL > /data/build/q38-n12-r28-build.log 2>&1
EXE=/data/build/q38-variants-20261110/r28/v/t5/combohc-build/strata
if [ -x $EXE ]; then
  echo "r28 built $(date +%T) sha256 $(sha256sum $EXE | cut -c1-16)"
  mk xM3 xM1 --exe $EXE --env STRATA_PS5_PRED_AHEAD=12
  mk xM4 xM1 --exe $EXE --env STRATA_PS5_PRED_AHEAD=16
  run xM3 7; run xM3 13; run xM4 7; run xM4 13
else
  echo "r28 build FAILED: $(tail -3 /data/build/q38-n12-r28-build.log | tr '\n' ' ')"
fi
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-$BASE}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-$BASE})"
echo "BATCH-M-DONE $(date +%H:%M:%S)"
