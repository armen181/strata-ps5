#!/bin/bash
# n12 batch N (12 Nov 2026): two-stage read-ahead (patch pred-late) against the best single-stage one (xL1: rank 0-4,
# 8 reads). r29 = r27 + pred-limit16 + pred-late + dense-arena. Interleaved order per seed (drift between runs reached 7% in batch L).
#   xJ  = control (rank 0-2, 4 reads)            xL1 = rank 0-4, 8 reads (r27)
#   xN2 = xL1 on r29 + 2 late reads (every predicted expert, most votes first, issued when the layer's reads landed)
#   xNr = xJ's rank 0-2 early batch (8 reads) on r29 + up to 8 late reads of rank 3-4 (medium precision into the gap)
#   xNa = xL1 on r29 + STRATA_PS5_DENSE_ARENA=1 (the 300 dense matrices in one allocation, ~218 MiB less) + hot cap 2560 MiB
# Exact: answers must equal the control's (seed 7 23312b78..., seed 13 390ef457...).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
P=$PWD/n12-exact/inflight_probe
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 200 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 180 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED"; return; }
  lab=n12n-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock sh -c "( sleep 34; $P 20 checks/$lab.inflight.txt 0 ) & timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1; wait"
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  pa=$(grep -h "pred ahead:" checks/$lab.engine.log 2>/dev/null | tail -1 | grep -oE "\([0-9.]+ per window|\([0-9.]+ of the reads\)|stale=[0-9]+" | tr '\n' ' ')
  st=$(python3 n12-exact/inflight_stats.py checks/$lab.inflight.txt checks/$lab.json 2>/dev/null | grep -oE "busy \(>=1 read request in flight\): [0-9.]+%|read rate while busy [0-9.]+ GB/s" | tr '\n' ' ')
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'MB/tok',s.get('decode_mb_per_tok'),'prefill',s.get('prefill_tps'),'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w | ra $pa | $st"
}
python3 q38_serve_v2.py stop > /dev/null
PL="$(python3 -c 'import json;print(" ".join(json.load(open("/data/build/q38-variants-20261110/r27/variant.json"))["patches"]))') pred-limit16 pred-late dense-arena"
echo "== build r29 ($(date +%T))"
flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r29 $PL > /data/build/q38-n12-r29-build.log 2>&1
EXE=/data/build/q38-variants-20261110/r29/v/t5/combohc-build/strata
[ -x $EXE ] || { echo "r29 build FAILED: $(tail -3 /data/build/q38-n12-r29-build.log | tr '\n' ' ')"; }
echo "r29 $(date +%T) sha256 $(sha256sum $EXE 2>/dev/null | cut -c1-16)"
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xN2 xL1 --exe $EXE --env STRATA_PS5_PRED_AHEAD_LATE=2
mk xNr xJ --exe $EXE --env STRATA_PS5_PRED_AHEAD=8 --env STRATA_PS5_PRED_AHEAD_LATE=8 --env STRATA_PS5_PRED_AHEAD_LATE_RULE=rank4
mk xNa xL1 --exe $EXE --env STRATA_PS5_DENSE_ARENA=1 --env STRATA_PS5_DECODE_HOT_MIB=2560
for a in ${ARMS7:-xJ xL1 xN2 xNr xNa}; do run $a 7; done
for a in ${ARMS13:-xNa xNr xN2 xL1 xJ}; do run $a 13; done
grep -h "DENSE_ARENA\|hot extension sized\|adaptive hot" checks/n12n-xNa-p8k-1000-s7.engine.log /data/models/q38-iq3s-tune6-server/engine.log 2>/dev/null | tail -4 | cut -c1-200
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xK64b}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xK64b})"
echo "BATCH-N-DONE $(date +%H:%M:%S)"
