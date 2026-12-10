#!/bin/bash
# n12 batch R (12 Nov 2026): the late reads from their own thread (patch pred-late-thread). Batch Q: the late stage
# came after the read-ahead thread's own early batch had landed and ~57% of it was stale; issuing it earlier by queue
# depth (LATE_QD=24) was 4.7% slower (it competes with the layer's own reads). r32 = r31 + pred-late-thread.
#   xRc  = $BASE on r32 (control; the thread is off)
#   xRt2 = + STRATA_PS5_PRED_AHEAD_LATE_THREAD=1 (2 late reads at flag B, from the second thread)
#   xRt4 = + LATE_THREAD=1 + 4 late reads
#   xRs4 = $BASE on r32 + --spec 4 --draft-cap 4 (windows of 4 when the draft is sure; exact either way)
#   xRb  = $BASE on r32 + STRATA_PS5_CF_EARLY_BOOST=2 (the cache keeps layer 0's experts longer: nothing prefetches them)
# r32 = r31 + pred-late-thread + early-boost + mtp-keep; last, one profiling run (STRATA_PS5_MTP_HIST=1). Interleaved order. Exact: answers must equal (seed 7 23312b78..., seed 13 390ef457...).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
BASE=${BASE:-xQc}
P=$PWD/n12-exact/inflight_probe
python3 q38_serve_v2.py stop > /dev/null
PL="$(python3 -c 'import json;print(" ".join(json.load(open("/data/build/q38-variants-20261110/r31/variant.json"))["patches"]))') pred-late-thread early-boost mtp-keep"
echo "== build r32 ($(date +%T))"
flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r32 $PL > /data/build/q38-n12-r32-build.log 2>&1
EXE=/data/build/q38-variants-20261110/r32/v/t5/combohc-build/strata
[ -x $EXE ] || { echo "r32 build FAILED: $(grep -m3 -i 'error' /data/build/q38-n12-r32-build.log | cut -c1-300 | tr '\n' ' ')"; exit 1; }
echo "r32 $(date +%T) sha256 $(sha256sum $EXE | cut -c1-16)"
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xRc $BASE --exe $EXE
mk xRt2 xRc --env STRATA_PS5_PRED_AHEAD_LATE_THREAD=1
mk xRt4 xRc --env STRATA_PS5_PRED_AHEAD_LATE_THREAD=1 --env STRATA_PS5_PRED_AHEAD_LATE=4
mk xRs4 xRc --arg=--spec=4 --arg=--draft-cap=4
mk xRb xRc --env STRATA_PS5_CF_EARLY_BOOST=2
mk xRh xRc --env STRATA_PS5_MTP_HIST=1
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 200 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 180 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(grep -h 'LATE_THREAD\|error\|failed' /data/models/q38-iq3s-tune6-server/engine.log | tail -2 | cut -c1-200 | tr '\n' ' ')"; return; }
  lab=n12r-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock sh -c "( sleep 34; $P 20 checks/$lab.inflight.txt 0 ) & timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1; wait"
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  pa=$(grep -h "pred ahead:" checks/$lab.engine.log 2>/dev/null | tail -1 | grep -oE "\([0-9.]+ per window|\([0-9.]+ of the reads\)|stale=[0-9]+|failed=[0-9]+" | tr '\n' ' ')
  st=$(python3 n12-exact/inflight_stats.py checks/$lab.inflight.txt checks/$lab.json 2>/dev/null | grep -oE "busy \(>=1 read request in flight\): [0-9.]+%|read rate while busy [0-9.]+ GB/s" | tr '\n' ' ')
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w | ra $pa | $st"
}
for a in ${ARMS7:-xRc xRt2 xRt4 xRs4 xRb}; do run $a 7; done
for a in ${ARMS13:-xRb xRs4 xRt4 xRt2 xRc}; do run $a 13; done
run xRh 7
grep -h 'strata mtp hist:' checks/n12r-xRh-p8k-1000-s7.engine.log | tail -1 > n12-exact/mtp_hist_s7.txt; echo "mtp hist lines: $(grep -c 'strata mtp hist:' checks/n12r-xRh-p8k-1000-s7.engine.log)"
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xP768}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xP768})"
echo "BATCH-R-DONE $(date +%H:%M:%S)"
