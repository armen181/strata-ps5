#!/bin/bash
# n12 batch W (13 Nov 2026): the 12-bit read with its loads reordered (r37), and config sweeps on the bigger cache.
# r37 = r36's patches with n12_hc12.cuh's load8 issuing the plane, nibble and header loads together (an escaped block is
# replaced after the decode). Every arm exact.
#   xWo = xVh (r36, control)
#   xWn = xVh on r37
#   xWk = xWn + STRATA_KV_HOST_LAZY_INIT=4096 STRATA_KV_HOST_LAZY_STEP=2048 (the lazy K/V and pooled keys sized to the
#         request in 2K-cell steps instead of 16K / 8K: ~60 MB more for the cache at an 8K prompt)
#   xW4 = xWk + --spec-min-p 0.4   (longer drafts)
#   xW6 = xWk + --spec-min-p 0.6   (shorter drafts)
#   xWl = xWk + STRATA_PS5_PRED_AHEAD_LATE=3
# Interleaved (s7 o n k 4 6 l, s13 reversed). Exact: answers must equal (seed 7 23312b78..., seed 13 390ef457...).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
export LD_LIBRARY_PATH=/home/ps5/compat:${LD_LIBRARY_PATH}
python3 q38_serve_v2.py stop > /dev/null
PL="$(python3 -c 'import json;print(" ".join(json.load(open("/data/build/q38-variants-20261110/r36/variant.json"))["patches"]))')"
echo "== build r37 ($(date +%T))"
flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r37 $PL > /data/build/q38-n12-r37-build.log 2>&1
EXE=/data/build/q38-variants-20261110/r37/v/t5/combohc-build/strata
[ -x $EXE ] || { echo "r37 build FAILED: $(grep -m5 -i 'error:' /data/build/q38-n12-r37-build.log | cut -c1-300 | tr '\n' ' ')"; exit 1; }
echo "r37 $(date +%T) sha256 $(sha256sum $EXE | cut -c1-16)"
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xWo xVh
mk xWn xVh --exe $EXE
mk xWk xWn --env STRATA_KV_HOST_LAZY_INIT=4096 --env STRATA_KV_HOST_LAZY_STEP=2048
mk xW4 xWk --arg=--spec-min-p=0.4
mk xW6 xWk --arg=--spec-min-p=0.6
mk xWl xWk --env STRATA_PS5_PRED_AHEAD_LATE=3
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 280 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED"; return; }
  lab=n12w-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  gw=$(grep -oE "GPU-reach wait [0-9.]+ \+ per-layer host [0-9.]+" checks/$lab.engine.log 2>/dev/null | tail -1)
  acc=$(grep -h -oE "drafts accepted [0-9]+ of [0-9]+" checks/$lab.engine.log 2>/dev/null | tail -1)
  hot=$(grep -h -oE "GTT [0-9]+ MiB -> [0-9]+ MiB" checks/$lab.engine.log 2>/dev/null | tail -1)
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'prefill',s.get('prefill_tps'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w | $gw | $acc | $hot"
}
for a in ${ARMS7:-xWo xWn xWk xW4 xW6 xWl}; do run $a 7; done
for a in ${ARMS13:-xWl xW6 xW4 xWk xWn xWo}; do run $a 13; done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xVh}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xVh})"
echo "BATCH-W-DONE $(date +%H:%M:%S)"
