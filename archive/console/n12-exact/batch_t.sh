#!/bin/bash
# n12 batch T (12 Nov 2026): the two RAM savings together. r34 = r32 + hot-gtt + embed-compact (with the drafter hooks
# added after batch S: its acceptance fell to 82-85% because the drafter got new bonus tokens before they had a row).
#   xTg  = $BASE on r34 + STRATA_PS5_HOT_GTT_LIMIT_MIB=9000 + floors 640 (control)
#   xTk  = + STRATA_PS5_MTP_KEEP=n12-exact/mtp_keep_$KEEP.txt
#   xTe  = + STRATA_PS5_EMBED_COMPACT=1
#   xTke = both
# Interleaved. Exact: answers must equal (seed 7 23312b78..., seed 13 390ef457...).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
BASE=${BASE:-xRc}; KEEP=${KEEP:-320}
python3 q38_serve_v2.py stop > /dev/null
PL="$(python3 -c 'import json;print(" ".join(json.load(open("/data/build/q38-variants-20261110/r32/variant.json"))["patches"]))') hot-gtt embed-compact"
echo "== build r34 ($(date +%T))"
flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r34 $PL > /data/build/q38-n12-r34-build.log 2>&1
EXE=/data/build/q38-variants-20261110/r34/v/t5/combohc-build/strata
[ -x $EXE ] || { echo "r34 build FAILED: $(grep -m3 -i ' error' /data/build/q38-n12-r34-build.log | cut -c1-300 | tr '\n' ' ')"; exit 1; }
echo "r34 $(date +%T) sha256 $(sha256sum $EXE | cut -c1-16)"
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xTg $BASE --exe $EXE --env STRATA_PS5_HOT_GTT_LIMIT_MIB=9000 --env STRATA_PS5_HOT_FLOOR_MIB=640 --env STRATA_PS5_HOT_ADAPT_FLOOR_MIB=640
mk xTk xTg --env STRATA_PS5_MTP_KEEP=$PWD/n12-exact/mtp_keep_$KEEP.txt
mk xTe xTg --env STRATA_PS5_EMBED_COMPACT=1
mk xTke xTk --env STRATA_PS5_EMBED_COMPACT=1
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 200 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 180 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(grep -h 'MTP_KEEP\|EMBED_COMPACT\|error\|failed' /data/models/q38-iq3s-tune6-server/engine.log | tail -2 | cut -c1-200 | tr '\n' ' ')"; return; }
  lab=n12t-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  acc=$(grep -h -oE "drafts accepted [0-9]+ of [0-9]+" checks/$lab.engine.log 2>/dev/null | tail -1)
  hot=$(grep -h -oE "GTT [0-9]+ MiB -> [0-9]+ MiB" checks/$lab.engine.log 2>/dev/null | tail -1)
  bad=$(grep -h -c "no row for token\|table was full" checks/$lab.engine.log 2>/dev/null)
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'prefill',s.get('prefill_tps'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w | $acc | $hot | embed-misses $bad"
}
for a in ${ARMS7:-xTg xTk xTe xTke}; do run $a 7; done
for a in ${ARMS13:-xTke xTe xTk xTg}; do run $a 13; done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xP768}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xP768})"
echo "BATCH-T-DONE $(date +%H:%M:%S)"
