#!/bin/bash
# n12 batch S (12 Nov 2026): the drafter keeps only its most-used experts (patch mtp-keep, engine r32), and the RAM
# goes to the decode cache. Keep lists from batch R's profile (mtp_keep.py). r33 = r32 + hot-gtt. Every arm: $BASE on
# r33 + STRATA_PS5_HOT_GTT_LIMIT_MIB=9000 (the hot extension's own GTT line; the prompt guard keeps 7,150) + floors 640
# (so the freed RAM reaches the hot extension; lowest MemAvailable ~740 MiB, measured in batch Q).
#   xSg    = control with the same RAM settings
#   xSk384 / xSk320 / xSk256 = + STRATA_PS5_MTP_KEEP=n12-exact/mtp_keep_N.txt (frees 169 / 253 / 337 MiB)
#   xSe    = + STRATA_PS5_EMBED_COMPACT=1 (embedding table: shortlist + 65,536 rows on demand, frees ~194 MiB)
# r33 = r32 + hot-gtt + embed-compact.
# Only the drafts change; the answers must equal (seed 7 23312b78..., seed 13 390ef457...).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
BASE=${BASE:-xRc}
python3 q38_serve_v2.py stop > /dev/null
PL="$(python3 -c 'import json;print(" ".join(json.load(open("/data/build/q38-variants-20261110/r32/variant.json"))["patches"]))') hot-gtt embed-compact"
echo "== build r33 ($(date +%T))"
flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r33 $PL > /data/build/q38-n12-r33-build.log 2>&1
EXE=/data/build/q38-variants-20261110/r33/v/t5/combohc-build/strata
[ -x $EXE ] || { echo "r33 build FAILED: $(grep -m3 -i ' error' /data/build/q38-n12-r33-build.log | cut -c1-300 | tr '\n' ' ')"; exit 1; }
echo "r33 $(date +%T) sha256 $(sha256sum $EXE | cut -c1-16)"
for n in 384 320 256; do [ -s n12-exact/mtp_keep_$n.txt ] || { echo "no keep list $n"; exit 1; }; done
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xSg $BASE --exe $EXE --env STRATA_PS5_HOT_GTT_LIMIT_MIB=9000 --env STRATA_PS5_HOT_FLOOR_MIB=640 --env STRATA_PS5_HOT_ADAPT_FLOOR_MIB=640
for n in 384 320 256; do mk xSk$n xSg --env STRATA_PS5_MTP_KEEP=$PWD/n12-exact/mtp_keep_$n.txt; done
mk xSe xSg --env STRATA_PS5_EMBED_COMPACT=1
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 200 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 180 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(grep -h 'MTP_KEEP\|error\|failed' /data/models/q38-iq3s-tune6-server/engine.log | tail -2 | cut -c1-200 | tr '\n' ' ')"; return; }
  lab=n12s-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  acc=$(grep -h -oE "drafts accepted [0-9]+ of [0-9]+" checks/$lab.engine.log 2>/dev/null | tail -1)
  hot=$(grep -h -oE "GTT [0-9]+ MiB -> [0-9]+ MiB" checks/$lab.engine.log 2>/dev/null | tail -1)
  emb=$(grep -h -oE "EMBED_COMPACT=1: [0-9]+ shortlist rows|table was full|no row for token [0-9]+|mtp: STRATA_PS5_MTP_KEEP: [0-9]+ of" /data/models/q38-iq3s-tune6-server/engine.log | tail -1)
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w | $acc | $hot | $emb"
}
for a in ${ARMS7:-xSg xSk384 xSk320 xSk256 xSe}; do run $a 7; done
for a in ${ARMS13:-xSe xSk256 xSk320 xSk384 xSg}; do run $a 13; done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xP768}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xP768})"
echo "BATCH-S-DONE $(date +%H:%M:%S)"
