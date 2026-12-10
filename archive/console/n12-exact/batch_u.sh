#!/bin/bash
# n12 batch U (13 Nov 2026): more RAM for the expert cache, every arm exact.
# r35 = r34 + pooled-lazy (the 12 QSA layers' pooled indexer keys, 192 MiB sized for 128K, become a lazy host copy that
# grows with the K/V).
#   xUc = xTke on r35 (control)
#   xUa = + STRATA_PS5_POOLED_LAZY=1 + --kv-resident 4096 (the attention reads the host K/V directly: the VRAM slots
#         only take the appends) + STRATA_PS5_EMBED_COMPACT_ROWS=16384 (dynamic embedding rows 64K -> 16K)
#   xUk = xUa + the drafter keeps 256 experts (was 320)
# Interleaved (s7 c a k, s13 k a c). Exact: answers must equal (seed 7 23312b78..., seed 13 390ef457...).
# Then xUk at a 120K prompt (16 tokens: the pooled copy grows to 120K, layer-major admission, lowest MemAvailable).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
python3 q38_serve_v2.py stop > /dev/null
PL="$(python3 -c 'import json;print(" ".join(json.load(open("/data/build/q38-variants-20261110/r34/variant.json"))["patches"]))') pooled-lazy"
echo "== build r35 ($(date +%T))"
flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r35 $PL > /data/build/q38-n12-r35-build.log 2>&1
EXE=/data/build/q38-variants-20261110/r35/v/t5/combohc-build/strata
[ -x $EXE ] || { echo "r35 build FAILED: $(grep -m3 -i ' error' /data/build/q38-n12-r35-build.log | cut -c1-300 | tr '\n' ' ')"; exit 1; }
echo "r35 $(date +%T) sha256 $(sha256sum $EXE | cut -c1-16)"
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xUc xTke --exe $EXE
mk xUa xUc --env STRATA_PS5_POOLED_LAZY=1 --arg=--kv-resident=4096 --env STRATA_PS5_EMBED_COMPACT_ROWS=16384
mk xUk xUa --env STRATA_PS5_MTP_KEEP=$PWD/n12-exact/mtp_keep_256.txt
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 200 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 180 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(grep -h 'POOLED_LAZY\|pooled\|error\|failed\|ERR' /data/models/q38-iq3s-tune6-server/engine.log | tail -3 | cut -c1-200 | tr '\n' ' ')"; return; }
  lab=n12u-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  acc=$(grep -h -oE "drafts accepted [0-9]+ of [0-9]+" checks/$lab.engine.log 2>/dev/null | tail -1)
  hot=$(grep -h -oE "GTT [0-9]+ MiB -> [0-9]+ MiB" checks/$lab.engine.log 2>/dev/null | tail -1)
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'prefill',s.get('prefill_tps'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w | $acc | $hot"
}
for a in ${ARMS7:-xUc xUa xUk}; do run $a 7; done
for a in ${ARMS13:-xUk xUa xUc}; do run $a 13; done
python3 q38_serve_v2.py stop > /dev/null
L=${LONG:-xUk}
SEEDS=7 TOKENS=16 FIX=p120k QC_TIMEOUT=1500 QC_INNER=1450 ./q38_arms.sh $L.json "n12u-$L " > /dev/null 2>&1
f=checks/n12u-$L-p120k-16-s7
echo "$L p120k: $(grep -h 'layer-major off\|strata prefill: layer-major (layers' $f.engine.log | cut -c1-110 | head -1) | hot $(grep -h -o '\-> [0-9]* MiB' $f.engine.log | head -1) | $(grep -h 'lazy host copy grown\|cannot grow' $f.engine.log | tail -1 | cut -c1-120) | $(python3 -c "import json;d=json.load(open('$f.json'));s=d.get('summary',d);r=d.get('result',d);print('prefill',s.get('prefill_tps'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'err',r.get('error'))")"
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xTke}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xTke})"
echo "BATCH-U-DONE $(date +%H:%M:%S)"
