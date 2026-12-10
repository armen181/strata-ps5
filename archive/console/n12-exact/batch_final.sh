#!/bin/bash
# n12 final check (13 Nov 2026): FINAL against xTke (12 Nov 22:34, the night's start) on four seeds, interleaved
# (s7 T F, s13 F T, s11 T F, s19 F T); the two must give identical answers on every seed (exact mode). Then FINAL at
# 64K and 120K prompts (16 tokens), and the LAN server on FINAL.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
F=${FINAL:?set FINAL}
python3 q38_serve_v2.py stop > /dev/null
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 280 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED"; return; }
  lab=n12f-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  acc=$(grep -h -oE "drafts accepted [0-9]+ of [0-9]+" checks/$lab.engine.log 2>/dev/null | tail -1)
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'prefill',s.get('prefill_tps'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w | $acc"
}
run xTke 7; run $F 7
run $F 13; run xTke 13
run xTke 11; run $F 11
run $F 19; run xTke 19
python3 q38_serve_v2.py stop > /dev/null
for FX in p64k p120k; do
  SEEDS=7 TOKENS=16 FIX=$FX QC_TIMEOUT=1500 QC_INNER=1450 ./q38_arms.sh $F.json "n12f-$F " > /dev/null 2>&1
  f=checks/n12f-$F-$FX-16-s7
  echo "$F $FX: $(grep -h 'layer-major off\|strata prefill: layer-major (layers' $f.engine.log | cut -c1-110 | head -1) | hot $(grep -h -o '\-> [0-9]* MiB' $f.engine.log | head -1) | $(python3 -c "import json;d=json.load(open('$f.json'));s=d.get('summary',d);r=d.get('result',d);print('prefill',s.get('prefill_tps'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'err',r.get('error'))")"
done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/$F.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted ($F)"
echo "BATCH-FINAL-DONE $(date +%H:%M:%S)"
