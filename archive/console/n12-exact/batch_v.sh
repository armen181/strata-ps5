#!/bin/bash
# n12 batch V (13 Nov 2026): the hyper-connection projections in the lossless 12-bit form (patch hc12).
# r36 = r35 + hc12.  xVc = xUk on r36 (control); xVh = xVc + STRATA_PS5_HC12=1 (the arena's 1,200 MiB of bf16 down / up
# projections become ~940 MiB; the PS5 v2 read and the read-ahead's prediction read decode them in their loads).
# Interleaved (s7 c h, s13 h c). Exact: answers must equal (seed 7 23312b78..., seed 13 390ef457...).
# Then xVh at 64K and 120K prompts (16 tokens: the prompt path's bf16 copies, layer-major admission, lowest MemAvailable).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
export LD_LIBRARY_PATH=/home/ps5/compat:${LD_LIBRARY_PATH}
python3 q38_serve_v2.py stop > /dev/null
PL="$(python3 -c 'import json;print(" ".join(json.load(open("/data/build/q38-variants-20261110/r35/variant.json"))["patches"]))') hc12"
echo "== build r36 ($(date +%T))"
flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r36 $PL > /data/build/q38-n12-r36-build.log 2>&1
EXE=/data/build/q38-variants-20261110/r36/v/t5/combohc-build/strata
[ -x $EXE ] || { echo "r36 build FAILED: $(grep -m5 -i 'error' /data/build/q38-n12-r36-build.log | cut -c1-300 | tr '\n' ' ')"; exit 1; }
echo "r36 $(date +%T) sha256 $(sha256sum $EXE | cut -c1-16)"
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xVc xUk --exe $EXE
mk xVh xVc --env STRATA_PS5_HC12=1
EL=/data/models/q38-iq3s-tune6-server/engine.log
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  t0=$(date +%s)
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 280 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(tail -n 400 $EL | grep -h 'HC12\|hc12\|error\|failed\|ERR' | tail -4 | cut -c1-240 | tr '\n' ' ')"; return; }
  st=$(( $(date +%s) - t0 ))
  h12=$(tail -n 400 $EL | grep -h 'STRATA_PS5_HC12=1' | cut -c1-200 | tr '\n' ' ')
  lab=n12v-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  acc=$(grep -h -oE "drafts accepted [0-9]+ of [0-9]+" checks/$lab.engine.log 2>/dev/null | tail -1)
  hot=$(grep -h -oE "GTT [0-9]+ MiB -> [0-9]+ MiB" checks/$lab.engine.log 2>/dev/null | tail -1)
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'prefill',s.get('prefill_tps'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w | $acc | $hot | start ${st}s"
  [ -n "$h12" ] && echo "   $h12"
}
for a in ${ARMS7:-xVc xVh}; do run $a 7; done
for a in ${ARMS13:-xVh xVc}; do run $a 13; done
python3 q38_serve_v2.py stop > /dev/null
L=${LONG:-xVh}
for FX in p64k p120k; do
  SEEDS=7 TOKENS=16 FIX=$FX QC_TIMEOUT=1500 QC_INNER=1450 ./q38_arms.sh $L.json "n12v-$L " > /dev/null 2>&1
  f=checks/n12v-$L-$FX-16-s7
  echo "$L $FX: $(grep -h 'layer-major off\|strata prefill: layer-major (layers' $f.engine.log | cut -c1-110 | head -1) | hot $(grep -h -o '\-> [0-9]* MiB' $f.engine.log | head -1) | $(python3 -c "import json;d=json.load(open('$f.json'));s=d.get('summary',d);r=d.get('result',d);print('prefill',s.get('prefill_tps'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'err',r.get('error'))")"
done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xUk}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xUk})"
echo "BATCH-V-DONE $(date +%H:%M:%S)"
