#!/bin/bash
# n12 batch MR (13 Nov 2026): a copy of experts.bin on a USB drive as a second read source (patch mirror-read).
# r40 = r39 + mirror-read (STRATA_PS5_MIRROR=PATH; unset = r39).
#   xMc = xXm on r40 (control)
#   xMf = xMc + the copy, FORCE: every read the copy holds goes to it (correctness; MIRROR below)
#   xMa = xMc + the copy, routed by expected finish time (the real mode)
# 1. correctness: short prompt, 64 tokens, seed 7: xMc and xMf must give the same answer, and xMf must read from USB.
# 2. no regression: p8k, 1,000 tokens, seeds 7 / 13, xMc and xMa interleaved: same answers (23312b78 / 390ef457).
# USB bytes read come from /sys/block/$USBDEV/stat (sectors read x 512), the M.2's from the quick check.
MIRROR=${MIRROR:-/mnt/ssd64/strata/test4g.bin}
USBDEV=${USBDEV:-sdc}
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
export LD_LIBRARY_PATH=/home/ps5/compat:${LD_LIBRARY_PATH}
EXE=/data/build/q38-variants-20261110/r40/v/t5/combohc-build/strata
if [ ! -x $EXE ]; then
  PL="$(python3 -c 'import json;print(" ".join(json.load(open("/data/build/q38-variants-20261110/r39/variant.json"))["patches"]))') mirror-read"
  echo "== build r40 ($(date +%T))"
  flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r40 $PL > /data/build/q38-n12-r40-build.log 2>&1
  [ -x $EXE ] || { echo "r40 build FAILED: $(grep -m5 -i 'error' /data/build/q38-n12-r40-build.log | cut -c1-300 | tr '\n' ' ')"; exit 1; }
fi
echo "r40 $(date +%T) sha256 $(sha256sum $EXE | cut -c1-16)"
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xMc xXm --exe $EXE
mk xMf xMc --env STRATA_PS5_MIRROR=$MIRROR --env STRATA_PS5_MIRROR_FORCE=1
mk xMa xMc --env STRATA_PS5_MIRROR=$MIRROR
usb() { awk '{print $3*512}' /sys/block/$USBDEV/stat 2>/dev/null || echo 0; }
run() { name=$1; s=$2; fx=$3; tok=$4
  python3 q38_serve_v2.py stop > /dev/null
  timeout 200 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 180 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(grep -h 'mirror\|error\|failed' /data/models/q38-iq3s-tune6-server/engine.log | tail -3 | cut -c1-240 | tr '\n' ' ')"; return; }
  lab=n12mr-$name-$fx-$tok-s$s
  u0=$(usb)
  flock -w 900 /data/bench/bench.lock timeout 600 python3 q38_quick_check.py $lab --fixture $fx --tokens $tok --seed $s --timeout 580 > /dev/null 2>&1
  u1=$(usb)
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  mi=$(grep -h "strata ps5 mirror" checks/$lab.engine.log 2>/dev/null | tail -1 | cut -c1-230)
  echo "$name $fx s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'prefill',s.get('prefill_tps'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | usb $(( (u1-u0)/1000000 )) MB | $w"
  [ -n "$mi" ] && echo "    $mi"
}
python3 q38_serve_v2.py stop > /dev/null
echo "== 1. correctness (short, 64 tokens)"
for a in xMc xMf; do run $a 7 short 64; done
grep -h "strata ps5 mirror" checks/n12mr-xMf-short-64-s7.engine.log | head -2 | cut -c1-300
echo "== 2. no regression (p8k, 1000 tokens)"
for a in ${ARMS7:-xMc xMa}; do run $a 7 p8k 1000; done
for a in ${ARMS13:-xMa xMc}; do run $a 13 p8k 1000; done
grep -h "strata ps5 mirror" checks/n12mr-xMa-p8k-1000-s7.engine.log | head -1 | cut -c1-300
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xXm}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xXm})"
echo "BATCH-MR-DONE $(date +%H:%M:%S)"
