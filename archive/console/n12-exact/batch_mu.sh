#!/bin/bash
# n12 batch MU (13 Nov 2026): the engine with a full copy of experts.bin on a fast USB drive (patch mirror-read, r40).
#   MIRROR=/path/to/experts.bin (the copy, on a read-only mount), USBDEV=sdX (its disk, for the bytes read)
# 0. the copy's sha256 against experts.bin's (recorded 12 Nov in /data/build/qwen-usb-src.sha256)
# 1. raw speed: random 2 MiB O_DIRECT reads, the M.2 alone, the copy alone, both at once
# 2. xMc (r40, no copy) against xMu (r40 + the copy), p8k, 1,000 tokens, four seeds interleaved; answers must equal
#    (s7 23312b78, s13 390ef457, s11 1c7ac4fd, s19 07dab4a4)
: "${MIRROR:?set MIRROR}" "${USBDEV:?set USBDEV}"
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
EXE=/data/build/q38-variants-20261110/r40/v/t5/combohc-build/strata
[ -x $EXE ] || { echo "no r40"; exit 1; }
M=/data/models/qwen38-iq3-s/contiguous-pack/experts.bin
RB=$PWD/nvme_readbench
python3 q38_serve_v2.py stop > /dev/null
if [ "${SKIP_SHA:-0}" != 1 ]; then
  want=$(grep ' contiguous-pack/experts.bin$' /data/build/qwen-usb-src.sha256 | cut -c1-64)
  t0=$(date +%s); got=$(sha256sum "$MIRROR" | cut -c1-64); t1=$(date +%s)
  echo "== 0. sha256 of the copy: ${got:0:16} (experts.bin ${want:0:16}) in $((t1-t0)) s: $([ "$got" = "$want" ] && echo SAME || echo DIFFERENT)"
  [ "$got" = "$want" ] || { echo "the copy differs: stop"; exit 1; }
fi
echo "== 1. random 2 MiB O_DIRECT reads (GB/s)"
flock -w 900 /data/bench/bench.lock bash -c "
  echo \"M.2 alone:  \$($RB $M 50000000000 2097152 16 | tr -s ' ' | cut -d' ' -f6)\"
  echo \"copy alone: \$($RB '$MIRROR' 50000000000 2097152 2 4 8 | tr -s ' ' | cut -d' ' -f6 | tr '\n' ' ')(QD 2 4 8)\"
  ( for i in 1 2 3 4 5 6 7 8; do $RB $M 50000000000 2097152 16; done > /tmp/mu_m2.txt ) &
  c=\$($RB '$MIRROR' 50000000000 2097152 4 | tr -s ' ' | cut -d' ' -f6); wait
  echo \"both at once: copy \$c, M.2 \$(tr -s ' ' < /tmp/mu_m2.txt | cut -d' ' -f6 | tr '\n' ' ')\"
"
mk() { python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
[ -e xMc.json ] || mk xMc xXm --exe $EXE
rm -f xMu.json; mk xMu xMc --env STRATA_PS5_MIRROR=$MIRROR
usb() { awk '{print $3*512}' /sys/block/$USBDEV/stat 2>/dev/null || echo 0; }
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 200 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 180 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(grep -h 'mirror\|error\|failed' /data/models/q38-iq3s-tune6-server/engine.log | tail -3 | cut -c1-240 | tr '\n' ' ')"; return; }
  lab=n12mu-$name-p8k-1000-s$s
  u0=$(usb)
  flock -w 900 /data/bench/bench.lock timeout 300 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 280 > /dev/null 2>&1
  u1=$(usb)
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'prefill',s.get('prefill_tps'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | usb $(( (u1-u0)/1000000 )) MB | $w"
  mi=$(grep -h "strata ps5 mirror" checks/$lab.engine.log 2>/dev/null | tail -1 | cut -c1-230); [ -n "$mi" ] && echo "    $mi"
}
echo "== 2. engine, p8k 1000 tokens"
for s in 7 13 11 19; do
  case $s in 7|11) A="xMc xMu";; *) A="xMu xMc";; esac
  for a in $A; do run $a $s; done
done
grep -h "strata ps5 mirror:.*beside" checks/n12mu-xMu-p8k-1000-s7.engine.log 2>/dev/null | head -1 | cut -c1-300
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xXm}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xXm})"
echo "BATCH-MU-DONE $(date +%H:%M:%S)"
