#!/bin/bash
# n12 batch MU2 (13 Nov 2026): IQ2_XS with a copy of its experts.bin on a fast USB drive (patch mirror-read, in r41).
#   MIRROR=/path/to/experts.bin (the copy, on a read-only mount), USBDEV=sdX (its disk, for the bytes read)
# Copying the file onto the user's drive is a separate, approved step (not in this script).
# 0. the copy's sha256 against IQ2_XS's experts.bin (verified.json: 00cfaf10...)
# 1. raw speed: random 1.5 MiB O_DIRECT reads, the M.2 alone, the copy alone, both at once
# 2. xI4sh (r41, no copy) against xI6u (+ the copy), p8k, 1,000 tokens, four seeds interleaved; answers must equal
#    (s7 38645699, s13 820be4d6; s11 1052b9e3, s19 c37415d5 from section 25)
: "${MIRROR:?set MIRROR}" "${USBDEV:?set USBDEV}"
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
B=${BASE:-xI4sh}
M=/data/models/qwen38-iq2-xs/contiguous-pack/experts.bin
RB=$PWD/nvme_readbench
python3 q38_serve_v2.py stop > /dev/null
if [ "${SKIP_SHA:-0}" != 1 ]; then
  want=$(python3 -c "import json;print(json.load(open('/data/models/qwen38-iq2-xs/contiguous-pack/verified.json'))['sha256'])")
  t0=$(date +%s); got=$(sha256sum "$MIRROR" | cut -c1-64); t1=$(date +%s)
  echo "== 0. sha256 of the copy: ${got:0:16} (experts.bin ${want:0:16}) in $((t1-t0)) s: $([ "$got" = "$want" ] && echo SAME || echo DIFFERENT)"
  [ "$got" = "$want" ] || { echo "the copy differs: stop"; exit 1; }
fi
echo "== 1. random 1.5 MiB O_DIRECT reads (GB/s)"
flock -w 900 /data/bench/bench.lock bash -c "
  echo \"M.2 alone:  \$($RB $M 35000000000 1572864 16 | tr -s ' ' | cut -d' ' -f6)\"
  echo \"copy alone: \$($RB '$MIRROR' 35000000000 1572864 2 4 8 | tr -s ' ' | cut -d' ' -f6 | tr '\n' ' ')(QD 2 4 8)\"
  ( for i in 1 2 3 4 5 6 7 8; do $RB $M 35000000000 1572864 16; done > /tmp/mu2_m2.txt ) &
  c=\$($RB '$MIRROR' 35000000000 1572864 4 | tr -s ' ' | cut -d' ' -f6); wait
  echo \"both at once: copy \$c, M.2 \$(tr -s ' ' < /tmp/mu2_m2.txt | cut -d' ' -f6 | tr '\n' ' ')\"
"
rm -f xI6u.json; python3 q38_make_config.py $B.json xI6u.json --env STRATA_PS5_MIRROR=$MIRROR > /dev/null
usb() { awk '{print $3*512}' /sys/block/$USBDEV/stat 2>/dev/null || echo 0; }
EL=/data/models/q38-iq3s-tune6-server/engine.log
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  n0=$(wc -l < $EL)
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 280 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(tail -n +$n0 $EL | grep -hiE 'mirror|cannot|failed|error' | grep -v 'no error' | tail -3 | cut -c1-240 | tr '\n' ' ')"; return; }
  lab=n12mu2-$name-p8k-1000-s$s
  u0=$(usb)
  flock -w 900 /data/bench/bench.lock timeout 400 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 380 > /dev/null 2>&1
  u1=$(usb)
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'min_avail',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | usb $(( (u1-u0)/1000000 )) MB | $w"
  mi=$(grep -h "strata ps5 mirror" checks/$lab.engine.log 2>/dev/null | tail -1 | cut -c1-230); [ -n "$mi" ] && echo "    $mi"
}
echo "== 2. engine, p8k 1000 tokens"
for s in 7 13 11 19; do
  case $s in 7|11) A="$B xI6u";; *) A="xI6u $B";; esac
  for a in $A; do run $a $s; done
done
tail -n 400 $EL | grep -h "strata ps5 mirror:.*beside" | head -1 | cut -c1-300
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-$B}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-$B})"
echo "BATCH-MU2-DONE $(date +%H:%M:%S)"
