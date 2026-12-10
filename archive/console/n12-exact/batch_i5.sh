#!/bin/bash
# n12 batch I5 (13 Nov 2026): IQ2_XS round 3 on the new best, xI4sh (r41: the drafter's in-place shortlist over the
# IQ4_XS head + hot extension cap 4608). Settings that do not change the output:
#   xI5p5 = xI4sh + --spec-min-p 0.5        xI5p7 = xI4sh + --spec-min-p 0.7   (0.6 was tuned on IQ3_S's drafter)
#   xI5ed = xI4sh + STRATA_EXPDEC_DOWN=1    (the tuned Q2_0 down kernel; neutral on IQ3_S on 11 Nov)
#   xI5s4 = xI4sh + --spec 4 --draft-cap 4  (with the better drafts)
#   xI5f  = xI4sh + RAM floors 512 MiB (STRATA_PS5_HOT_FLOOR_MIB / _ADAPT_FLOOR_MIB, were 640): ~128 MiB more cache, less margin
# p8k, 1,000 tokens, seeds 7 (control first) and 13 (control last). Answers must stay 38645699 (s7), 820be4d6 (s13).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
B=xI4sh
EL=/data/models/q38-iq3s-tune6-server/engine.log
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xI5p5 $B --arg=--spec-min-p=0.5
mk xI5p7 $B --arg=--spec-min-p=0.7
mk xI5ed $B --env STRATA_EXPDEC_DOWN=1
mk xI5s4 $B --arg=--spec=4 --arg=--draft-cap=4
mk xI5f $B --env STRATA_PS5_HOT_FLOOR_MIB=512 --env STRATA_PS5_HOT_ADAPT_FLOOR_MIB=512
for c in xI5p5 xI5p7 xI5ed xI5s4 xI5f; do [ -e $c.json ] || { echo "no $c.json"; exit 1; }; done
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  n0=$(wc -l < $EL)
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 280 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(tail -n +$n0 $EL | grep -hiE 'cannot|refus|failed|error|requires|writing' | grep -v 'no error' | tail -3 | cut -c1-240 | tr '\n' ' ')"; return 1; }
  lab=n12i5-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock timeout 400 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 380 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window = .*draft [0-9.]+" checks/$lab.engine.log 2>/dev/null | tail -1 | sed -E 's/adapt wait [0-9.]+ \+ //; s/ \+ stage [0-9.]+//; s/actq.*CPU [0-9.]+\]/]/; s/ \+ commit\/emit [0-9.]+//')
  hot=$(tail -n +$n0 $EL | grep -oE "hot extension admitted: [0-9]+ slots, [0-9]+ bytes" | tail -1 | awk '{printf "hot %d slots %d MiB", $4, $6/1048576}')
  ed=$(tail -n +$n0 $EL | grep -oE "down type 42: expdec_down_kernel R [0-9]+" | tail -1)
  echo "$name s$s | $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'prefill',s.get('prefill_tps'),'min_avail',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'draft',s.get('draft_rate'),'err',d.get('error'))" 2>&1 | tail -1) | $hot $ed | $w"
}
python3 q38_serve_v2.py stop > /dev/null
echo "== p8k 1000 tokens ($(date +%T))"
for a in $B xI5p5 xI5p7 xI5ed xI5s4 xI5f; do run $a 7; done
for a in xI5f xI5s4 xI5ed xI5p7 xI5p5 $B; do run $a 13; done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xI4sh}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xI4sh})" || echo "server restart FAILED"
echo "BATCH-I5-DONE $(date +%H:%M:%S)"
