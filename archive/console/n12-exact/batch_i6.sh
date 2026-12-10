#!/bin/bash
# n12 batch I6 (13 Nov 2026): IQ2_XS round 4, four seeds. Batch I5: --spec 4 gave +2.1% code but one seed's thinking
# part (~100 tokens) fell 12%. Settle it on four seeds, with two variants:
#   xI4sh (control), xI5s4 = xI4sh + --spec 4 --draft-cap 4, xI6s4p7 = xI5s4 + --spec-min-p 0.7,
#   xI6s4b10 = xI5s4 + STRATA_PS5_BONUS_AHEAD=10 (the longer draft leaves more time to read the next layer 0)
# p8k, 1,000 tokens; seed order rotated. Answers must stay s7 38645699, s13 820be4d6, s11 1052b9e3, s19 c37415d5.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
EL=/data/models/q38-iq3s-tune6-server/engine.log
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xI6s4p7 xI5s4 --arg=--spec-min-p=0.7
mk xI6s4b10 xI5s4 --env STRATA_PS5_BONUS_AHEAD=10
for c in xI4sh xI5s4 xI6s4p7 xI6s4b10; do [ -e $c.json ] || { echo "no $c.json"; exit 1; }; done
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  n0=$(wc -l < $EL)
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 280 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(tail -n +$n0 $EL | grep -hiE 'cannot|refus|failed|error|requires|writing' | grep -v 'no error' | tail -3 | cut -c1-240 | tr '\n' ' ')"; return 1; }
  lab=n12i6-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock timeout 400 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 380 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window = .*draft [0-9.]+" checks/$lab.engine.log 2>/dev/null | tail -1 | sed -E 's/adapt wait [0-9.]+ \+ //; s/ \+ stage [0-9.]+//; s/actq.*CPU [0-9.]+\]/]/; s/ \+ commit\/emit [0-9.]+//')
  echo "$name s$s | $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'rtok',s.get('reasoning_tokens'),'MB/tok',s.get('decode_mb_per_tok'),'min_avail',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'draft',s.get('draft_rate'),'err',d.get('error'))" 2>&1 | tail -1) | $w"
}
python3 q38_serve_v2.py stop > /dev/null
echo "== p8k 1000 tokens ($(date +%T))"
for a in xI4sh xI5s4 xI6s4p7 xI6s4b10; do run $a 7; done
for a in xI6s4b10 xI6s4p7 xI5s4 xI4sh; do run $a 13; done
for a in xI5s4 xI4sh xI6s4b10 xI6s4p7; do run $a 11; done
for a in xI6s4p7 xI6s4b10 xI4sh xI5s4; do run $a 19; done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xI4sh}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xI4sh})" || echo "server restart FAILED"
echo "BATCH-I6-DONE $(date +%H:%M:%S)"
