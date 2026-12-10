#!/bin/bash
# n12 batch I3 (13 Nov 2026, user: "start improving iq2 model, we need to get code decode up to 39 t/s"): IQ2_XS round 1.
# Exact mode throughout (every routed expert computed); only settings that do not change the output are varied, so every
# arm must give the control's answer for the same seed.
#   xI3P = xI2b + STRATA_VERIFY_PROFILE=1 + STRATA_PS5_LF_PROF=1: where the GPU's time goes (p8k, 300 tokens, s7)
#   xI3h = xI2b + hot extension cap 4608 MiB (was 4096, reached in every IQ2_XS run with 150-300 MiB more available)
#   xI3v = xI2b + --mtp-draft-vocab draft_vocab_en32.bin (33,088 tokens) instead of draft_vocab.bin (106,299): a smaller
#          Q4_0 draft head (the drafter's in-place shortlist needs a Q6_K head, IQ2_XS has IQ4_XS)
#   xI3a = xI2b + read-ahead 12 + 3 late reads (was 8 + 2): IQ2_XS's reads are 30% smaller, the GPU's share larger
#   xI3s = xI2b + --spec 4 --draft-cap 4 (was 3)
# p8k (8,192-token prompt), 1,000 tokens, thinking on, seeds 7 (control first) and 13 (control last).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
B=xI2b
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xI3P $B --env STRATA_VERIFY_PROFILE=1 --env STRATA_PS5_LF_PROF=1
mk xI3h $B --env STRATA_PS5_HOT_MAX_MIB=4608 --env STRATA_PS5_DECODE_HOT_MIB=4608
mk xI3v $B --arg=--mtp-draft-vocab=$PWD/draft_vocab_en32.bin
mk xI3a $B --env STRATA_PS5_PRED_AHEAD=12 --env STRATA_PS5_PRED_AHEAD_LATE=3
mk xI3s $B --arg=--spec=4 --arg=--draft-cap=4
for c in xI3P xI3h xI3v xI3a xI3s; do [ -e $c.json ] || { echo "no $c.json"; exit 1; }; done
EL=/data/models/q38-iq3s-tune6-server/engine.log
run() { name=$1; s=$2; tok=${3:-1000}
  python3 q38_serve_v2.py stop > /dev/null
  n0=$(wc -l < $EL)
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 280 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(tail -n +$n0 $EL | grep -hiE 'cannot|refus|failed|error|requires' | grep -v 'no error' | tail -3 | cut -c1-240 | tr '\n' ' ')"; return 1; }
  hot=$(tail -n +$n0 $EL | grep -oE "hot extension admitted: [0-9]+ slots, [0-9]+ bytes" | tail -1 | awk '{printf "hot %d slots %d MiB", $4, $6/1048576}')
  lab=n12i3-$name-p8k-$tok-s$s
  flock -w 900 /data/bench/bench.lock timeout 400 python3 q38_quick_check.py $lab --fixture p8k --tokens $tok --seed $s --timeout 380 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window = .*draft [0-9.]+" checks/$lab.engine.log 2>/dev/null | tail -1 | sed -E 's/adapt wait [0-9.]+ \+ //; s/ \+ stage [0-9.]+//; s/actq.*CPU [0-9.]+\]/]/; s/ \+ commit\/emit [0-9.]+//')
  echo "$name s$s | $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'prefill',s.get('prefill_tps'),'min_avail',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'draft',s.get('draft_rate'),'err',d.get('error'))" 2>&1 | tail -1) | $hot | $w"
}
python3 q38_serve_v2.py stop > /dev/null
echo "== profile ($(date +%T))"
run xI3P 7 300
grep -hE "decode GPU stages|ps5 lf split: T=3" checks/n12i3-xI3P-p8k-300-s7.engine.log | tail -3 | cut -c1-1200
echo "== arms, p8k 1000 tokens ($(date +%T))"
for a in $B xI3h xI3v xI3a xI3s; do run $a 7; done
for a in xI3s xI3a xI3v xI3h $B; do run $a 13; done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xI2b}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xI2b})" || echo "server restart FAILED"
echo "BATCH-I3-DONE $(date +%H:%M:%S)"
