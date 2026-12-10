#!/bin/bash
# n12 batch I4 (13 Nov 2026): IQ2_XS round 2, the drafter. Batch I3 showed the draft is 5.1 ms a window on IQ2_XS
# (3.7 on IQ3_S) and does not move with --mtp-draft-vocab: STRATA_MTP_FULL_HEAD=1 drafts over the whole vocabulary
# (the main head, 248,320 IQ4_XS rows, 338 MB a step) unless STRATA_PS5_MTP_SL's in-place shortlist is on, and that
# needed a Q6_K head. r41 = r40 + mtp-sl-iq4xs (the shortlist over an IQ4_XS head too).
# 0. build r41; unit test of the shortlist kernels (IQ4_XS new, Q6_K unchanged) against a CPU reference: must PASS
#   xI4c  = xI2b on r41 (control)
#   xI4s  = xI4c + STRATA_PS5_MTP_SL=draft_vocab_en32.bin, STRATA_PS5_EMBED_COMPACT_ROWS=16384 (as xXm)
#   xI4sh = xI4s + hot extension cap 4608 MiB (batch I3: -1.7% bytes per token)
#   xI4n  = xI2b without STRATA_MTP_FULL_HEAD, --mtp-draft-vocab draft_vocab_en32.bin (config only, r39: a Q4_0 copy
#           of the 33,088 rows, no context slots)
#   xI4x  = xXm on r41: the IQ3_S answer must stay 23312b78 (s7)
# p8k, 1,000 tokens, seeds 7 and 13 interleaved; IQ2_XS answers must stay 38645699 (s7) and 820be4d6 (s13).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
export LD_LIBRARY_PATH=/home/ps5/compat:${LD_LIBRARY_PATH}
VR=/data/build/q38-variants-20261110
EXE=$VR/r41/v/t5/combohc-build/strata
EL=/data/models/q38-iq3s-tune6-server/engine.log
lan() {
  python3 q38_serve_v2.py stop > /dev/null
  Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/$1.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted ($1)" || echo "server restart FAILED ($1)"
  echo "BATCH-I4-DONE $(date +%H:%M:%S)"
}
python3 q38_serve_v2.py stop > /dev/null
if [ ! -x $EXE ]; then
  PL="$(python3 -c "import json;print(' '.join(json.load(open('$VR/r40/variant.json'))['patches']))") mtp-sl-iq4xs"
  echo "== build r41 ($(date +%T))"
  flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r41 $PL > /data/build/q38-n12-r41-build.log 2>&1
  [ -x $EXE ] || { echo "r41 build FAILED: $(grep -m5 -iE 'error|assert' /data/build/q38-n12-r41-build.log | cut -c1-300 | tr '\n' ' ')"; lan xI2b; exit 1; }
fi
echo "r41 $(date +%T) sha256 $(sha256sum $EXE | cut -c1-16)"
echo "== unit test"
/opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -x hip n12-exact/test_mtp_sl.hip $VR/r41/v/t5/ecap-rank-build/ps5_mtp_sl.hip --hip-link -L/opt/rocm/lib -lamdhip64 -o /data/build/test_mtp_sl > /data/build/test_mtp_sl.build.log 2>&1 || { echo "test build FAILED: $(head -c 600 /data/build/test_mtp_sl.build.log)"; lan xI2b; exit 1; }
/data/build/test_mtp_sl || { echo "unit test FAILED: stop"; lan xI2b; exit 1; }
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xI4c xI2b --exe $EXE
mk xI4s xI4c --env STRATA_PS5_MTP_SL=$PWD/draft_vocab_en32.bin --env STRATA_PS5_EMBED_COMPACT_ROWS=16384
mk xI4sh xI4s --env STRATA_PS5_HOT_MAX_MIB=4608 --env STRATA_PS5_DECODE_HOT_MIB=4608
mk xI4n xI2b --unset-env STRATA_MTP_FULL_HEAD --arg=--mtp-draft-vocab=$PWD/draft_vocab_en32.bin
mk xI4x xXm --exe $EXE
for c in xI4c xI4s xI4sh xI4n xI4x; do [ -e $c.json ] || { echo "no $c.json"; lan xI2b; exit 1; }; done
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  n0=$(wc -l < $EL)
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 280 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(tail -n +$n0 $EL | grep -hiE 'cannot|refus|failed|error|requires' | grep -v 'no error' | tail -3 | cut -c1-240 | tr '\n' ' ')"; return 1; }
  lab=n12i4-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock timeout 400 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 380 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window = .*draft [0-9.]+" checks/$lab.engine.log 2>/dev/null | tail -1 | sed -E 's/adapt wait [0-9.]+ \+ //; s/ \+ stage [0-9.]+//; s/actq.*CPU [0-9.]+\]/]/; s/ \+ commit\/emit [0-9.]+//')
  hot=$(tail -n +$n0 $EL | grep -oE "hot extension admitted: [0-9]+ slots, [0-9]+ bytes" | tail -1 | awk '{printf "hot %d slots %d MiB", $4, $6/1048576}')
  sl=$(tail -n +$n0 $EL | grep -oE "STRATA_PS5_MTP_SL=[^:]*: the draft head over [0-9]+ shortlisted tokens \+ [0-9]+ context slots, read in place from the [A-Z0-9_]+ head" | tail -1 | sed -E 's/.*over ([0-9]+) shortlisted tokens \+ ([0-9]+) context slots, read in place from the ([A-Z0-9_]+) head/SL \1+\2 \3/')
  echo "$name s$s | $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'prefill',s.get('prefill_tps'),'min_avail',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'draft',s.get('draft_rate'),'err',d.get('error'))" 2>&1 | tail -1) | $hot $sl | $w"
}
echo "== p8k 1000 tokens ($(date +%T))"
for a in xI4c xI4s xI4sh xI4n; do run $a 7; done
for a in xI4n xI4sh xI4s xI4c; do run $a 13; done
run xI4x 7
lan ${SERVE:-xI2b}
