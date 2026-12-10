#!/bin/bash
# batch_up1.sh iq2|iq3 - round 1 of the 1 Dec 2026 patches (15-upstream/README.md): every switch alone on r42.
# Needs r42 built (15-upstream/build_r42.sh). Run from /data/build/q38-iq3s-rebuild-20261110.
#
#   iq2: base xI5s4 (IQ2_XS, r41). Answers must stay s7 38645699, s13 820be4d6.
#   iq3: base xXm   (IQ3_S,  r39). Answers must stay s7 23312b78, s13 390ef457.
#
# Arms (each = the base config on the r42 binary, plus):
#   u0      nothing: the build-level kernel changes (iq-fast-sign, iq-mul24, sampler-u8) and the fixes only
#   prio    STRATA_MTP_HIP_PRIO=1                     drafter stream at high priority (in the base engine, never tried)
#   m8      STRATA_EXP_MODE=8                         fused gate/up for the cached experts (IQ2_XS only: it breaks
#                                                     xXm's STRATA_PS5_EXPERT_DOWN)
#   pc35    STRATA_SPEC_PCUM=0.35                     window ends on the drafts' probability product (PR #4856)
#   q5      STRATA_PS5_QSA_ROWS_MAX=5                 5-row windows on the fast QSA rows kernel (IQ2_XS: --spec 4)
#   mba     STRATA_MULTI_BLOCK_ARGMAX=1               multi-block greedy pick on wave32
#   gdn     STRATA_PS5_GDN_LDS=1                      GDN step with an LDS-only barrier (changes nothing numerically
#                                                     by design, but the barrier never ran on gfx10.1: hashes decide)
#   ry      STRATA_PS5_RA_CHUNK_KIB=512 STRATA_PS5_RA_YIELD=1   read-ahead in pieces that give way to demand reads
#   mg2     STRATA_PS5_MISS_GROUPS=2                  a layer's misses computed in two groups as they land
#   ab      STRATA_PS5_ADMIT_BYPASS=1 STRATA_PS5_SPILL_POOL=48  low-score misses not cached (simulator: ~0)
#   hk      STRATA_PS5_HOT_KEEP=1                     hot extension kept across requests (p8k: ~0; it is for turns)
# p8k, 1,000 tokens, seed 7 in arm order, then seed 13 in reverse order (interleaved). Each line also shows the GPU
# queue-eviction time during the run (KFD evicted_ms; "?" if the counters cannot be read without root).
M=${1:?usage: $0 iq2|iq3}
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
R42=/data/build/q38-variants-20261110/r42/v/t5/combohc-build/strata
[ -x $R42 ] || { echo "no r42 binary: run 15-upstream/build_r42.sh first"; exit 1; }
case $M in
    iq2) B=xI5s4; P=u2; H7=38645699; H13=820be4d6; ARMS="u0 prio m8 pc35 q5 mba gdn ry mg2 ab hk" ;;
    iq3) B=xXm;   P=u3; H7=23312b78; H13=390ef457; ARMS="u0 prio pc35 mba gdn ry mg2 ab hk" ;;
    *) echo "usage: $0 iq2|iq3"; exit 2 ;;
esac
EL=/data/models/q38-iq3s-tune6-server/engine.log
mk() { [ -e ${P}$1.json ] || python3 q38_make_config.py $B.json ${P}$1.json --exe $R42 "${@:2}" > /dev/null; }
mk u0
mk prio --env STRATA_MTP_HIP_PRIO=1
mk m8   --env STRATA_EXP_MODE=8
mk pc35 --env STRATA_SPEC_PCUM=0.35
mk q5   --env STRATA_PS5_QSA_ROWS_MAX=5
mk mba  --env STRATA_MULTI_BLOCK_ARGMAX=1
mk gdn  --env STRATA_PS5_GDN_LDS=1
mk ry   --env STRATA_PS5_RA_CHUNK_KIB=512 --env STRATA_PS5_RA_YIELD=1
mk mg2  --env STRATA_PS5_MISS_GROUPS=2
mk ab   --env STRATA_PS5_ADMIT_BYPASS=1 --env STRATA_PS5_SPILL_POOL=48
mk hk   --env STRATA_PS5_HOT_KEEP=1
for a in $ARMS; do [ -e ${P}$a.json ] || { echo "no ${P}$a.json"; exit 1; }; done
evicted() { local f s=0 v; for f in /sys/class/kfd/kfd/proc/*/stats_*/evicted_ms; do [ -e "$f" ] || continue
    v=$(cat "$f" 2>/dev/null) || { echo '?'; return; }; s=$((s + v)); done; echo $s; }
run() { name=$1; s=$2; want=$3
  python3 q38_serve_v2.py stop > /dev/null
  n0=$(wc -l < $EL)
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 280 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED $(tail -n +$n0 $EL | grep -hiE 'cannot|refus|failed|error|requires|writing' | grep -v 'no error' | tail -3 | cut -c1-240 | tr '\n' ' ')"; return 1; }
  lab=up1-$name-p8k-1000-s$s
  e0=$(evicted)
  flock -w 900 /data/bench/bench.lock timeout 400 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 380 > /dev/null 2>&1
  e1=$(evicted)
  ev=$([ "$e0" = '?' ] || [ "$e1" = '?' ] && echo '?' || echo $((e1 - e0)))
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window = .*draft [0-9.]+" checks/$lab.engine.log 2>/dev/null | tail -1 | sed -E 's/adapt wait [0-9.]+ \+ //; s/ \+ stage [0-9.]+//; s/actq.*CPU [0-9.]+\]/]/; s/ \+ commit\/emit [0-9.]+//')
  echo "$name s$s | $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];h=s.get('answer_sha256','')[:8];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'prefill',s.get('prefill_tps'),'min_avail',(s.get('min_available') or 0)>>20,'sha',h,'MATCH' if h=='$want' else 'DIFF','err',d.get('error'))" 2>&1 | tail -1) | evicted_ms +$ev | $w"
}
python3 q38_serve_v2.py stop > /dev/null
echo "== $M p8k 1000 tokens ($(date +%T)); control $B (r41/r39), arms on r42"
run $B 7 $H7
for a in $ARMS; do run ${P}$a 7 $H7; done
for a in $(echo $ARMS | tr ' ' '\n' | tac); do run ${P}$a 13 $H13; done
run $B 13 $H13
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xI5s4}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xI5s4})" || echo "server restart FAILED"
echo "BATCH-UP1-$M-DONE $(date +%H:%M:%S)"
