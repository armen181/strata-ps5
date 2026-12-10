#!/bin/bash
# dec.sh TAG [extra args...]: CLI greedy decode (256 tokens) on the code, capital and 8k prompts with the base env and args of
# ab-env-dep.sh; extra args go after them (the later value wins); env overrides from the caller and DEC_OVR="K=V ...".
# Prints decode speed, tokens per round, the output hash and the lowest MemAvailable. Use exact-check.sh for the proof.
# STOP THE SERVER FIRST (sudo systemctl stop qwen4): two engines do not fit in RAM.
HERE=$(cd "$(dirname "$0")" && pwd)
cd /data/models/qwen4-35b-a3b-gsq-rco || exit 1
source "$HERE/ab-env-dep.sh"
[ -n "${DEC_OVR:-}" ] && export $DEC_OVR
export STRATA_BIN=${STRATA_BIN:-/data/build/q4/build-engine-gfx1013/strata}
T=$1; shift
D=${DEC_DIR:-/data/build/q4/ps5/results/dec}; mkdir -p "$D"
for p in ${PROMPTS:-code capital 8k}; do
  L=$D/$T-$p.log
  PROMPT=$HERE/prompts/prompt-$p.txt NEW=${NEW:-256} "$HERE/run-iq3xxs3.sh" "${ARGS[@]}" "$@" > $L 2>&1
  r=$(grep -E "^speculation" $L | sed -E "s/.* ([0-9.]+) tokens per round.*/\1/"); d=$(grep -E "^decode" $L | sed -E "s/.*-> +//")
  rounds=$(grep -E "^speculation" $L | awk "{print \$2}"); ms=$(grep -E "^decode" $L | awk "{print \$5}")
  w=$(grep -o "decode waited [0-9.]* ms/round" $L); rr=$(grep -o "[0-9.]* ms/round of reading" $L)
  echo "$T-$p: decode $d, $r tok/round, $(python3 -c "print(round($ms/$rounds,1))" 2>/dev/null) ms/round, $w, $rr, out $(grep "^output" $L | md5sum | cut -c1-8), $(grep -o "lowest MemAvailable [0-9]* MiB" $L)"
  grep -m1 -i "WATCHDOG\|page fault\|abort" $L
done
