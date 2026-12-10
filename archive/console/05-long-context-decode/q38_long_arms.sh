#!/bin/bash
# q38_long_arms.sh BASE.json "NAME make_config-args..." ... (round-2 spec 05): q38_arms.sh for long prompts.
# Each arm, each seed in $SEEDS, on a fresh server; the first request is $FIX (default p64k, $TOKENS outputs, $TIMEOUT s);
# with SECOND=p8k a second request on the same server follows (the KV trim and the hot re-admission after a long one).
# Prints one line per request with the decode/prefill numbers, the window line, the QSA stages (STRATA_VERIFY_PROFILE=1
# in the arm), the KV-streaming line, the RAM floor and every refusal/guard line.
# Copy next to q38_arms.sh (with q38_long_check.py) in /data/build/q38-iq3s-rebuild-20261110/.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
BASE=$1; shift
SEEDS=${SEEDS:-"7 13"}; TOKENS=${TOKENS:-1000}; FIX=${FIX:-p64k}; TIMEOUT=${TIMEOUT:-1500}; SECOND=${SECOND:-}
one() {   # label fixture
  local lab=$1 fix=$2 out
  out=$(flock -w 1800 /data/bench/bench.lock timeout $((TIMEOUT + 60)) python3 q38_long_check.py "$lab" --fixture "$fix" \
        --tokens "$TOKENS" --seed "$s" --timeout "$TIMEOUT" 2>&1)
  v() { echo "$out" | grep -oE "\"$1\": [^,]+" | head -1 | sed 's/.*: //'; }
  local L=checks/$lab.engine.log
  local w q k
  w=$(grep -oE "[0-9]+ windows, avg T [0-9.]+, [0-9.]+ tokens/window, [0-9.]+ ms/window = .*draft [0-9.]+" "$L" 2>/dev/null | tail -1 \
      | sed -E 's/adapt wait [0-9.]+ \+ //; s/ \+ commit\/emit [0-9.]+//')
  q=$(grep -oE "QSA layers:.*\| total" "$L" 2>/dev/null | tail -1 | grep -oE "(scores\+topk|kv-resolve|attention|waitB) [0-9.]+" | tr '\n' ' ')
  k=$(grep -oE "KV streaming: [0-9.]+% of [0-9]+ block reads hit VRAM, [0-9.]+ MiB read from RAM" "$L" 2>/dev/null | tail -1)
  local ma; ma=$(v min_available | tr -cd '0-9'); ma=$(( ${ma:-0} / 1048576 ))
  echo "$lab decode $(v decode_tps) think $(v reasoning_tps) code $(v code_tps) rtok $(v reasoning_tokens) prefill $(v prefill_tps)" \
       "drafts $(v drafts) MB/tok $(v decode_mb_per_tok) minavail ${ma}MiB" \
       "err $(v error) guard $(v guard) | $w | QSA: $q | $k"
  grep -hE "cannot grow|lazy host copy (grown|trimmed)|hot extension|HOT_ADAPT|OVERFLOW|layer-major (off|admission)|guard|stopped" "$L" \
       2>/dev/null | sed 's/^/    /' | tail -12
}
for arm in "$@"; do
  set -- $arm; name=$1; shift
  [ -e "$name.json" ] || python3 q38_make_config.py "$BASE" "$name.json" "$@" > /dev/null || { echo "$name: config failed"; continue; }
  for s in $SEEDS; do
    python3 q38_serve_v2.py stop > /dev/null
    timeout 200 python3 q38_serve_v2.py start --config "$PWD/$name.json" --wait 180 2>&1 | grep -q load_seconds || {
      echo "$name s$s: START FAILED"; tail -3 /data/models/q38-iq3s-tune6-server/engine.log; continue; }
    one "$name-$FIX-$TOKENS-s$s" "$FIX"
    [ -n "$SECOND" ] && one "$name-$FIX-then-$SECOND-$TOKENS-s$s" "$SECOND"
  done
done
python3 q38_serve_v2.py stop > /dev/null
