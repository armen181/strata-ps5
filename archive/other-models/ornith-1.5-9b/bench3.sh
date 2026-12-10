#!/bin/bash
# Ornith-1.5-9B Q5_K_M, phase 3: self-speculative decoding from n-grams (no draft model; the output distribution is
# unchanged because the model checks every drafted token). BACKEND / BASE from phase 2. 8K prompt, 1000 tokens, seeds 7 13.
cd /data/build/ornith || exit 1
B=${BACKEND:-vk}
BASE=${BASE:--fa on -c 16384}
echo "== n-gram speculation on $B ($(date +%T))"
for c in "nmod|--spec-type ngram-mod" "nsim|--spec-type ngram-simple" "nmapk|--spec-type ngram-map-k" "ncache|--spec-type ngram-cache" \
         "nmod8|--spec-type ngram-mod --spec-draft-n-max 8" "nsim8|--spec-type ngram-simple --spec-draft-n-max 8"; do
  IFS='|' read n a <<< "$c"
  bash run_srv.sh "$n" "$B" "$BASE $a" 7 13
  grep -iE "error|not supported|disabl" srv-$n.log | grep -viE "no error" | head -2 | cut -c1-200
done
echo "BENCH3-DONE $(date +%T)"
