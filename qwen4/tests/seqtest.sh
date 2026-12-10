#!/bin/bash
# seqtest.sh CONFIG TAG [ENV=VAL ...]: a fresh server from CONFIG (+ env, cost rule off, decode timing on), three greedy questions in
# order; prints the answers' hashes and the decode window time of each request. Exact comparisons: fresh server, same order.
cd /data/build/q4/ps5 || exit 1
CFG=$1; TAG=$2; shift 2
python3 - "$CFG" "$TAG" "$@" <<"PY"
import json, sys
c = json.load(open(sys.argv[1]))
c["env"]["STRATA_SPEC_COST"] = "0"; c["env"]["STRATA_DECODE_TIMING"] = "1"
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1); c["env"][k] = v
c["log"] = f"/data/build/q4/ps5/engine-seq-{sys.argv[2]}.log"
json.dump(c, open(f"/data/build/q4/ps5/cfg-seq-{sys.argv[2]}.json", "w"), indent=1)
PY
rm -f engine-seq-$TAG.log
./q4serve.sh stop > /dev/null 2>&1
./q4serve.sh start /data/build/q4/ps5/cfg-seq-$TAG.json > /dev/null 2>&1 || { echo "$TAG: start failed"; exit 1; }
h=""
for q in "Write a Python function that merges two sorted lists, with a short explanation." "Explain in five sentences why the sky is blue." "Name three rivers in Armenia and describe each in two sentences."; do
  r=$(python3 text_test.py "$q"); h="$h $(echo $r | awk "{print \$3}")"
done
./q4serve.sh stop > /dev/null 2>&1
echo "$TAG: answers$h | ms/window per request: $(grep -a "strata decode timing" engine-seq-$TAG.log | sed -E "s/.* ([0-9.]+) ms\/window = adapt wait ([0-9.]+) .*adapt join ([0-9.]+).*/\1(aw \2 aj \3)/" | tr "\n" " ")"
