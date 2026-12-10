#!/bin/bash
# validate.sh CONFIG TAG: a fresh server from CONFIG: the chat benchmark, a 250K needle, three follow-up chats, three pictures
# (after the long one: the reader needs its room then), the reader idling out; RAM and the engine log lines that matter.
cd /data/build/q4/ps5 || exit 1
CFG=$1; TAG=$2
python3 - "$CFG" "$TAG" <<"PY"
import json, sys
c = json.load(open(sys.argv[1])); c["log"] = f"/data/build/q4/ps5/engine-val-{sys.argv[2]}.log"
json.dump(c, open(f"/data/build/q4/ps5/cfg-val-{sys.argv[2]}.json", "w"), indent=1)
PY
L=engine-val-$TAG.log; rm -f $L
./q4serve.sh stop > /dev/null 2>&1
./q4serve.sh start /data/build/q4/ps5/cfg-val-$TAG.json --lan-open 2>&1 | tail -1 | cut -c1-40
echo "== 1 chat benchmark"; python3 q4http_bench.py --effort off --max-tokens 512 --runs 3 --prompts code,prose,math --long 6000 2>&1 | grep -a "median\|lowest"
echo "== 2 250K needle"; ./needle-guard.sh 250000 /data/build/q4/ps5/results/val-$TAG-250k.txt | grep -a "found\|prefill_tok\|lowest"
echo "== 3 follow-up chats"; for i in 1 2 3; do python3 text_test.py; done
echo "== 4 pictures"; P=/data/build/q4/Strata-v0229/terminal/tools/qwen35/pictures
python3 pic_test.py $P/code4217.png "What is written in this picture?" | sed -E "s/usage.*lowest/lowest/" | cut -c1-170
python3 pic_test.py $P/big1024.png "Describe this picture in two sentences." | sed -E "s/usage.*lowest/lowest/" | cut -c1-230
python3 pic_test.py $P/shapes.png "Which shapes and colors?" | sed -E "s/usage.*lowest/lowest/" | cut -c1-170
echo "== 5 reader idles out"; for i in $(seq 1 40); do grep -q "the picture reader is gone" $L && break; sleep 5; done
python3 text_test.py; free -m | sed -n 2p
grep -a "RAM tier\|parts out\|are back\|room for the picture\|hold was refused\|no progress\|K/V trimmed\|FATAL" $L | cut -c1-200
echo "GPU page faults: $(sudo dmesg | grep -ci "page fault")"
