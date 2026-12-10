#!/bin/bash
# n12 batch E (12 Nov 2026): exact decode (xG) - stage profile, frequency history kept across requests, lower RAM floor
# for the decode-only hot extension. Arms interleaved per seed by q38_arms.sh order. Run from the rebuild folder.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
echo "== $(date +%H:%M:%S)"
SEEDS="7 13" ./q38_arms.sh xG.json "n12e0 " "n12e1 --env STRATA_PS5_REQUEST_FREQ_RESET=0" "n12e2 --env STRATA_PS5_HOT_FLOOR_MIB=640"
SEEDS=7 ./q38_arms.sh xG.json "n12ep --env STRATA_VERIFY_PROFILE=1"
grep -h "decode timing:\|decode GPU stages\|hot extension sized\|adaptive hot extension" checks/n12ep-p8k-1000-s7.engine.log | cut -c1-700
for a in e0 e1 e2; do for s in 7 13; do echo "$a s$s: $(grep -h 'adaptive hot extension' checks/n12$a-p8k-1000-s$s.engine.log | tail -1 | grep -o '\-> [0-9]* MiB') min_avail=$(python3 -c "import json;d=json.load(open('checks/n12$a-p8k-1000-s$s.json'));s=d.get('summary',d);print(s.get('min_available'))")"; done; done
python3 q38_serve_v2.py stop > /dev/null
echo "BATCH-E-DONE $(date +%H:%M:%S)"
