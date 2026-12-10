#!/bin/bash
# n12 batch D (12 Nov 2026): exact decode on r24 with the prefill changes (ring 256 + header fold), read-ahead depth
# and window width. Run from the rebuild folder.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
[ -e xF.json ] || python3 q38_make_config.py xS.json xF.json --env STRATA_STAGER_RING=256 --env STRATA_PS5_TURN_FOLD=1 > /dev/null
echo "== decode $(date +%H:%M:%S)"
SEEDS="7 13" ./q38_arms.sh xF.json "n12d0 " "n12d1 --env STRATA_PS5_PRED_AHEAD=8" "n12d2 --arg=--spec=3 --arg=--draft-cap=3"
for a in d0 d1 d2; do for s in 7 13; do echo "$a s$s: $(grep -h 'pred ahead:' checks/n12$a-p8k-1000-s$s.engine.log | tail -1 | cut -c1-200)"; done; done
python3 q38_serve_v2.py stop > /dev/null
echo "BATCH-D-DONE $(date +%H:%M:%S)"
