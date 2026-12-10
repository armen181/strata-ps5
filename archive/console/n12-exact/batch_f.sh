#!/bin/bash
# n12 batch F (12 Nov 2026): the near-exact frontier - tail skip of only the lowest ranks (0-based rank >= R skipped when
# every row ranks the expert that low and it is not in the 2-slot GPU tier), no entry cap. Quality (teacher-forced KL
# against TF-R0d) and speed. Fresh labels only (q38_arms.sh reuses an existing NAME.json and checks/ label).
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
for R in 7 8 9; do [ -e qK$R.json ] || python3 q38_make_config.py xG.json qK$R.json --env STRATA_ROUTE_TAIL_SKIP=$R > /dev/null; done
python3 q38_serve_v2.py stop > /dev/null
for R in 9 8 7; do
  echo "== TF K$R $(date +%H:%M:%S)"
  flock -w 900 /data/bench/bench.lock python3 q38_quality2.py tf TF-K$R --config "$PWD/qK$R.json" --set tfs 2>&1 | grep -v "rows in"
  python3 q38_quality2.py tf-compare tfs TF-R0d TF-K$R 2>&1 | sed -n 3,6p
done
echo "== speed $(date +%H:%M:%S)"
SEEDS="7 13" ./q38_arms.sh xG.json "n12k9 --env STRATA_ROUTE_TAIL_SKIP=9" "n12k8 --env STRATA_ROUTE_TAIL_SKIP=8" "n12k7 --env STRATA_ROUTE_TAIL_SKIP=7"
python3 q38_serve_v2.py stop > /dev/null
echo "BATCH-F-DONE $(date +%H:%M:%S)"
