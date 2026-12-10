#!/bin/bash
# n12 batch L (12 Nov 2026): exact decode, where the SSD time goes. (1) the drive alone on the real expert file
# (random 2,046,400 B reads over all 50 GB: depth sweep, 48-step tokens); (2) p8k 1,000-token runs with an in-flight
# probe (20 s of the thinking phase); (3) read-ahead coverage arms (wider rule / limit) and the cost-aware draft
# window with up to 4 drafts (STRATA_SPEC_COST=1). Exact: answers must match.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
BASE=${BASE:-xJ}
F=/data/models/qwen38-iq3-s/contiguous-pack/experts.bin
B=/data/bench/ssd/ssdbench
P=$PWD/n12-exact/inflight_probe
python3 q38_serve_v2.py stop > /dev/null
echo "== drive alone, experts.bin full span, io_uring, temp $(cat /sys/class/nvme/nvme0/hwmon1/temp1_input)"
flock -w 900 /data/bench/bench.lock sh -c "$B rand $F uring 2046400 1,2,4,8,16,32,64 3; $B token $F uring 2046400 7 10 10; $B token $F uring 2046400 4 6 10; $B batch $F uring 2046400 2,4,6,8,12,16 3" 2>&1 | grep '^RES' | sed -E 's/ (off|len|secs|ucpu|scpu|proc_cpu_s_per_GB|sys_busy_s|xfer|eng)=[^ ]*//g' | cut -c1-200
mk() { [ -e $1.json ] || python3 q38_make_config.py $BASE.json $1.json "${@:2}" > /dev/null; }
mk xL1 --env STRATA_PS5_PRED_AHEAD=8 --env STRATA_PS5_PRED_AHEAD_RULE=rank4
mk xL2 --env STRATA_PS5_PRED_AHEAD=8 --env STRATA_PS5_PRED_AHEAD_RULE=weight10
mk xL3 --env STRATA_SPEC_COST=1 --arg=--spec=4 --arg=--draft-cap=4
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 200 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 180 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED"; return; }
  lab=n12l-$name-p8k-1000-s$s
  flock -w 900 /data/bench/bench.lock sh -c "( sleep 34; $P 20 checks/$lab.inflight.txt 0 ) & timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1; wait"
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window = .{0,120}" checks/$lab.engine.log 2>/dev/null | tail -1)
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'MB/tok',s.get('decode_mb_per_tok'),'GB/s',s.get('decode_read_gbs'),'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w"
  python3 n12-exact/inflight_stats.py checks/$lab.inflight.txt checks/$lab.json 2>&1 | sed 's/^/    /'
}
run $BASE 7; run $BASE 13; run xL1 7; run xL1 13; run xL2 7; run xL3 7; run xK64b 7
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-$BASE}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-$BASE})"
echo "BATCH-L-DONE $(date +%H:%M:%S)"
