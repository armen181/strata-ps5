#!/bin/bash
# n12 batch P (12 Nov 2026): the balance between RAM for the expert cache and SSD reads (user request, 20:30).
# r30 = r29 + hot-cap. Every arm: $BASE (best read-ahead) + dense arena (STRATA_PS5_DENSE_ARENA=1, ~214 MiB back) +
# ring 128 + hot-extension cap 4096 MiB, so the RAM floor alone sets the decode cache. Swept: the RAM decode keeps
# free = STRATA_PS5_HOT_FLOOR_MIB (= STRATA_PS5_HOT_ADAPT_FLOOR_MIB) + 192 MiB growth: floor 1024 / 768 / 640 / 512 / 448
# (keep 1216 / 960 / 832 / 704 / 640 MiB; the server supervisor and the harness stop at MemAvailable < 512 MiB).
# Per run: decode / thinking t/s, SSD MB per token, the hot extension's size, the lowest MemAvailable, swap-in/out
# pages, major faults and memory-pressure stall time (/proc/pressure/memory) during the request. Exact: answers equal.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
BASE=${BASE:-xN2}
python3 q38_serve_v2.py stop > /dev/null
PL="$(python3 -c 'import json;print(" ".join(json.load(open("/data/build/q38-variants-20261110/r29/variant.json"))["patches"]))') hot-cap"
echo "== build r30 ($(date +%T))"
flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b python3 q38_variant_build.py r30 $PL > /data/build/q38-n12-r30-build.log 2>&1
EXE=/data/build/q38-variants-20261110/r30/v/t5/combohc-build/strata
[ -x $EXE ] || { echo "r30 build FAILED: $(tail -3 /data/build/q38-n12-r30-build.log | tr '\n' ' ')"; exit 1; }
echo "r30 $(date +%T) sha256 $(sha256sum $EXE | cut -c1-16)"
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
for f in 1024 768 640 512 448; do
  mk xP$f $BASE --exe $EXE --env STRATA_PS5_DENSE_ARENA=1 --env STRATA_STAGER_RING=128 --env STRATA_PS5_HOT_MAX_MIB=4096 \
     --env STRATA_PS5_DECODE_HOT_MIB=4096 --env STRATA_PS5_HOT_FLOOR_MIB=$f --env STRATA_PS5_HOT_ADAPT_FLOOR_MIB=$f
done
snap() { python3 - <<'PY'
import re
v = dict(l.split() for l in open('/proc/vmstat') if l.split()[0] in ('pswpin', 'pswpout', 'pgmajfault', 'allocstall_normal', 'allocstall_movable'))
for l in open('/proc/pressure/memory'):
    k = l.split()[0]; v['psi_' + k + '_us'] = re.search(r'total=(\d+)', l).group(1)
print(' '.join(f'{k}={x}' for k, x in v.items()))
PY
}
run() { name=$1; s=$2
  python3 q38_serve_v2.py stop > /dev/null
  timeout 200 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 180 2>&1 | grep -q load_seconds || { echo "$name s$s: START FAILED"; return; }
  lab=n12p-$name-p8k-1000-s$s
  b=$(snap)
  flock -w 900 /data/bench/bench.lock timeout 280 python3 q38_quick_check.py $lab --fixture p8k --tokens 1000 --seed $s --timeout 260 > /dev/null 2>&1
  a=$(snap)
  hot=$(grep -h -oE "adaptive hot extension: .*-> [0-9]+ MiB|hot extension admitted: [0-9]+ slots" checks/$lab.engine.log 2>/dev/null | tail -2 | tr '\n' ' ' | sed -E 's/adaptive hot extension: cap ([0-9]+) MiB, available ([0-9]+) MiB, keep ([0-9]+) MiB, GTT [0-9]+ MiB -> ([0-9]+) MiB/avail \2 keep \3 -> hot \4 MiB/')
  mem=$(python3 -c "
b=dict(x.split('=') for x in '$b'.split()); a=dict(x.split('=') for x in '$a'.split())
d={k:int(a[k])-int(b[k]) for k in a if k in b}
print('swap in/out', d.get('pswpin'), '/', d.get('pswpout'), 'majflt', d.get('pgmajfault'), 'allocstall', d.get('allocstall_normal',0)+d.get('allocstall_movable',0), 'psi some/full ms', round(d.get('psi_some_us',0)/1e3,1), '/', round(d.get('psi_full_us',0)/1e3,1))")
  echo "$name s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'MB/tok',s.get('decode_mb_per_tok'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $hot | $mem"
}
for f in 1024 768 640 512 448; do run xP$f 7; done
for f in 448 512 640 768 1024; do run xP$f 13; done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-xS1}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-xS1})"
echo "BATCH-P-DONE $(date +%H:%M:%S)"
