#!/bin/bash
# n12 batch X (13 Nov 2026): a broader drafter usage profile for the keep set (STRATA_PS5_MTP_KEEP). The 256 / 320 sets
# came from one run (p8k seed 7: the Snake-game code task). Here: all 512 drafter experts in RAM, STRATA_PS5_MTP_HIST=1,
# on the prose task ('reason'), the short code task and a 2K prompt; the counts are summed with the p8k s7 profile.
# Then the new 256 set against the old one on runs NOT in the profile (reason s29, p8k s23): draft acceptance and speed.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
B=${BASE:-xVh}
python3 q38_serve_v2.py stop > /dev/null
mk() { [ -e $1.json ] || python3 q38_make_config.py $2.json $1.json "${@:3}" > /dev/null; }
mk xXp $B --unset-env STRATA_PS5_MTP_KEEP --env STRATA_PS5_MTP_HIST=1
prof() { fx=$1; s=$2; tk=$3
  python3 q38_serve_v2.py stop > /dev/null
  timeout 300 python3 q38_serve_v2.py start --config $PWD/xXp.json --wait 280 2>&1 | grep -q load_seconds || { echo "xXp $fx s$s: START FAILED"; return; }
  lab=n12x-xXp-$fx-$tk-s$s
  flock -w 900 /data/bench/bench.lock timeout 400 python3 q38_quick_check.py $lab --fixture $fx --tokens $tk --seed $s --timeout 380 > /dev/null 2>&1
  grep -h "strata mtp hist:" /data/models/q38-iq3s-tune6-server/engine.log | tail -1 > n12-exact/mtp_hist_${fx}_s$s.txt
  echo "profile $fx s$s: $(awk '{s=0; for(i=4;i<=NF;i++) s+=$i; print s, "picks"}' n12-exact/mtp_hist_${fx}_s$s.txt) | $(grep -h -oE 'drafts accepted [0-9]+ of [0-9]+' checks/$lab.engine.log | tail -1)"
}
prof reason 7 1000
prof short 11 1000
prof p2k 13 1000
python3 - <<'PY'
from pathlib import Path
d = Path('n12-exact')
tot = [0] * 512
for f in ['mtp_hist_s7.txt', 'mtp_hist_reason_s7.txt', 'mtp_hist_short_s11.txt', 'mtp_hist_p2k_s13.txt']:
    line = (d / f).read_text().strip().splitlines()[-1]
    c = [int(x) for x in line.split(':', 1)[1].split()]
    assert len(c) == 512, f
    tot = [a + b for a, b in zip(tot, c)]
(d / 'mtp_hist_mix.txt').write_text('strata mtp hist: ' + ' '.join(map(str, tot)) + '\n')
PY
python3 n12-exact/mtp_keep.py n12-exact/mtp_hist_mix.txt /tmp 256 > /dev/null && cp /tmp/mtp_keep_256.txt n12-exact/mtp_keep_mix256.txt
python3 n12-exact/mtp_keep.py n12-exact/mtp_hist_mix.txt /tmp 192 224 256 288 320 | sed 's/^/mix: /'
python3 - <<'PY'
a = set(open('n12-exact/mtp_keep_256.txt').read().split()); b = set(open('n12-exact/mtp_keep_mix256.txt').read().split())
print(f'old 256 vs mix 256: {len(a & b)} shared')
PY
mk xXm $B --env STRATA_PS5_MTP_KEEP=$PWD/n12-exact/mtp_keep_mix256.txt
run() { name=$1; fx=$2; s=$3
  python3 q38_serve_v2.py stop > /dev/null
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 280 2>&1 | grep -q load_seconds || { echo "$name $fx s$s: START FAILED"; return; }
  lab=n12x-$name-$fx-1000-s$s
  flock -w 900 /data/bench/bench.lock timeout 400 python3 q38_quick_check.py $lab --fixture $fx --tokens 1000 --seed $s --timeout 380 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  acc=$(grep -h -oE "drafts accepted [0-9]+ of [0-9]+" checks/$lab.engine.log 2>/dev/null | tail -1)
  echo "$name $fx s$s $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'MB/tok',s.get('decode_mb_per_tok'),'sha',s.get('answer_sha256','')[:8],'err',d.get('error'))") | $w | $acc"
}
for a in $B xXm; do run $a reason 29; done
for a in xXm $B; do run $a p8k 23; done
python3 q38_serve_v2.py stop > /dev/null
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/${SERVE:-$B}.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted (${SERVE:-$B})"
echo "BATCH-X-DONE $(date +%H:%M:%S)"
