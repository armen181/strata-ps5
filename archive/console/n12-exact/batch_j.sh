#!/bin/bash
# n12 batch J (12 Nov 2026): long-prompt safety of the new exact config xJ (r27, CF_SHAPE=2, hot-dev-margin off,
# GTT 7150, floors 768): p64k and p120k, 16 tokens, seed 7. Then serve xJ if both pass, else restart xG.
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
[ -e xJ.json ] || python3 q38_make_config.py xI.json xJ.json --env STRATA_PS5_CF_SHAPE=2 --env STRATA_PS5_HOT_DEV_MARGIN_MIB=off \
    --env STRATA_PS5_GTT_LIMIT_MIB=7150 --env STRATA_PS5_HOT_ADAPT_FLOOR_MIB=768 --env STRATA_PS5_HOT_FLOOR_MIB=768 > /dev/null
sed -i 's/timeout 280 python3 q38_quick_check.py/timeout ${QC_TIMEOUT:-280} python3 q38_quick_check.py/; s/--timeout 260/--timeout ${QC_INNER:-260}/' q38_arms.sh
ok=1
for F in p64k p120k; do
  SEEDS=7 TOKENS=16 FIX=$F QC_TIMEOUT=1500 QC_INNER=1450 ./q38_arms.sh xJ.json "n12j-$F "
  f=checks/n12j-$F-$F-16-s7; [ -e $f.json ] || f=$(ls -t checks/n12j-$F-*-s7.json 2>/dev/null | head -1 | sed 's/.json$//')
  grep -h "hot extension sized\|-> [0-9]* MiB\|admitted\|cannot grow\|refused\|ERR\|layer-major" $f.engine.log 2>/dev/null | cut -c1-200 | head -6
  python3 -c "import json;d=json.load(open('$f.json'));s=d.get('summary',d);r=d.get('result',d);print('$F', 'prefill', s.get('prefill_tps'), 'min_avail', s.get('min_available'), 'err', r.get('error'))" || ok=0
  python3 -c "import json,sys;d=json.load(open('$f.json'));r=d.get('result',d);sys.exit(1 if r.get('error') else 0)" || ok=0
done
python3 q38_serve_v2.py stop > /dev/null
C=xG.json; [ $ok = 1 ] && C=xJ.json
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/$C --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted ($C)"
echo "BATCH-J-DONE $(date +%H:%M:%S) ok=$ok"
