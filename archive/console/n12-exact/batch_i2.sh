#!/bin/bash
# n12 batch I2 (13 Nov 2026, user: "lets now run iq2 version"): Qwen3.8-Flash-Next IQ2_XS on the exact-mode engine.
# 1. stop the LAN server; build the IQ2_XS pack and contiguous pack (q38_iq2xs_prepare_model.py: every expert written,
#    read back and compared with the GGUF bytes)
# 2. xI2 = xXm (engine r39, exact: every routed expert computed) with the IQ2_XS files
#    (the drafter, its vocabularies and the expert profile are separate files, not part of the IQ3_S download)
#    xI2b = xI2 without STRATA_PS5_MTP_SL: the drafter's in-place shortlist reads only a Q6_K head, and IQ2_XS's head
#    is IQ4_XS (first try 10:04: "cannot use draft_vocab_en32.bin"); the drafter then gathers its --mtp-draft-vocab
#    rows (draft_vocab.bin) as Q4_0, the setup before 11 Nov. The compact embedding took its 33,088 fixed rows from
#    that shortlist: 49,472 rows on demand instead (the same 64 MiB)
# 3. short prompt, 64 tokens (does it load and answer), then p8k (8,192-token prompt), 1,000 tokens, thinking on:
#    seeds 7 / 11 xXm then xI2, seeds 13 / 19 xI2 then xXm
# 4. LAN server: the IQ2_XS config when all four of its runs answered, else xXm
cd /data/build/q38-iq3s-rebuild-20261110 || exit 1
I2=/data/models/qwen38-iq2-xs
G=$I2/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS
lan() {
  python3 q38_serve_v2.py stop > /dev/null
  Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 timeout 300 python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/$1.json --host 0.0.0.0 --warm > /dev/null 2>&1 && echo "server restarted ($1)" || echo "server restart FAILED ($1)"
  echo "BATCH-I2-DONE $(date +%H:%M:%S)"
}
python3 q38_serve_v2.py stop > /dev/null
sleep 2
pgrep -x strata > /dev/null && { echo "a strata engine is still running: stop"; exit 1; }
if [ ! -e $I2/contiguous-pack/verified.json ]; then
  echo "== 1. build the IQ2_XS pack ($(date +%T))"
  flock -w 900 /data/bench/bench.lock python3 /data/build/q38_iq2xs_prepare_model.py > /data/build/q38-iq2xs-prep-20261113.log 2>&1
  if [ ! -e $I2/contiguous-pack/verified.json ]; then
    echo "pack build FAILED: $(tail -4 /data/build/q38-iq2xs-prep-20261113.log | cut -c1-300 | tr '\n' ' ')"; lan xXm; exit 1
  fi
  python3 -c "import json;d=json.load(open('$I2/contiguous-pack/verified.json'));print('built', d['bytes'], 'bytes,', d['experts_byte_compared'], 'experts byte-compared in', round(d['elapsed_seconds']), 's; sha256', d['sha256'][:16], '; lowest free RAM', d['min_available_bytes']>>20, 'MiB')"
  echo "built $(date +%T); 60 s for the drive to settle after the 35 GB write"; sleep 60
fi
diff -rq /data/models/qwen38-iq3-s/pack/tokenizer $I2/pack/tokenizer > /dev/null && echo "tokenizer: same files as IQ3_S" || echo "tokenizer: DIFFERENT from IQ3_S"
if [ ! -e xI2.json ]; then
  python3 q38_make_config.py xXm.json xI2.json --arg=--pack=$I2/contiguous-pack --arg=--native=$G-00001-of-00002.gguf --arg=--ple-gguf=$G-00002-of-00002.gguf
  python3 -c "
import json; p = 'xI2.json'; d = json.load(open(p))
d['tokenizer'] = '$I2/pack/tokenizer'; d['model_name'] = 'qwen3.8-flash-next-iq2_xs-ps5'
open(p, 'w').write(json.dumps(d, indent=2) + '\n')"
fi
[ -e xI2b.json ] || python3 q38_make_config.py xI2.json xI2b.json --unset-env STRATA_PS5_MTP_SL --env STRATA_PS5_EMBED_COMPACT_ROWS=49472
run() { name=$1; s=$2; fx=$3; tok=$4
  python3 q38_serve_v2.py stop > /dev/null
  t0=$(date +%s)
  timeout 300 python3 q38_serve_v2.py start --config $PWD/$name.json --wait 280 2>&1 | grep -q load_seconds || { echo "$name $fx s$s: START FAILED $(tail -400 /data/models/q38-iq3s-tune6-server/engine.log | grep -hiE 'cannot|refus|failed|error|requires' | grep -v 'no error' | tail -3 | cut -c1-240 | tr '\n' ' ')"; return 1; }
  t1=$(date +%s)
  lab=n12i2-$name-$fx-$tok-s$s
  flock -w 900 /data/bench/bench.lock timeout 660 python3 q38_quick_check.py $lab --fixture $fx --tokens $tok --seed $s --timeout 640 > /dev/null 2>&1
  w=$(grep -oE "[0-9.]+ tokens/window, [0-9.]+ ms/window" checks/$lab.engine.log 2>/dev/null | tail -1)
  echo "$name $fx s$s load $((t1-t0)) s | $(python3 -c "import json;d=json.load(open('checks/$lab.json'));s=d['summary'];print('decode',s.get('decode_tps'),'think',s.get('reasoning_tps'),'code',s.get('code_tps'),'MB/tok',s.get('decode_mb_per_tok'),'prefill',s.get('prefill_tps'),'min_avail_MiB',(s.get('min_available') or 0)>>20,'sha',s.get('answer_sha256','')[:8],'out',s.get('out'),'draft',s.get('draft_rate'),'err',d.get('error'))" 2>&1 | tail -1) | $w"
  [ $name != xXm ] && python3 -c "import json;d=json.load(open('checks/$lab.json'));t=(d.get('content') or '').strip() or (d.get('reasoning') or '').strip();print('    says:', ' '.join(t.split())[:200])" 2>/dev/null
  return 0
}
echo "== 2. short prompt, 64 tokens ($(date +%T))"
B=${B:-xI2b}
run $B 7 short 64 || { lan xXm; exit 1; }
echo "== 3. p8k, 1,000 tokens ($(date +%T))"
for s in 7 13 11 19; do
  case $s in 7|11) A="xXm $B";; *) A="$B xXm";; esac
  for a in $A; do run $a $s p8k 1000; done
done
SERVE=xXm
python3 -c "
import glob, json, sys
fs = sorted(glob.glob('checks/n12i2-$B-p8k-1000-s*.json'))
sys.exit(0 if len(fs) == 4 and all(not json.load(open(f)).get('error') and json.load(open(f))['summary'].get('answer_sha256') for f in fs) else 1)" && SERVE=$B
lan $SERVE
