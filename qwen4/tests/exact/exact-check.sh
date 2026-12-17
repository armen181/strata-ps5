#!/bin/bash
# exact-check.sh [TAG]: the exact-output proof of this setup. Greedy CLI decode of three prompts (code, capital, an 8K
# prompt) with the default config's engine switches; the output hashes must be the reference ones. Since 9 Dec 2026 every
# speed change was accepted only if these stayed the same (plus a teacher-forced logit comparison: docs/08-tests.md).
# STOP THE SERVER FIRST: sudo systemctl stop qwen4   (start it again afterwards). Takes about 3 minutes.
HERE=$(cd "$(dirname "$0")" && pwd)
TAG=${1:-check}
export STRATA_LOOKAHEAD=0 STRATA_PS5_MMVQ_WAVE=2 STRATA_ROUTE_WIN=1 STRATA_EXP_MODE=8 STRATA_PS5_PCIE_FULL=1 \
       STRATA_VERIFY_DEVICE_PLAN=1 STRATA_PS5_STAGE_GROW=768
export DEC_OVR="STRATA_SPEC_COST=0 STRATA_PS5_RAM_TAIL_MIB=1200 STRATA_PS5_HOLD_STAGE_CAP=128"
# each n-gram table has its own reference; PLE=FILE tests another one than the installed (the shard 2 link)
PLE=$(readlink -f "${PLE:-/data/models/qwen4-35b-a3b-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf}")
case "$PLE" in
  *-BF16.gguf) REF="code 9066aac3|capital c7a0c38d|8k 5c3a0684" ;;
  *-Q8_0.gguf) REF="code aad975d7|capital 8e69f350|8k 248d8b9d" ;;
  *) echo "no reference for $PLE"; exit 2 ;;
esac
echo "n-gram table: $(basename "$PLE")"
out=$("$HERE/dec.sh" "$TAG" --kv int8 --resident-budget-gib 3.3 --vision --ple-gguf "$PLE")
echo "$out"
ok=1
IFS='|' read -ra WANT <<< "$REF"
for want in "${WANT[@]}"; do
  set -- $want
  echo "$out" | grep -q -- "-$1: .* out $2," || { echo "MISMATCH: $1 should give $2"; ok=0; }
done
[ $ok = 1 ] && echo "EXACT: all three outputs match the reference (${REF//|/, })"
[ $ok = 1 ]
