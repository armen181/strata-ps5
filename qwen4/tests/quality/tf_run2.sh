#!/bin/bash
# tf_run2.sh TAG BASE_CONFIG [SPEC] [ENV=VAL ...]: one server with BASE_CONFIG + teacher-forced logging (--short-read: every prompt
# token through the decode's verify windows, STRATA_LOGPOS rows with the top 64 and the full-logit hash), the corpus requests
# in order, then stop.  Rows land in /data/build/q4/ps5/qproof/lp-TAG.tsv
Q=/data/build/q4/ps5/qproof
TAG=$1; BASE=$2; SPEC=${3:-}; shift 3 2>/dev/null || shift $#
cd $Q || exit 1
python3 - "$TAG" "$BASE" "$SPEC" "$@" <<"PY"
import json, sys
tag, base, spec, extra = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
c = json.load(open(base))
a = c["args"]
if spec:
    a[a.index("--spec") + 1] = spec
a += ["--short-read", "100000"]
c["env"]["STRATA_LOGPOS"] = f"/data/build/q4/ps5/qproof/lp-{tag}.tsv"
c["env"]["STRATA_LOGPOS_TOPK"] = "64"
c["env"]["STRATA_LOGPOS_HASH"] = "1"
for kv in extra:
    k, v = kv.split("=", 1)
    c["env"][k] = v
c["engine_silence_s"] = 0
json.dump(c, open(f"/data/build/q4/ps5/qproof/cfg-{tag}.json", "w"), indent=1)
PY
rm -f lp-$TAG.tsv
/data/build/q4/ps5/q4serve.sh stop > /dev/null 2>&1
for i in $(seq 1 60); do [ $(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo) -gt 12000 ] && break; sleep 2; done
/data/build/q4/ps5/q4serve.sh start $Q/cfg-$TAG.json > start-$TAG.log 2>&1 || { echo "$TAG: start failed"; tail -5 start-$TAG.log; exit 1; }
low=99999
for r in ${CORPUS:-corpus}/*.json; do
  t0=$(date +%s)
  curl -s -m 3600 http://127.0.0.1:8095/v1/chat/completions -H "Content-Type: application/json" -d @$r > resp-$TAG-$(basename $r) &
  C=$!
  while kill -0 $C 2>/dev/null; do
    m=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo); [ $m -lt $low ] && low=$m
    if [ $m -lt 250 ]; then echo "GUARD: MemAvailable $m MiB, stopping"; /data/build/q4/ps5/q4serve.sh stop; break 2; fi
    sleep 1
  done
  echo "$TAG $(basename $r): $(( $(date +%s) - t0 )) s, rows $(wc -l < lp-$TAG.tsv)"
done
/data/build/q4/ps5/q4serve.sh stop > /dev/null 2>&1
echo "$TAG: done, $(wc -l < lp-$TAG.tsv) rows, lowest MemAvailable $low MiB"
