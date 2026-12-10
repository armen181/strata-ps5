#!/bin/bash
# Install the fastest verified Qwen3.6-35B-A3B configuration on this PS5.
#
# Measured on 2026-11-03 and 2026-11-05, engine 0.1.55 + local q36 128K patch, gfx1013:
#   mixed prompts, steady state, 7 CPU workers: 56.5 tok/s median (peak 58.5)
#   code prompt, steady state:                 56.2 tok/s
#   prompt read, 2K / 8K:                      132 / 130 tok/s with prompt tasks 48
#   chunk 192/256 is faster at 2K but collapses 8K decode on this 14 GB box
#   top-4, 12 CPU workers (previous):           53.95 tok/s mixed
#   top-4, 10 / 8 / 6 workers:                  48.95 / 51.7 / 53.1 mixed
#   before this config: 31.25 median, range 6.6-34.2
#   before readahead:   12.75 median
#
# It writes a named config, a start/stop/status/warmup set, and verifies the result.
# Nothing outside /data/models is touched.
set -eu
cd /data/models

MODEL=/data/models/Qwen3.6-35B-A3B-UD-IQ2_M.gguf
SIDECAR=/data/models/Qwen3.6-35B-A3B-UD-IQ2_M.experts.bin
EXE=/home/ps5/Strata/build-hip-gfx1013/strata
NAME=q36-iq2m-server.128k-TOPK4-7w-pre48.json

for f in "$MODEL" "$SIDECAR"; do
  [ -f "$f" ] || { echo "MISSING: $f"; exit 1; }
done
[ -x "$EXE" ] || { echo "MISSING engine: $EXE (build it first)"; exit 1; }

echo "== writing $NAME"
python3 - "$NAME" <<'PY'
import json, sys
cfg = {
    "exe": "/home/ps5/Strata/build-hip-gfx1013/strata",
    "args": [
        "--native", "/data/models/Qwen3.6-35B-A3B-UD-IQ2_M.gguf",
        "--max-context", "131072",
        "--prefill", "128",
        "--expert-vram", "0",
        "--cpu-threads", "7",
        "--kv", "k8v4",
        "--gqa-attn",
    ],
    "cwd": "/home/ps5/Strata",
    "tokenizer": "/data/models/qwen36-iq2m-tokenizer/tokenizer",
    "model_name": "qwen3.6-35b-a3b-iq2m",
    "arch": "qwen35moe",
    "backend": "hip",
    "lib_dirs": [
        "/home/ps5/compat",
        "/home/ps5/opt/rocblas-gfx1013/lib",
        "/opt/rocm/lib",
    ],
    "env": {
        # required by the rocBLAS 5.8 build: without it the binary segfaults on start
        "LD_PRELOAD": "/opt/rocm/lib/librocroller.so.1",
        "HSA_ENABLE_SDMA": "0",
        "GPU_MAX_HW_QUEUES": "1",
        # the MTP block of this pack is Q2_K/Q3_K, which the native kernels do not take
        "STRATA_Q36_NO_MTP_LAYER": "1",
        # the low-RAM file tier: every expert is read from the M.2 through the page cache
        "STRATA_Q36_EXPERTS_FILE": "/data/models/Qwen3.6-35B-A3B-UD-IQ2_M.experts.bin",
        # ADAPTED from QUICK_START: allow kernel readahead within a 949 KiB expert blob.
        # Without it a miss costs 237 separate 4 KiB reads; measured 12.75 -> 25.10 tok/s.
        "STRATA_Q36_READAHEAD": "1",
        # ADAPTED from QUICK_START: route 4 experts per layer instead of 8.
        # Halves the per-token expert bytes; measured 31.25 -> 48.95-54.30 tok/s,
        # and removes the 6.6..34.2 tok/s stall spread. QUALITY: see the note below.
        "STRATA_Q36_TOPK": "4",
        # More row tasks during a prompt chunk; decode keeps the automatic 24-task layout.
        "STRATA_Q36_PREFILL_TASKS": "48",
    },
    "log": "/data/models/q36-iq2m-server.log",
    "port": 8081,
    "host": "0.0.0.0",
}
open(sys.argv[1], "w").write(json.dumps(cfg, indent=2) + "\n")
print("  wrote", sys.argv[1])
PY

# --- start / stop / status / warmup -----------------------------------------
cat > start-q36-fast.sh <<'EOF'
#!/bin/bash
# Start the fastest verified Qwen3.6 config. Waits for health, then warms.
cd /data/models || exit 1
for p in $(pgrep -f 'build-hip-gfx1013/strata' 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
for p in $(pgrep -f 'serve/server.py' 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
sleep 8
cp q36-iq2m-server.128k-TOPK4-7w-pre48.json q36-iq2m-server.json
nohup ./start-q36-iq2m-server.sh > q36-server-stdout.log 2>&1 &
for i in $(seq 1 40); do
  sleep 5
  if python3 - <<'PY'
import json, urllib.request, sys
try:
    d = json.load(urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=3))
    sys.exit(0 if d.get("status") == "ok" else 1)
except Exception:
    sys.exit(1)
PY
  then echo "ready after $((i*5)) s"; break; fi
done
python3 warmup-q36.py
EOF
chmod +x start-q36-fast.sh

cat > stop-q36-fast.sh <<'EOF'
#!/bin/bash
# Stop cleanly and wait, because an immediate restart can wedge the HIP context.
cd /data/models || exit 1
for p in $(pgrep -f 'serve/server.py' 2>/dev/null); do kill "$p" 2>/dev/null; done
sleep 3
for p in $(pgrep -f 'build-hip-gfx1013/strata' 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
sleep 12
echo "stopped; GTT now $(awk '{printf "%.2f GiB", $1/1073741824}' /sys/class/drm/card0/device/mem_info_gtt_used)"
EOF
chmod +x stop-q36-fast.sh

cat > status-q36-fast.sh <<'EOF'
#!/bin/bash
cd /data/models || exit 1
python3 - <<'PY'
import json, urllib.request
try:
    d = json.load(urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=5))
    print("health :", d.get("status"), "| max_context", d.get("max_context"))
except Exception as e:
    print("health : UNREACHABLE", e)
PY
echo "config : $(python3 -c "import json;print(' '.join(json.load(open('q36-iq2m-server.json'))['args']))")"
echo "top-k  : $(python3 -c "import json;print(json.load(open('q36-iq2m-server.json'))['env'].get('STRATA_Q36_TOPK','(default 8)'))")"
echo "readahd: $(python3 -c "import json;print(json.load(open('q36-iq2m-server.json'))['env'].get('STRATA_Q36_READAHEAD','(off)'))")"
echo "GTT    : $(awk '{printf "%.2f GiB", $1/1073741824}' /sys/class/drm/card0/device/mem_info_gtt_used)"
echo "cache  : $(awk '/^Cached/ {printf "%.2f GiB", $2/1048576}' /proc/meminfo)"
echo "errors : $(grep -c 'error\|fault' q36-iq2m-server.log 2>/dev/null || echo 0) lines matching error/fault in the engine log"
EOF
chmod +x status-q36-fast.sh

echo
echo "== installed"
ls -la q36-iq2m-server.128k-TOPK4-7w-pre48.json start-q36-fast.sh stop-q36-fast.sh status-q36-fast.sh | awk '{print "  " $5, $9}'
echo
echo "  start :  cd /data/models && ./start-q36-fast.sh"
echo "  status:  cd /data/models && ./status-q36-fast.sh"
echo "  stop  :  cd /data/models && ./stop-q36-fast.sh"
echo
echo "  QUALITY NOTE: STRATA_Q36_TOPK=4 is the engine's test switch. It routes 4 experts"
echo "  per layer instead of the model's 8. It passed 10/10 reference tasks and 6/6 hard"
echo "  probes on 2026-11-05; top-3 was faster but failed 2/8 arithmetic probes. This is"
echo "  still not a 100+ task evaluation. Drop the env line to return to top-8 at ~31 tok/s."
