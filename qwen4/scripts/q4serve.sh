#!/bin/bash
# Start / stop / status of the Qwen4-35B-A3B server on the PS5 (Strata's own Python server + the strata engine, gfx1013).
#
#   q4serve.sh start [CONFIG] [--lan | --lan-open]   default config: /data/build/q4/ps5/q4-default.json
#                                                    --lan listens on 0.0.0.0 with an API key (in /data/build/q4/server/api_key),
#                                                    --lan-open on 0.0.0.0 without one (anyone on the LAN can use it)
#   q4serve.sh stop | status | log
#
# qwen4.service runs "q4serve.sh start $QWEN4_CONFIG --lan-open" at boot; stop the service before starting by hand.
# Only one model server fits in the PS5's RAM: stop anything else that uses the GPU first.
set -u
Q4=/data/build/q4
SRC=${Q4_SRC:-$Q4/Strata-v0229}   # Strata v0.2.29 + qwen4/ps5-qwen4-strata-v0229.patch (its terminal/ is the server)
STATE=$Q4/server
CFG=${2:-$Q4/ps5/q4-default.json}
PORT=${Q4_PORT:-8095}
mkdir -p "$STATE"

health() { curl -s -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null; }

case "${1:-status}" in
start)
  if [ -f "$STATE/server.pid" ] && kill -0 "$(cat "$STATE/server.pid")" 2>/dev/null; then echo "already running (pid $(cat "$STATE/server.pid"))"; exit 0; fi
  HOST=127.0.0.1
  KEYARGS=(--no-api-key)
  if [ "${3:-}" = "--lan-open" ] || [ "${2:-}" = "--lan-open" ]; then
    [ "${2:-}" = "--lan-open" ] && CFG=$Q4/ps5/q4-default.json
    HOST=0.0.0.0
  elif [ "${3:-}" = "--lan" ] || [ "${2:-}" = "--lan" ]; then
    [ "${2:-}" = "--lan" ] && CFG=$Q4/ps5/q4-default.json
    HOST=0.0.0.0
    [ -f "$STATE/api_key" ] || { umask 077; head -c 24 /dev/urandom | base64 | tr -d '/+=' > "$STATE/api_key"; }
    KEYARGS=(--api-key "$(cat "$STATE/api_key")")
  fi
  cd "$SRC/terminal" || exit 1
  export HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1
  nohup python3 -m serve.server --engine strata --config "$CFG" --host "$HOST" --port "$PORT" \
        --tokenizer /data/models/qwen4-35b-a3b/strata-tok/tokenizer "${KEYARGS[@]}" >> "$STATE/server.log" 2>&1 &
  echo $! > "$STATE/server.pid"
  for i in $(seq 1 90); do
    sleep 2
    h=$(health)
    if echo "$h" | grep -q '"ok"\|"ready"'; then echo "ready after $((i*2)) s on $HOST:$PORT: $h"; exit 0; fi
    kill -0 "$(cat "$STATE/server.pid")" 2>/dev/null || { echo "server exited; last log lines:"; tail -30 "$STATE/server.log"; exit 1; }
  done
  echo "not ready after 180 s; last log lines:"; tail -30 "$STATE/server.log"; exit 1 ;;
stop)
  if [ -f "$STATE/server.pid" ]; then
    pid=$(cat "$STATE/server.pid")
    kill "$pid" 2>/dev/null
    for i in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -9 "$pid" 2>/dev/null
    rm -f "$STATE/server.pid"
  fi
  # an engine left behind by a killed server
  for p in $(pgrep -x "strata|strata-host"); do kill "$p"; done   # the served engine names itself strata-host
  sleep 3
  echo "stopped; MemAvailable $(awk '/MemAvailable/ {printf "%d MiB", $2/1024}' /proc/meminfo)" ;;
status)
  echo "health: $(health || echo unreachable)"
  e=$(pgrep -a -x "strata|strata-host" | cut -c1-160); echo "engine: ${e:-none}"
  echo "MemAvailable $(awk '/MemAvailable/ {printf "%d MiB", $2/1024}' /proc/meminfo), GTT $(( $(cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -1 || echo 0) >> 20 )) MiB" ;;
log)
  tail -50 "$STATE/server.log" ;;
*) echo "usage: $0 start|stop|status|log"; exit 2 ;;
esac
