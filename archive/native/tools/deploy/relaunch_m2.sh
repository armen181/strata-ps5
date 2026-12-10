#!/usr/bin/env bash
# Relaunch the title with the M.2 visible at /m2: force-unmount old /m2 mounts,
# relaunch (kills only PPSA99584), mount /m2 into the new sandbox, wait for /health.
# Usage: tools/deploy/relaunch_m2.sh [CONF]   (uploads CONF as engine.conf first)
set -uo pipefail
cd "$(dirname "$0")/../.."
run() { python3 -c "
import sys, json; sys.path.insert(0,'tools')
from console import run_elf
from pathlib import Path
meta, out = run_elf('<ps5-ip>', 9021, Path('$1'), timeout=20)
print(json.dumps(meta.get('result', {'error': meta.get('error')})))"; }
[[ $# -ge 1 ]] && python3 tools/deploy/deploy.py conf "$1"
run build-ps5-readbench/sandbox-m2-unmount-force.elf
python3 tools/deploy/deploy.py relaunch >/dev/null 2>&1
sleep 8
run build-ps5-readbench/sandbox-m2-mount.elf
python3 tools/deploy/deploy.py wait --timeout 300
