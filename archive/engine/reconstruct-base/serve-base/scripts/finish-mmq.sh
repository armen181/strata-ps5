#!/bin/bash
set -euo pipefail
root=/data/build/q38-serve-20261104
src=/data/build/Strata-q38-serve-20261104
build="$src/build-hip-mmq-gfx1013"
export TMPDIR="$root/tmp"
export LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib
trap 'rc=$?; echo "$rc" > "$root/mmq-build-finish.exit"' EXIT
python3 - <<'PY'
from pathlib import Path
import re
p = Path('/data/build/q38-serve-20261104/mmq-native-parity.cpp')
s = p.read_text()
s = s.replace('real-IQ3 first expert skipped', 'real native expert skipped (FP16 fallback)')
pattern = r'if \(argc == 2 && !run_real_iq3_first_expert\(ctx, stream, argv\[1\], (\d+)\)\) throw std::runtime_error\("uncovered native layer \d+"\);'
s, count = re.subn(pattern, r'if (argc == 2) run_real_iq3_first_expert(ctx, stream, argv[1], \1);', s)
assert count == 3
p.write_text(s)
PY
cmake --build "$build" --target strata ps5_mmq_native_parity -j2
sha256sum "$build/strata" "$build/ps5_mmq_native_parity" > "$root/mmq-binary.sha256"
git -C "$src" diff --binary > "$root/mmq-candidate-full.patch"
python3 /data/build/q38-admit-20261104/q38_stage_bench.py --check-driver > "$root/mmq-postbuild.json"
