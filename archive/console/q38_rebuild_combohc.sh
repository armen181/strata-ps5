#!/bin/bash
# Rebuild the selected IQ3_S engine combohc-build/strata (sha256 26ac3d4c...) after the M.2 loss.
# Steps 2, 4, 5, 6 of engine-reconstruct/rebuild.md (steps 1 and 3 were done and checksum-verified).
# Run on the PS5 as ps5. Log: /data/build/q38_rebuild_combohc.log
set -euo pipefail
R=/data/build/engine-reconstruct
SRC=/data/build/Strata-q38-serve-20261104
BUILD=$SRC/build-hip-mmq-gfx1013
T5=/data/build/q38-iq3s-tune5-20261106
T2=/data/build/q38-iq3s-tune2-20261106
export LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib
unset LD_PRELOAD
JOBS=${JOBS:-8}   # 05-toolchain: -j8 about 3.5 min, peak RAM about 5.4 GiB
echo "== configure $(date)"
cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1013 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++ \
  -DCMAKE_PREFIX_PATH='/opt/rocm;/home/ps5/opt/rocblas-gfx1013' \
  -Dhip_DIR=/opt/rocm/lib/cmake/hip -Dhipblas_DIR=/opt/rocm/lib/cmake/hipblas \
  -Drocblas_DIR=/home/ps5/opt/rocblas-gfx1013/lib/cmake/rocblas \
  -DSTRATA_GGML_DIR=/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d \
  -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ_KQUANTS=OFF -DSTRATA_BUILD_TESTS=ON
echo "== build base strata (-j$JOBS) $(date)"
cmake --build "$BUILD" --target strata -j"$JOBS"
echo "== base library hashes vs PS5 record (mismatch is not by itself a source difference)"
(cd / && head -6 "$R/expected-outputs.sha256" | sha256sum -c || true)
run() {
  python3 - "$1" "$2" <<'PY'
import json, os, subprocess, sys
cmd = json.load(open(sys.argv[1]))[int(sys.argv[2])]
env = dict(os.environ, LD_LIBRARY_PATH='/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib')
env.pop('LD_PRELOAD', None)
print('run', sys.argv[1], sys.argv[2], flush=True)
subprocess.run(cmd, cwd='/data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013', env=env, check=True)
PY
}
rm -f "$T5/df2-loan-build/libstrata_engine.a" "$T5/dense-build-bf16-1024/libstrata_prefill.a" \
      "$T5/mmq-down-build/libstrata_mmq.a" "$T5/combohc-build/strata"
echo "== replay: 10 compiles in parallel $(date)"
pids=()
for spec in "$T2/lm-build-v3/commands.json 0" "$T5/tail-build/commands.json 0" \
            "$T5/ecap-rank-build/commands.json 0" "$T5/ecap-rank-build/commands.json 2" \
            "$T5/df2-loan-build/commands.json 0" "$T5/dense-build-bf16-1024/commands.json 0" \
            "$T5/dense-build-bf16-1024/commands.json 1" "$T5/dense-build-bf16-1024/commands.json 2" \
            "$T5/mmq-down-build/commands.json 0" "$T5/loan-chunk1024-build/commands.json 0"; do
  set -- $spec
  run "$1" "$2" &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" = 0 ] || { echo "== a replay compile failed"; exit 1; }
echo "== archives $(date)"
run "$T5/df2-loan-build/commands.json" 2
run "$T5/df2-loan-build/commands.json" 3
run "$T5/dense-build-bf16-1024/commands.json" 3
run "$T5/dense-build-bf16-1024/commands.json" 4
run "$T5/mmq-down-build/commands.json" 1
run "$T5/mmq-down-build/commands.json" 2
echo "== link $(date)"
run "$T5/combohc-build/commands.json" 0
echo "== check $(date)"
(cd / && sha256sum -c "$R/expected-outputs.sha256" || true)
sha256sum "$T5/combohc-build/strata"
echo "== done $(date)"
