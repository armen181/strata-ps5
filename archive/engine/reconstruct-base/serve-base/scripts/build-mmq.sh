#!/bin/bash
set -euo pipefail
root=/data/build/q38-serve-20261104
src=/data/build/Strata-q38-serve-20261104
build="$src/build-hip-mmq-gfx1013"
export TMPDIR="$root/tmp"
mkdir -p "$TMPDIR"
trap 'rc=$?; echo "$rc" > "$root/mmq-build.exit"' EXIT
python3 /data/build/q38-cycle-20261104/q38_server.py stop
python3 /data/build/q38-admit-20261104/q38_stage_bench.py --check-driver > "$root/mmq-prebuild.json"
python3 - <<'PY'
from pathlib import Path
import json
root = Path('/data/build/q38-serve-20261104')
src = Path('/data/build/Strata-q38-serve-20261104')
test = (src / 'tests/hip/prefill_mmq_parity.cpp').read_text()
# Use the project's numerical/stride/bounds screen on one actual expert of
# every format pair in this pack, including partial 256-value down rows.
old = 'if (gt != GGML_TYPE_IQ3_XXS || !supported(gt) || !supported(dt)) {'
assert test.count(old) == 1
test = test.replace(old, 'if (!supported(gt) || !supported(dt)) {')
test = test.replace('const std::string & pack) {', 'const std::string & pack, int wanted) {')
test = test.replace('&& layer == 0)', '&& layer == wanted)')
test = test.replace('real-first-IQ3_XXS-GU', 'real-first-native-GU')
test = test.replace('real-IQ3 first expert skipped', 'real native expert skipped (FP16 fallback)')
test = test.replace('layer=0 expert=0', 'expert=0')
test = test.replace('if (!supported((int) t)) {',
                    'if ((int) t >= GGML_TYPE_COUNT || !supported((int) t)) {')
test = test.replace('    try {\n', '    try {\n        std::cout << std::unitbuf;\n')
old = 'if (argc > 2) throw std::runtime_error("usage: mmq-parity-test [optional-native-pack-dir]");'
assert test.count(old) == 1
test = test.replace(old, 'if (argc == 4 && std::string(argv[2]) == "--window-hashes") argc = 2;\n        ' + old)
pairs = {}
for line in Path('/data/models/q38-speed-assets/contiguous-pack/native_experts.txt').read_text().splitlines():
    if not line or line.startswith('#'): continue
    fields = list(map(int, line.split()[:5]))
    pairs.setdefault(tuple(fields[1:3]), fields[0])
old = 'if (argc == 2) run_real_iq3_first_expert(ctx, stream, argv[1]);'
assert test.count(old) == 1
calls = '\n'.join(f'if (argc == 2) run_real_iq3_first_expert(ctx, stream, argv[1], {layer});'
                  for layer in pairs.values())
test = test.replace(old, calls)
(root / 'mmq-native-parity.cpp').write_text(test)
(root / 'mmq-native-cases.json').write_text(json.dumps(
    [dict(gu_type=k[0], down_type=k[1], layer=v) for k,v in pairs.items()], indent=2) + '\n')
cmake = src / 'CMakeLists.txt'
marker = '# PS5 isolated MMQ native-format screen\n'
assert marker not in cmake.read_text(), 'MMQ experiment already prepared'
with cmake.open('a') as f:
    f.write('\n' + marker + '''if(STRATA_ENABLE_HIP AND STRATA_PREFILL_MMQ)
  add_executable(ps5_mmq_native_parity /data/build/q38-serve-20261104/mmq-native-parity.cpp)
  target_include_directories(ps5_mmq_native_parity PRIVATE "${STRATA_GGML_DIR}/ggml/include")
  target_link_libraries(ps5_mmq_native_parity PRIVATE strata_mmq ggml-base hip::host)
  target_link_options(ps5_mmq_native_parity PRIVATE "-Wl,--as-needed")
endif()
''')
PY
export LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1013 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++ \
  -DCMAKE_PREFIX_PATH='/opt/rocm;/home/ps5/opt/rocblas-gfx1013' \
  -Dhip_DIR=/opt/rocm/lib/cmake/hip -Dhipblas_DIR=/opt/rocm/lib/cmake/hipblas \
  -Drocblas_DIR=/home/ps5/opt/rocblas-gfx1013/lib/cmake/rocblas \
  -DSTRATA_GGML_DIR=/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d \
  -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ_KQUANTS=OFF -DSTRATA_BUILD_TESTS=ON
cmake --build "$build" --target strata ps5_mmq_native_parity -j2
sha256sum "$build/strata" "$build/ps5_mmq_native_parity" > "$root/mmq-binary.sha256"
git -C "$src" diff --binary > "$root/mmq-candidate-full.patch"
python3 /data/build/q38-admit-20261104/q38_stage_bench.py --check-driver > "$root/mmq-postbuild.json"
