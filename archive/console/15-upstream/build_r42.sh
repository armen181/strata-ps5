#!/bin/bash
# build_r42.sh - unit tests of the 1 Dec 2026 patches, then build engine variant r42 (= r41 + 15-upstream).
# Run on the console from the console folder: cd /data/build/q38-iq3s-rebuild-20261110 && bash 15-upstream/build_r42.sh
# It stops the model server first (compiling needs the RAM) and does not start it again.
set -e
cd /data/build/q38-iq3s-rebuild-20261110
T=/data/build/Strata-q38-serve-20261104
K=15-upstream/kernels
D=15-upstream/draft
OUT=/data/build/q38-r42-tests
mkdir -p "$OUT"
python3 q38_serve_v2.py stop > /dev/null || true

echo "== 1. GPU unit tests (integer identity of the kernel changes)"
/opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -x hip $K/test_iq_sign.hip -I$T/include -o $OUT/test_iq_sign
$OUT/test_iq_sign $T/third_party/ggml/ggml-common.h          # must print "test_iq_sign: PASS"
/opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -x hip $K/test_sampler_u8.hip -o $OUT/test_sampler_u8
$OUT/test_sampler_u8                                         # must print "test_sampler_u8: PASS"

echo "== 2. host unit tests (drafting rule, timeout, MTP head buffer, MMQ id table, miss groups)"
for t in test_window_rule test_verify_timeout test_mtp_head_row_cap test_mmq_ids_rows; do
    c++ -std=c++20 -O1 -Wall -I$D $D/$t.cpp -o $OUT/$t && $OUT/$t
done
TMPDIR=$OUT python3 -I 15-upstream/read/test_miss_groups.py | tail -1

echo "== 3. build r42 ($(grep -cv '^#' variants/r42.txt) patches)"
export Q38_EXACT_SHA=${Q38_EXACT_SHA:-$(sha256sum /data/build/q38-iq3s-tune5-20261106/combohc-build/strata | cut -d' ' -f1)}
python3 q38_variant_build.py r42 $(grep -v '^#' variants/r42.txt) 2>&1 | tail -8
echo "BUILD-R42-DONE $(date +%H:%M:%S): /data/build/q38-variants-20261110/r42/v/t5/combohc-build/strata"
