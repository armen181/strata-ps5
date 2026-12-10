#!/usr/bin/env bash
# Builds the console helper payloads into ps5-native/build-ps5-readbench/.
# Run from ps5-native/ AFTER `bash app/strata/build_engine.sh` (build-pack and
# read-broker link the PS5 build of libps5_native_storage.a it produces).
#
#   readbench-data.elf / readbench-m2.elf  random-read benchmark (read-only)
#   readbench3.elf      kernel AIO / POSIX AIO / one reader per device
#   statfs.elf          real free space of /data, /user, /mnt/ext1
#   wbench.elf          4 GB write benchmark in /data/strata (deleted after)
#   loopback.elf        127.0.0.1 TCP throughput, 1.44 MB messages
#   build-pack.elf      builds /data/strata/models/qwen38-iq2-xs/experts.pack
#   build-pack-m2.elf   builds /mnt/ext1/strata-native/models/qwen38-iq2-xs/experts.pack
#   read-broker.elf     serves the M.2 pack on 127.0.0.1:29138 (keeps running)
#
# Run one with:  python3 -c "import sys; sys.path.insert(0,'tools'); from console import run_elf; \
#   from pathlib import Path; print(run_elf('<ps5-ip>', 9021, Path('build-ps5-readbench/X.elf'), timeout=900)[0])"
set -euo pipefail
cd "$(dirname "$0")/../.."
SDK=${PS5_PAYLOAD_SDK:-build-deps/title-src/PS5_Vulkan/.deps/native/ps5-payload-sdk}
LIB=.cache/engine-build/compute/libps5_native_storage.a
OUT=build-ps5-readbench
mkdir -p "$OUT"
CXX="$SDK/bin/prospero-clang++ -std=c++17 -O2 -D_FILE_OFFSET_BITS=64"
CC="$SDK/bin/prospero-clang -O2"
LIBFLAGS="-fexceptions -fcxx-exceptions -frtti -DSTRATA_PS5_NATIVE_TARGET=1 -I include"

$CXX '-DSTRATA_READBENCH_DIR="/data/strata/models/qwen38-iq2-xs"' src/native_readbench.cpp -o $OUT/readbench-data.elf -lpthread
$CXX '-DSTRATA_READBENCH_DIR="/mnt/ext1/strata-native/models/qwen38-iq2-xs"' src/native_readbench.cpp -o $OUT/readbench-m2.elf -lpthread
$CXX src/native_readbench3.cpp -o $OUT/readbench3.elf -lpthread -lkernel
$CC tools/deploy/payloads/statfs.c -o $OUT/statfs.elf
$CC tools/deploy/payloads/wbench.c -o $OUT/wbench.elf
$CXX tools/deploy/payloads/loopback.cpp -o $OUT/loopback.elf -lpthread
[[ -f $LIB ]] || { echo "missing $LIB: run app/strata/build_engine.sh first" >&2; exit 2; }
$CXX $LIBFLAGS -I tools/deploy/payloads src/native_build_pack.cpp $LIB -lpthread -lkernel -o $OUT/build-pack.elf
$CXX $LIBFLAGS -I tools/deploy/payloads '-DSTRATA_PACK_DIR="/mnt/ext1/strata-native/models/qwen38-iq2-xs/"' \
    src/native_build_pack.cpp $LIB -lpthread -lkernel -o $OUT/build-pack-m2.elf
$CXX $LIBFLAGS src/native_read_broker.cpp $LIB -lpthread -lkernel -o $OUT/read-broker.elf
ls -la $OUT/*.elf
