#!/usr/bin/env bash
# Builds the IQ3_S expert-pack payloads (M.2 and internal) after build_engine.sh.
# Layout: tools/deploy/payloads/iq3s/pack_layers.h (make_pack_layers.py from the title's log).
set -euo pipefail
cd "$(dirname "$0")/../.."
SDK=${PS5_PAYLOAD_SDK:-build-deps/title-src/PS5_Vulkan/.deps/native/ps5-payload-sdk}
LIB=.cache/engine-build/compute/libps5_native_storage.a
CXX="$SDK/bin/prospero-clang++ -std=c++17 -O2 -D_FILE_OFFSET_BITS=64"
LIBFLAGS="-fexceptions -fcxx-exceptions -frtti -DSTRATA_PS5_NATIVE_TARGET=1 -I include -I tools/deploy/payloads/iq3s -I tools/deploy/payloads"
PREFIX='-DSTRATA_PACK_SHARD_PREFIX="Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S"'
mkdir -p build-ps5-readbench
$CXX $LIBFLAGS "$PREFIX" '-DSTRATA_PACK_DIR="/mnt/ext1/strata-native/models/qwen38-iq3-s/"' \
    src/native_build_pack.cpp $LIB -lpthread -lkernel -o build-ps5-readbench/build-pack-iq3s-m2.elf
$CXX $LIBFLAGS "$PREFIX" '-DSTRATA_PACK_DIR="/data/strata/models/qwen38-iq3-s/"' \
    src/native_build_pack.cpp $LIB -lpthread -lkernel -o build-ps5-readbench/build-pack-iq3s-data.elf
ls -la build-ps5-readbench/build-pack-iq3s-*.elf
