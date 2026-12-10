#!/usr/bin/env bash
# Build the one-shot nullfs mount payload for the downloaded model directory.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
sdk=${PS5_PAYLOAD_SDK:-$root/build-deps/title-src/PS5_Vulkan/.deps/native/ps5-payload-sdk}
out=$root/build-strata-mount
mkdir -p "$out"
for name in strata_mount strata_unmount; do
    "$sdk/bin/prospero-clang" -std=c11 -O2 -Wall -Wextra -Werror \
        -o "$out/$name.elf" "$root/src/$name.c"
done
ls -l "$out"/*.elf
