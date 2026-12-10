#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Invoke the pinned public driver's title-link recipe; build only, no console.
set -euo pipefail
vk=$1
sdk=$2
archive=$3
work=$4
source "$vk/tools/radv-link.sh"
radv_link_recipe "$vk" "$sdk" "$archive"
# Match the working PS5LM native-title link: its AGC entry wrap is required by
# the title runtime, and its compat archive supplies libc symbols the title
# modules do not export. The compat archive provides getaddrinfo, so drop the
# driver's defsym for it before adding the wrap.
flags=()
for f in "${radv_link_flags[@]}"; do
    case $f in --defsym=getaddrinfo=*|--defsym=freeaddrinfo=*) ;; *) flags+=("$f") ;; esac
done
radv_link_flags=("${flags[@]}" --wrap=sceAgcInit)
extra=()
[[ -f "$work/extra/libtitle_extra.a" ]] && extra=("$work/extra/libtitle_extra.a")
"$sdk/bin/prospero-lld" "${radv_linker_script[@]}" --eh-frame-hdr "${radv_link_flags[@]}" \
    --version-script "$vk/tooling/native/app-symbols.map" --exclude-libs=ALL \
    -e _start -o "$work/llvm-pie.elf" "$work"/obj/*.o \
    "$work/stubs/libSceAgc.so" "$work/stubs/libSceAgcDriver.so" \
    --start-group "$work/compute/libps5_native_vulkan.a" "$work/compute/libps5_native_storage.a" "${extra[@]}" --end-group \
    "${radv_link_inputs[@]}" --as-needed "$sdk/target/lib/libSceSystemService.so" "$sdk"/target/lib/*.so
