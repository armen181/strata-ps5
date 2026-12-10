#!/usr/bin/env bash
# Build only. Never installs a module, changes firmware, or edits boot files.
set -euo pipefail

if [[ $(id -u) == 0 ]]; then
    echo 'Build as ps5, without sudo.' >&2
    exit 1
fi
if [[ $(uname -r) != 7.2.3 ]]; then
    echo 'This candidate was prepared for the inspected PS5 kernel 7.2.3.' >&2
    exit 1
fi
default_candidate=/data/build/ps5-driver-13fc
if [[ ${PS5_DRIVER_RUNLIST:-0} == 1 ]]; then
    default_candidate=/data/build/ps5-driver-runlist
fi
candidate_dir=${1:-$default_candidate}
patch_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
test -f "$patch_dir/gfx1013-pasid-13fc.patch"
mkdir -p "$candidate_dir"
candidate_dir=$(cd -- "$candidate_dir" && pwd)

python3 - "$candidate_dir" <<'PY'
import hashlib
import os
from pathlib import Path
import sys
import tarfile
import urllib.request

root = Path(sys.argv[1])
revision = 'a3e684661f534194091c85a45358e5b9540de33d'
archive = root / 'linux-7.2.3.tar.xz'
expected = '8ba259e8e7b13ec6ef0941c8a39ad90b24bd4a4d6c0010ba6bafb794550ecd03'

def fetch(url, target):
    if target.exists():
        return
    print('Downloading', target.name, flush=True)
    temporary = target.with_suffix(target.suffix + '.part')
    with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    temporary.replace(target)

fetch('https://cdn.kernel.org/pub/linux/kernel/v7.x/linux-7.2.3.tar.xz', archive)
if hashlib.file_digest(archive.open('rb'), 'sha256').hexdigest() != expected:
    raise SystemExit('Linux archive checksum mismatch; stop')
fetch(f'https://raw.githubusercontent.com/ps5-linux/ps5-linux-patches/{revision}/linux.patch',
      root / 'ps5-build-date.patch')
source = root / 'linux-7.2.3'
marker = root / 'source-extracted'
if not marker.exists():
    if source.exists():
        raise SystemExit('Partial source exists; inspect it before reusing this directory')
    print('Extracting AMD driver sources only', flush=True)
    with tarfile.open(archive, 'r:xz') as tar:
        for member in tar:
            if member.name.startswith('linux-7.2.3/drivers/gpu/drm/amd/'):
                tar.extract(member, root, filter='data')
    marker.touch()
if os.environ.get('PS5_DRIVER_BUILD_MODULE') == '1' and not (root / 'tool-sources-extracted').exists():
    # The installed package contains an aarch64 objtool even though the PS5 is
    # x86-64. Build a private native tool rather than changing that package.
    print('Extracting native objtool build sources', flush=True)
    prefixes = tuple('linux-7.2.3/' + part for part in
                     ('tools/', 'scripts/', 'include/', 'arch/x86/'))
    with tarfile.open(archive, 'r:xz') as tar:
        for member in tar:
            if member.name.startswith(prefixes) or member.name == 'linux-7.2.3/Makefile':
                tar.extract(member, root, filter='data')
    (root / 'tool-sources-extracted').touch()
print('PS5 patch snapshot:', revision, flush=True)
PY

source_dir="$candidate_dir/linux-7.2.3"
if [[ ! -f "$candidate_dir/ps5-patch-applied" ]]; then
    (cd -- "$source_dir" && git apply --include='drivers/gpu/drm/amd/**' "$candidate_dir/ps5-build-date.patch")
    touch "$candidate_dir/ps5-patch-applied"
fi
if [[ ! -f "$candidate_dir/13fc-patch-applied" ]]; then
    (cd -- "$source_dir" && git apply "$patch_dir/gfx1013-pasid-13fc.patch")
    touch "$candidate_dir/13fc-patch-applied"
fi
if [[ ${PS5_DRIVER_RUNLIST:-0} == 1 ]]; then
    if [[ ! -f "$candidate_dir/runlist-patch-applied" ]]; then
        (cd -- "$source_dir" && git apply "$patch_dir/gfx1013-runlist-flush.patch")
        touch "$candidate_dir/runlist-patch-applied"
    fi
elif [[ -f "$candidate_dir/runlist-patch-applied" ]]; then
    echo 'This source already contains the runlist experiment; set PS5_DRIVER_RUNLIST=1 or use a fresh directory.' >&2
    exit 1
fi

headers_dir=/lib/modules/7.2.3/build
module_dir="$source_dir/drivers/gpu/drm/amd/amdgpu"
# Use the installed headers, configuration, and symbol versions. The compiler
# version difference remains visible in the log; this is a candidate build.
make -C "$headers_dir" M="$module_dir" -j8 gmc_v10_0.o
objdump -drwC --disassemble=gmc_v10_0_flush_gpu_tlb_pasid "$module_dir/gmc_v10_0.o" \
    > "$candidate_dir/candidate-pasid-flush-disassembly.txt"
sha256sum "$module_dir/gmc_v10_0.o"
if [[ ${PS5_DRIVER_BUILD_MODULE:-0} == 1 ]]; then
    # define_trace.h resolves ../../drivers/... against include/trace in a
    # complete kernel tree. Supply that search base without writing into the
    # installed headers package (which contains no driver sources).
    mkdir -p "$source_dir/include/trace"
    mkdir -p "$candidate_dir/native-objtool"
    make -C "$source_dir/tools/objtool" O="$candidate_dir/native-objtool" -j4
    make -C "$headers_dir" M="$module_dir" KCFLAGS="-I$source_dir/include/trace" \
        objtool="$candidate_dir/native-objtool/objtool" -j8 modules
    modinfo -F vermagic "$module_dir/amdgpu.ko"
    sha256sum "$module_dir/amdgpu.ko"
    if [[ ${PS5_DRIVER_RUNLIST:-0} == 1 ]]; then
        python3 "$patch_dir/prepare_ps5_driver_candidate.py" "$module_dir/amdgpu.ko" "$candidate_dir"
    fi
fi
echo 'Candidate build finished; no running driver or boot file has been changed.'
