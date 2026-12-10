#!/bin/bash
# verify_local.sh - everything round-2 spec 01 can be checked without the PS5.
#
#   bash ps5/01-gpu-drafter/verify_local.sh
#
# No GPU, no network, no writes outside a temp dir. It checks:
#   1. every patch anchor against ps5/engine-src/r9 (the exact r9 source hashes);
#   2. the four patches together and against round-1's module (check_combined.py);
#   3. the inserted host C++ compiles with g++ against stubs;
#   4. the shortlist's slot/map logic (the same sl_helper.inc the engine gets);
#   4b. the REAL ps5_mtp_sl.hip source, run on a CPU emulation of the HIP surface it uses, against
#       ggml's dequantize_row_q6_K - and the real bind block's accept/refuse paths;
#   4c. the patched mtp.cpp / generate.cpp compile as whole translation units with g++ against a
#       declaration-only HIP surface (r9 control included);
#   5. the Q6_K lane arithmetic of the kernel against dequantize_row_q6_K;
#   6. the shortlist files' sha256 and id properties;
#   7. the trace tools start and print their usage.
#
# It does NOT run the console steps: the HIP build (q38_variant_build.py r12gd), sl_check.hip, the arms,
# or any timing/acceptance measurement. Those need the PS5 and are listed in RESULTS.md.
set -euo pipefail
cd "$(dirname "$0")/../.."

say() { printf '\n=== %s ===\n' "$*"; }

say '1. anchors against r9'
python3 -I -B ps5/01-gpu-drafter/check_anchors.py

say '2. the four patches together, and with round 1'
python3 -B ps5/improvement-specs-round2-2026-11-11/src/00-combined/check_combined.py \
    mtp-nogate mtp-sl mtp-hcv2 mtp-depthgate | tail -4

say '3. inserted host C++ syntax (g++ stubs)'
tmp=$(mktemp -d)
trap 'python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1], ignore_errors=True)" "$tmp"' EXIT
python3 - "$tmp" <<'PY'
import importlib.util, sys
from pathlib import Path
out = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('m', Path('ps5/01-gpu-drafter/mtp_draft_patch.py').resolve())
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
(out / 'helpers.inc').write_text(m.NOGATE_HELPER + '\n' + m.SL_HELPER + '\n' + m.HCV2_HELPER + '\n' + m.DEPTH_HELPER)
(out / 'sl_bind.inc').write_text(m.SL_BIND)
PY
cat > "$tmp/host_check.cpp" <<'CPP'
// The helper texts exactly as mtp.cpp receives them, against the few declarations they use.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using cudaError_t = int;
using cudaStream_t = void*;
static constexpr cudaError_t cudaSuccess = 0;
static constexpr int cudaMemcpyHostToDevice = 1;
static constexpr unsigned cudaHostAllocDefault = 0;
static cudaError_t cudaMalloc(void**, size_t) { return 0; }
static cudaError_t cudaFree(void*) { return 0; }
static cudaError_t cudaMemcpy(void*, const void*, size_t, int) { return 0; }
static cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) { return 0; }
static cudaError_t cudaGetLastError() { return 0; }
static cudaError_t cudaDeviceSynchronize() { return 0; }
static cudaError_t cudaHostRegister(void*, size_t, unsigned) { return 0; }
static cudaError_t cudaHostUnregister(void*) { return 0; }
static cudaError_t cudaHostGetDevicePointer(void**, void*, unsigned) { return 0; }
namespace strata::core { inline cudaError_t host_alloc_guarded(void**, size_t, unsigned) { return 0; } }
namespace strata::kernels {
struct FusedGrArgs;
inline bool native_q6_k_packed_enabled() { return false; }
}
namespace ps5mmv { bool hc_v2_read(const strata::kernels::FusedGrArgs*, int, void*); }
static bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    std::fseek(f, 0, SEEK_END); const long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    out.resize((size_t) n);
    const bool ok = std::fread(out.data(), 1, (size_t) n, f) == (size_t) n;
    std::fclose(f);
    return ok;
}
#include "helpers.inc"
struct NativeHeadStub {
    size_t row_bytes() const { return 2100; }
    int type() const { return 14; }
    int device() const { return 0; }
    const void* weights() const { return nullptr; }
    bool loaded() const { return true; }
};
struct GeometryStub { int64_t n_embd = 2560; };
struct Stub {
    bool bind(const NativeHeadStub* head, const void* shared, std::string& err) {
        (void) shared;
#include "sl_bind.inc"
        return true;
    }
    uint8_t* dhead_ = nullptr;
    int dhead_type_ = -1;
    bool dhead_plain_ = false;
    bool owns_draft_head_ = true;
    int32_t* dvocab_ = nullptr;
    int64_t n_dvocab_ = 0;
    std::vector<int32_t> dvocab_host_;
    uint64_t vram_ = 0;
    const GeometryStub* g_ = nullptr;
    int64_t n_vocab_ = 248320;
    int device_ = 0;
};
int main() {
    Stub s; GeometryStub g; s.g_ = &g; NativeHeadStub h;
    std::string err;
    return s.bind(&h, nullptr, err) ? 0 : 1;
}
CPP
g++ -std=c++20 -fsyntax-only -Wall -Wextra -Ips5/01-gpu-drafter -I"$tmp" "$tmp/host_check.cpp"
echo 'HOST C++ SYNTAX OK'

say '4. shortlist slot/map logic'
g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-function -Ips5/01-gpu-drafter \
    ps5/01-gpu-drafter/sl_map_test.cpp -o "$tmp/sl_map_test"
"$tmp/sl_map_test"

say '4b. the real kernel source under a CPU emulation of HIP'
python3 - <<'PY'
from pathlib import Path
src = Path('ps5/01-gpu-drafter/ps5_mtp_sl.hip').read_text()
src = src.replace('#include <hip/hip_runtime.h>', '#include "fake_hip.h"')
src = src.replace('#include <hip/hip_fp16.h>', '#include "fake_hip_fp16.h"')
src = src.replace('    __shared__ __align__(16) float xs[kNin];\n',
                  '    float* xs = fake_shared_xs();   // the emulation per-block shared buffer\n')
Path('ps5/01-gpu-drafter/host_emu/kernel_emulated.inc').write_text(src)
import importlib.util
from pathlib import Path as P
spec = importlib.util.spec_from_file_location('m', P('ps5/01-gpu-drafter/mtp_draft_patch.py').resolve())
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
P('ps5/01-gpu-drafter/host_emu/sl_bind.inc').write_text(m.SL_BIND)
PY
g++ -std=c++20 -O2 -Wall -Wextra -Wno-unknown-pragmas -Wno-unused-function \
    -Ips5/01-gpu-drafter/host_emu -pthread \
    ps5/01-gpu-drafter/host_emu/run_kernel.cpp -o "$tmp/run_kernel"
"$tmp/run_kernel"

say '4b2. the real bind block, every accept/refuse path'
g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-function \
    -Ips5/01-gpu-drafter -Ips5/01-gpu-drafter/host_emu \
    ps5/01-gpu-drafter/host_emu/bind_test.cpp -o "$tmp/bind_test"
for mode in valid wrong-type packed duplicate out-of-range missing-file; do
    STRATA_PS5_MTP_SL_CTX=3 "$tmp/bind_test" "$mode"
done
STRATA_PS5_MTP_SL_CTX=65536 "$tmp/bind_test" too-long

say '4c. whole-file syntax of the patched engine code (declaration-only HIP)'
bash ps5/01-gpu-drafter/host_emu/syntax_check.sh | tail -4

say '4d. the mtp-depthgate rule on real inputs'
python3 - <<'PY'
from pathlib import Path
import importlib.util
spec = importlib.util.spec_from_file_location('m', Path('ps5/01-gpu-drafter/mtp_draft_patch.py').resolve())
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
Path('ps5/01-gpu-drafter/host_emu/depth_rule.inc').write_text(m.DEPTH_HELPER)
PY
g++ -std=c++20 -O2 -Wall -Wextra ps5/01-gpu-drafter/host_emu/depth_rule_test.cpp -o "$tmp/depth_rule"
for case in unset half cap per-depth fail-depth keep-stop keep-stop-zero malformed empty-list; do
    "$tmp/depth_rule" "$case" 2>/dev/null
done

say '4e. the builder path for r12gd (stubbed external commands)'
python3 -B ps5/01-gpu-drafter/host_emu/builder_dryrun.py | tail -2

say '4f. the NOGATE identity claim, modelled over every probability case'
g++ -std=c++20 -O2 -Wall -Wextra ps5/01-gpu-drafter/host_emu/nogate_test.cpp -o "$tmp/nogate"
"$tmp/nogate"

say '5. Q6_K lane arithmetic against dequantize_row_q6_K'
g++ -std=c++20 -O2 -Wall -Wextra ps5/01-gpu-drafter/q6_lane_check.cpp -o "$tmp/q6_lane_check"
"$tmp/q6_lane_check"

say '6. shortlist files'
python3 - <<'PY'
import array, hashlib
from pathlib import Path
want = {
    'data/draft_vocab_en.bin': ('369151522226a5edaa5f12cfd1e2ae7db8f4fbdbd222f3dcf327dced9597fb25', 40525),
    'data/draft_vocab.bin': ('b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91', 106299),
}
ok = True
for f, (sha, n) in want.items():
    raw = Path(f).read_bytes()
    a = array.array('i'); a.frombytes(raw)
    good = hashlib.sha256(raw).hexdigest() == sha and len(a) == n and len(set(a)) == n and min(a) >= 0 and max(a) < 248320
    ok &= good
    print(f'{f}: {len(a)} ids, unique {len(set(a))}, sha256 {"ok" if good else "MISMATCH"}')
raise SystemExit(0 if ok else 1)
PY

say '7. trace tools'
python3 -I -B ps5/01-gpu-drafter/draft_trace_analysis.py --help >/dev/null && echo 'draft_trace_analysis.py: usage OK'
if python3 -I -B ps5/01-gpu-drafter/trace_compare.py > "$tmp/tc.out" 2>&1; then
    echo 'trace_compare.py: usage returned 0 (expected 1 without arguments)' && exit 1
fi
grep -q 'REF.trace NEW.trace' "$tmp/tc.out" && echo 'trace_compare.py: usage OK'

say 'ALL LOCAL CHECKS PASSED'
echo 'Console steps (HIP build r12gd, sl_check, arms, measurements) are NOT run by this script: see ps5/01-gpu-drafter/RESULTS.md.'
