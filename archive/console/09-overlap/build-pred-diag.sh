#!/bin/sh
# Build the STRATA_PS5_PRED_DIAG binary on the PS5 (09-overlap-design.md, section 3).  Not run by the analysis.
#
# Needs what engine-reconstruct/rebuild.md steps 1-4 leave behind: the serve base build folder and the replayed objects
# under /data/build/q38-iq3s-tune5-20261106 (tail-build, ecap-rank-build, df2-loan-build, dense-build-bf16-1024,
# mmq-down-build, loan-chunk1024-build).  It writes ONLY into $D; no other folder or file is changed.
#
#   sh build-pred-diag.sh /path/to/this/folder
#
# Result: $D/strata, the service binary plus the diagnostic.  With STRATA_PS5_PRED_DIAG unset it records and reads
# nothing new; the window graphs and the host's per-layer work are those of the original binary.
set -eu
P=${1:?"the folder holding apply_pred_diag.py and ps5-pred-diag.hip"}
T5=/data/build/q38-iq3s-tune5-20261106
D=$T5/pred-diag-build
BASE=/data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013
export LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib
unset LD_PRELOAD

if [ -e "$D" ]; then echo "$D exists: move it away first (nothing is overwritten)"; exit 1; fi
mkdir -p "$D"
cp "$T5/ecap-rank-build/verify.cpp" "$D/verify.cpp"
cp "$T5/tail-build/expert_source.cpp" "$D/expert_source.cpp"
cp "$P/ps5-pred-diag.hip" "$D/ps5-pred-diag.hip"
python3 -I "$P/apply_pred_diag.py" "$D/verify.cpp" "$D/expert_source.cpp"

# the GPU kernel, as ecap.o was built; then its self-test (no model, a few seconds)
/opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 -x hip \
    -c "$D/ps5-pred-diag.hip" -o "$D/ps5-pred-diag.o"
/opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -D__HIP_PLATFORM_AMD__=1 -x hip "$D/ps5-pred-diag.hip" \
    -o "$D/ps5-pred-probe" -DSTRATA_PS5_PRED_PROBE=1 -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib
"$D/ps5-pred-probe"

# the two host objects, the archive and the link: the recorded commands with only these paths replaced
python3 -I - "$T5" "$D" "$BASE" <<'PY'
import json, os, subprocess, sys
T5, D, BASE = sys.argv[1:4]
env = dict(os.environ)
env.pop("LD_PRELOAD", None)

def recorded(folder, index):
    with open(os.path.join(T5, folder, "commands.json")) as f:
        return list(json.load(f)[index])

def run(cmd):
    print("run", " ".join(cmd)[:200], "...", flush=True)
    subprocess.run(cmd, cwd=BASE, env=env, check=True)

def swap(cmd, pairs):
    out = []
    for a in cmd:
        for old, new in pairs:
            a = a.replace(old, new)
        out.append(a)
    return out

# expert_source.cpp.o: tail-build index 0 (its -I tail-build/include overlay is kept)
run(swap(recorded("tail-build", 0), [(T5 + "/tail-build/expert_source.cpp", D + "/expert_source.cpp")]))
# verify.cpp.o: ecap-rank-build index 2 (its -I large-hot-build/include overlay is kept)
run(swap(recorded("ecap-rank-build", 2), [(T5 + "/ecap-rank-build/verify.cpp", D + "/verify.cpp")]))
# libstrata_engine.a: df2-loan-build index 2 with the two objects replaced and the kernel appended, then ranlib
ar = swap(recorded("df2-loan-build", 2), [
    (T5 + "/df2-loan-build/libstrata_engine.a", D + "/libstrata_engine.a"),
    (T5 + "/tail-build/expert_source.cpp.o", D + "/expert_source.cpp.o"),
    (T5 + "/ecap-rank-build/verify.cpp.o", D + "/verify.cpp.o"),
])
if os.path.exists(D + "/libstrata_engine.a"):
    raise SystemExit("the archive exists already: ar qc would append to it")
run(ar + [D + "/ps5-pred-diag.o"])
run(["/usr/bin/ranlib", D + "/libstrata_engine.a"])
# the link: combohc-build index 0 with the new archive (listed twice) and the output path replaced
run(swap(recorded("combohc-build", 0), [
    (T5 + "/df2-loan-build/libstrata_engine.a", D + "/libstrata_engine.a"),
    (T5 + "/combohc-build/strata", D + "/strata"),
]))
PY
sha256sum "$D/verify.cpp" "$D/expert_source.cpp" "$D/strata"
echo "built $D/strata"
