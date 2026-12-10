# Rebuild `combohc-build/strata` (PS5, HIP gfx1013)

The original binary was never built from one tree. It was linked from objects that several build folders
compiled with their own private include folders. The safe way to get the same binary is to recreate those
folders at the same absolute paths and replay the recorded commands. This file gives the steps in order.

`R` below is this folder:
`<repo>/engine/reconstruct-base`.
Copy it to the PS5 first and set `R` to where it lands.

Keep the absolute paths. They appear in the recorded commands and in the dependency files, and source paths
can end up in the binary (for example through `__FILE__`).

## 0. What you need first

These are not in the archives:

- The PS5 Linux system with gfx1013 and the same toolchain: ROCm 7.2.4 at `/opt/rocm` and `/opt/rocm-7.2.4`
  (amdclang++, hipBLAS 3.2.70204, hipBLASLt 1.2.70204), `/usr/bin/c++`, CMake, Ninja, git, python3.
- rocBLAS 5.8 built for gfx1013 at `/home/ps5/opt/rocblas-gfx1013`, and `/home/ps5/compat` (libxml2, libicu for
  the host tools). The recipe is in `<original-checkout>/PS5_GFX1013_PORT.md`, section 5.2. That recipe
  names a branch, not a commit.
- llama.cpp at commit `3cf03257f219afbe7334045ff7c6a06ac68c627d` (the commit Strata pins), unmodified:

  ```sh
  git clone https://github.com/ggml-org/llama.cpp.git /data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d
  git -C /data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d checkout 3cf03257f219afbe7334045ff7c6a06ac68c627d
  ```

- A Strata clone that has commit `ffa80d73133ea5c548aefe57889a16e8085a938f`.

ggml-cpu is built with `-march=native` (`GGML_NATIVE=ON`). Build on the PS5 itself (Zen 2) to get the same
ggml-cpu code.

## 1. Recreate the serve tree (the base)

```sh
git clone https://github.com/Niko1221/Strata.git /data/build/Strata-src        # any clone with ffa80d7
git -C /data/build/Strata-src worktree add --detach /data/build/Strata-q38-serve-20261104 \
    ffa80d73133ea5c548aefe57889a16e8085a938f
git -C /data/build/Strata-q38-serve-20261104 apply "$R/serve-base/mmq-candidate-full.patch"
cp -a "$R/serve-base/untracked/." /data/build/Strata-q38-serve-20261104/
install -D -m 644 "$R/serve-base/outside-tree/data/build/q38-serve-20261104/mmq-native-parity.cpp" \
    /data/build/q38-serve-20261104/mmq-native-parity.cpp
(cd /data/build/Strata-q38-serve-20261104 && sha256sum -c "$R/serve-base/serve-tree.sha256")
```

The patch applies cleanly to ffa80d7 (checked). `mmq-native-parity.cpp` sits outside the tree; the appended
`ps5_mmq_native_parity` block in `CMakeLists.txt` refers to it, so CMake needs it to configure.
The `strata` target does not embed the git commit, so a worktree and a plain checkout give the same build.

## 2. Configure and build the base libraries

This is the configure of `serve-base/scripts/build-mmq.sh`. The original build also built
`ps5_mmq_native_parity`; the final binary does not need it.

```sh
export LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib
unset LD_PRELOAD
SRC=/data/build/Strata-q38-serve-20261104
BUILD=$SRC/build-hip-mmq-gfx1013
cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1013 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++ \
  -DCMAKE_PREFIX_PATH='/opt/rocm;/home/ps5/opt/rocblas-gfx1013' \
  -Dhip_DIR=/opt/rocm/lib/cmake/hip -Dhipblas_DIR=/opt/rocm/lib/cmake/hipblas \
  -Drocblas_DIR=/home/ps5/opt/rocblas-gfx1013/lib/cmake/rocblas \
  -DSTRATA_GGML_DIR=/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d \
  -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ_KQUANTS=OFF -DSTRATA_BUILD_TESTS=ON
cmake --build "$BUILD" --target strata -j2
```

This writes every base library and every `CMakeFiles/...` object that the later steps reuse:
`libstrata_spec.a`, `libstrata_qwen35.a`, `libstrata_kernels.a`, `libstrata_core.a`, `libstrata_kernels_cpu.a`,
`ggml/src/libggml-cpu.a`, `ggml/src/libggml-base.a`, and the objects under `CMakeFiles/strata_engine.dir`,
`CMakeFiles/strata_prefill.dir` and `CMakeFiles/strata_mmq.dir`. It also writes `ggml-tq-overlay/`, which the
`moe_mmq.cu` compile in step 4 reads.

Optional check against the hashes recorded on the PS5 (first 6 lines of `expected-outputs.sha256`):

```sh
head -6 "$R/expected-outputs.sha256" | sha256sum -c
```

These match only with the same toolchain, host CPU and paths. A mismatch here does not by itself mean a source
difference.

## 3. Put the modified sources in place

`build-layout/` holds every modified source, the four private include folders, and each folder's
`commands.json`, at their original paths under `/data/build`.

```sh
cp -a "$R/build-layout/data/build/." /data/build/
sha256sum -c "$R/build-layout.sha256"
```

This creates the folders `q38-iq3s-tune5-20261106/{tail-build,ecap-rank-build,df2-loan-build,
dense-build-bf16-1024,mmq-down-build,loan-chunk1024-build,combohc-build}`, `q38-iq3s-tune2-20261106/lm-build-v3`,
and the include-only folders `q38-iq3s-20261106/large-hot-build/include` and
`q38-coder-tune4-20261106/stager-build/include`.

## 4. Replay the recorded compile and archive commands

Each command is taken verbatim from a `commands.json` by index. All of them ran with the base build folder as
the working directory, the `LD_LIBRARY_PATH` above and no `LD_PRELOAD`. Run only the indices listed here: the
other entries in those files build probes or intermediate binaries that the final link does not use.

```sh
run() {   # run() <commands.json> <index>
  python3 - "$1" "$2" <<'PY'
import json, os, subprocess, sys
cmd = json.load(open(sys.argv[1]))[int(sys.argv[2])]
env = dict(os.environ, LD_LIBRARY_PATH='/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib')
env.pop('LD_PRELOAD', None)
print('run', sys.argv[1], sys.argv[2], flush=True)
subprocess.run(cmd, cwd='/data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013', env=env, check=True)
PY
}
T5=/data/build/q38-iq3s-tune5-20261106
T2=/data/build/q38-iq3s-tune2-20261106

# "ar qc" appends to an existing archive. The original folders were new, so start without these archives.
rm -f "$T5/df2-loan-build/libstrata_engine.a" "$T5/dense-build-bf16-1024/libstrata_prefill.a" \
      "$T5/mmq-down-build/libstrata_mmq.a" "$T5/combohc-build/strata"

run "$T2/lm-build-v3/commands.json" 0              # prefill.cpp.o        (stager-build include overlay)
run "$T5/tail-build/commands.json" 0               # expert_source.cpp.o  (tail-build include overlay)
run "$T5/ecap-rank-build/commands.json" 0          # ecap.o               (q38-iq3s-tune5-ecap-rank.hip)
run "$T5/ecap-rank-build/commands.json" 2          # verify.cpp.o         (large-hot-build include overlay)
run "$T5/df2-loan-build/commands.json" 0           # dflash2.cpp.o        (df2-loan-build include overlay)
run "$T5/df2-loan-build/commands.json" 2           # ar  libstrata_engine.a (16 base objects + 4 above)
run "$T5/df2-loan-build/commands.json" 3           # ranlib
run "$T5/dense-build-bf16-1024/commands.json" 0    # dense.o
run "$T5/dense-build-bf16-1024/commands.json" 1    # bf16.o
run "$T5/dense-build-bf16-1024/commands.json" 2    # gemm.cu.o
run "$T5/dense-build-bf16-1024/commands.json" 3    # ar  libstrata_prefill.a (2 base objects + 4)
run "$T5/dense-build-bf16-1024/commands.json" 4    # ranlib
run "$T5/mmq-down-build/commands.json" 0           # moe_mmq.cu.o
run "$T5/mmq-down-build/commands.json" 1           # ar  libstrata_mmq.a (20 base objects + 1)
run "$T5/mmq-down-build/commands.json" 2           # ranlib
run "$T5/loan-chunk1024-build/commands.json" 0     # generate.cpp.o (df2-loan + large-hot include overlays)
```

The compile commands are also printed in full in `MANIFEST.md`, with the private `-I` folders each one adds.

## 5. Final link

```sh
run "$T5/combohc-build/commands.json" 0            # -> $T5/combohc-build/strata
```

The link line, its relative library paths (`libstrata_spec.a`, `libstrata_qwen35.a`, `libstrata_kernels.a`,
`libstrata_core.a`, `libstrata_kernels_cpu.a`, `ggml/src/libggml-*.a`, all from the base build folder) and the
shared libraries it names are listed in `MANIFEST.md`, "Final link".

## 6. Check

```sh
sha256sum -c "$R/expected-outputs.sha256"
```

The last line is the target: `26ac3d4c57a5d877c2bd3a201c9468f9e735bb6b60e778c5f5a9739eef4ab572`.
The other lines are the hashes the PS5 recorded for each rebuilt object and archive, so a mismatch shows which
step differs. Hashes can differ when the toolchain, the host CPU (ggml-cpu) or a path differs, even with the
same sources. In that case the binary is equivalent, not identical, and needs its own validation run.

## Why not one tree and one CMake build

Do not copy `files/` over the serve tree and run CMake:

- Different objects saw different versions of the same headers. The base objects used the serve-base
  `expert_source.hpp`, `demand_slots.hpp` and `dflash2.hpp`. `prefill.cpp.o` used the coder-tune4 stager
  versions. `generate.cpp.o`, `verify.cpp.o` and `expert_source.cpp.o` used the large-hot versions, and
  `generate.cpp.o` and `dflash2.cpp.o` used the df2-loan `dflash2.hpp`. See `MANIFEST.md`, "Header overlays".
- `ecap.o`, `dense.o` and `bf16.o` come from sources that `CMakeLists.txt` does not know.
- The three replaced archives have a different member list from the CMake ones.

`files/` is the place to read and diff the final sources. `build-layout/` is what the replay builds from.
