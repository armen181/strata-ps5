# Source manifest: PS5 gfx1013 `combohc-build/strata`

Target: `/data/build/q38-iq3s-tune5-20261106/combohc-build/strata`, SHA256 `26ac3d4c57a5d877c2bd3a201c9468f9e735bb6b60e778c5f5a9739eef4ab572` (recorded in `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/combohc-build/provenance.json` and `raw/evidence-continuation3/compiled-file-hashes.json`). Backend: HIP, gfx1013 only.

Every statement below comes from local archives and local scripts. Nothing was built or run on a remote machine. All hashes are SHA256 of the file as stored in this folder.

## Result

- **The chain is complete.** Every object and archive in the final link resolves to a recorded compile/archive command, and every source that differs from the serve base has its final content in a local archive.
- Every derivation step from the serve base to each final file was re-applied here with a strict patch applier (exact line numbers, exact context, no fuzz): 26 patch steps and 9 copy steps reproduce the next archived file byte for byte. Files with no saved patch (3 GPU sources, `dflash2.hpp`, the two `.inc` insertions) were reproduced by replaying the build scripts' text edits on the archived helper copies.
- The serve base (ffa80d7 + `serve-base/mmq-candidate-full.patch` + 6 untracked files) matches all 13 base-tree file hashes that later builds recorded in `preserved_hashes`, and the 18 tracked files of the serve evidence snapshot (`source-files/`). The 6 untracked files come from that snapshot; 5 are byte-identical in the cycle evidence, the sixth differs only by the `source.py` edit.
- No recorded command in any of the 171 `commands*.json` files writes into the base tree or the base build folder, so the base libraries the link takes from `build-hip-mmq-gfx1013` are the serve-stage build products.
- **Source gaps: none.** External inputs that are not in the local archives (not modified files) are listed under "Not in the archives" at the end.

## Final link

From `raw/combohc-build/commands.json` (written by `q38_iq3s_tune5_combine.py combohc --prefill bf16-1024 --mmq-down --chunk1024`; the script derives it from `df2-loan-build/commands.json[4]`). It ran with `cwd=/data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013`, `LD_LIBRARY_PATH=/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib`, `LD_PRELOAD` unset. Relative paths are therefore files of the base build folder.

```
/opt/rocm/bin/amdclang++ -O3 -DNDEBUG --offload-arch=gfx1013 /data/build/q38-iq3s-tune5-20261106/loan-chunk1024-build/generate.cpp.o -o /data/build/q38-iq3s-tune5-20261106/combohc-build/strata -Wl,-rpath,/home/ps5/opt/rocblas-gfx1013/lib /data/build/q38-iq3s-tune5-20261106/df2-loan-build/libstrata_engine.a /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/libstrata_prefill.a libstrata_spec.a libstrata_qwen35.a /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/libstrata_prefill.a /data/build/q38-iq3s-tune5-20261106/df2-loan-build/libstrata_engine.a /data/build/q38-iq3s-tune5-20261106/mmq-down-build/libstrata_mmq.a /opt/rocm-7.2.4/lib/libhipblas.so.3.2.70204 /home/ps5/opt/rocblas-gfx1013/lib/librocblas.so.5.8 /opt/rocm/lib/libhipblaslt.so.1.2.70204 libstrata_kernels.a libstrata_core.a /opt/rocm/lib/libamdhip64.so.7.2.70204 libstrata_kernels_cpu.a ggml/src/libggml-cpu.a ggml/src/libggml-base.a -lm /opt/rocm-7.2.4/lib/libamdhip64.so.7.2.70204 -lgcc -lgcc -lgcc -lgcc
```

| Link input | Kind | Built in | SHA256 (recorded) | Contents |
| --- | --- | --- | --- | --- |
| `/data/build/q38-iq3s-tune5-20261106/loan-chunk1024-build/generate.cpp.o` | object | `loan-chunk1024-build` | `2f0862d6ce8f198839dd542cdc8deb7cff8890d494de5bfdc675b4635ba9c99b` | compiled from `/data/build/q38-iq3s-tune5-20261106/loan-chunk1024-build/generate.cpp` |
| `/data/build/q38-iq3s-tune5-20261106/df2-loan-build/libstrata_engine.a` (listed 2x) | archive (`ar qc` + `ranlib`) | `df2-loan-build` | `cbac15109e002d3d1818466b8f584ddaecac5f1dc31e84a62c28847680ede16d` | 20 members: 16 base objects + `tail-build/expert_source.cpp.o`, `ecap-rank-build/verify.cpp.o`, `df2-loan-build/dflash2.cpp.o`, `ecap-rank-build/ecap.o` |
| `/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/libstrata_prefill.a` (listed 2x) | archive (`ar qc` + `ranlib`) | `dense-build-bf16-1024` | `266e75602045dc4bf23a194c5b8835a99f238e67e0a444ba40764c5a008f22ed` | 6 members: 2 base objects + `dense-build-bf16-1024/gemm.cu.o`, `lm-build-v3/prefill.cpp.o`, `dense-build-bf16-1024/dense.o`, `dense-build-bf16-1024/bf16.o` |
| `libstrata_spec.a` (listed 1x) | base library | `build-hip-mmq-gfx1013` (CMake, serve stage) | not recorded | objects compiled by CMake from the serve base |
| `libstrata_qwen35.a` (listed 1x) | base library | `build-hip-mmq-gfx1013` (CMake, serve stage) | not recorded | objects compiled by CMake from the serve base |
| `/data/build/q38-iq3s-tune5-20261106/mmq-down-build/libstrata_mmq.a` (listed 1x) | archive (`ar qc` + `ranlib`) | `mmq-down-build` | `99fddb1aedd8e24467eadb36cfec4314d06d0e498f12cb810e5fbe53215d353d` | 21 members: 20 base objects + `mmq-down-build/moe_mmq.cu.o` |
| `libstrata_kernels.a` (listed 1x) | base library | `build-hip-mmq-gfx1013` (CMake, serve stage) | `148600ed0825a7f0a542d46cbeac53debed6f8502b311bf1b5001ae91821c48b` | objects compiled by CMake from the serve base |
| `libstrata_core.a` (listed 1x) | base library | `build-hip-mmq-gfx1013` (CMake, serve stage) | `742aaea0897b59d2c681163022dbc987618f7a8f8cb868a21e18d5a23d696cc3` | objects compiled by CMake from the serve base |
| `libstrata_kernels_cpu.a` (listed 1x) | base library | `build-hip-mmq-gfx1013` (CMake, serve stage) | not recorded | objects compiled by CMake from the serve base |
| `ggml/src/libggml-cpu.a` (listed 1x) | base library | `build-hip-mmq-gfx1013` (CMake, serve stage) | not recorded | objects compiled by CMake from the serve base |
| `ggml/src/libggml-base.a` (listed 1x) | base library | `build-hip-mmq-gfx1013` (CMake, serve stage) | not recorded | objects compiled by CMake from the serve base |

Member order of the three replaced archives equals the base CMake archive order (checked against the `ar qc` lines that the builds took from `ninja -t commands`), with replaced members in place and `ecap.o` (engine) / `dense.o`, `bf16.o` (prefill) appended.

## Modified and new sources compiled into the binary

`files/` holds the final content at repo-relative paths. "Object" is the object file of the final link that was compiled from it; "Library" is the archive of the final link that contains that object.

| Repo path (`files/…`) | SHA256 | Final archive member | Compiled in → object | Library of final link | Object SHA256 (recorded) |
| --- | --- | --- | --- | --- | --- |
| `src/program/generate.cpp` | `9d7d2fb9964eb487addb1579f392e9848b5b83624b34ac3b55482f82532b85fe` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/loan-chunk1024-build/generate.cpp` | `loan-chunk1024-build` → `generate.cpp.o` | `linked directly (first object of the link)` | `2f0862d6ce8f198839dd542cdc8deb7cff8890d494de5bfdc675b4635ba9c99b` |
| `src/core/expert_source.cpp` | `7a5b05d7dfeab599e17f2cc7c088cae6cb70067b3300cbbcac13b7bb90254a0c` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/tail-build/expert_source.cpp` | `tail-build` → `expert_source.cpp.o` | `/data/build/q38-iq3s-tune5-20261106/df2-loan-build/libstrata_engine.a` | `21e8312ef4552a6d4dd46832ade508d90c7eec1b17212921acb5d90082015dfe` |
| `src/core/verify.cpp` | `49e9cf82fc2bbf851d115e0cba2ab4f25be4ff40ee95ca48795463a305b22ddc` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/ecap-rank-build/verify.cpp` | `ecap-rank-build` → `verify.cpp.o` | `/data/build/q38-iq3s-tune5-20261106/df2-loan-build/libstrata_engine.a` | `5f91d19b78c0fa8f713dd9df6076abf17475b68272c55e6d6b4e2785cbdbf269` |
| `src/core/dflash2.cpp` | `471e4551029dc679f69451d99c048e9bc934ef85c589b0fd293156daa0aeba81` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/df2-loan-build/dflash2.cpp` | `df2-loan-build` → `dflash2.cpp.o` | `/data/build/q38-iq3s-tune5-20261106/df2-loan-build/libstrata_engine.a` | `3b800c58ec2e1370b6edc117578a7fe4de75190f3ee1a3054f30822383fd0e01` |
| `src/prefill/prefill.cpp` | `a1c0ee41b9bc845fe6a10cccdba0a18dbfd148ae7cc51a14ad56c5d82d4deb06` | `results/q38-iq3s-tune2-2026-11-06/q38-iq3s-tune2-evidence-20261106.tar.gz` : `raw/lm-build-v3/prefill.cpp` | `q38-iq3s-tune2 lm-build-v3` → `prefill.cpp.o` | `/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/libstrata_prefill.a` | `3cac21487b513496a5f24022a035381012851e2b50a991974c64ef7950a889d3` |
| `src/prefill/gemm.cu` | `d390749244a256f425fff66e7cae59e10fa9cf8053f4ef82d2160aaa976959c8` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/dense-build-bf16-1024/gemm.cu` | `dense-build-bf16-1024` → `gemm.cu.o` | `/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/libstrata_prefill.a` | `3339ba3ffb3b5765dcd25f7bd622b272c9aeb830d07b13ce09f759cc66fdd353` |
| `src/prefill/moe_mmq.cu` | `24a2ebf37f7e03f42171d5ceb257aaed2bafc650cd09f6dcafa6bfa52c70c91a` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/mmq-down-build/moe_mmq.cu` | `mmq-down-build` → `moe_mmq.cu.o` | `/data/build/q38-iq3s-tune5-20261106/mmq-down-build/libstrata_mmq.a` | `f9678652bbd4975d4de10c4155e85c89d293aeead50ea1568cc160cb1ea5589a` |
| `_ps5-new/q38-iq3s-tune5-ecap-rank.hip` (not a repo file) | `91211da27695aa3c360391d8f2a152da137951d28e3ecb93492e6ce245187507` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/ecap-rank-build/q38-iq3s-tune5-ecap-rank.hip` | `ecap-rank-build` → `ecap.o` | `/data/build/q38-iq3s-tune5-20261106/df2-loan-build/libstrata_engine.a` | `1dbb78947e015cca0abebdd0de17d6381ade28df8511f3195f77be087296a535` |
| `_ps5-new/dense.hip` (not a repo file) | `c9dc990a4c4162d97f682014472ddb013a7064c46ebecab94fd0bad992d2eb5e` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/dense-build-bf16-1024/dense.hip` | `dense-build-bf16-1024` → `dense.o` | `/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/libstrata_prefill.a` | `1223da48014be76d8963361ff736a293e6d884de11e54a26c89601c9573287d0` |
| `_ps5-new/bf16.hip` (not a repo file) | `59aeec143cf969f0d92dc1c55474efb00eabda1df47da433d0f4c3f2548508f5` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/dense-build-bf16-1024/bf16.hip` | `dense-build-bf16-1024` → `bf16.o` | `/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/libstrata_prefill.a` | `c687fb9e953ac6f25ad563992ac25df9f4b9ff7e0e72956a7505a18b5b322136` |

New GPU sources: `_ps5-new/q38-iq3s-tune5-ecap-rank.hip`: byte copy of /data/build/q38-iq3s-tune5-ecap-rank.hip (= local ps5/q38_iq3s_tune5_ecap_rank.hip); `_ps5-new/dense.hip`: q38-iq3s-tune5-dense-v4.hip with one tile-launch replacement (dense_integrate.py, v4 branch); `_ps5-new/bf16.hip`: byte copy of /data/build/q38-iq3s-tune5-bf16-1024.hip (= local ps5/q38_iq3s_tune5_bf16_1024.hip).

### Header overlays (per object, not per tree)

The modified sources were compiled against private include folders placed before the base include folder (`-I` before the first `-D`). Base objects saw the serve-base headers. So a header can have more than one version inside the binary. `files/include/...` holds the latest version; the other modified version is in `files/_overlay-variants/`; the serve-base version is in `serve-base/`. Reach below is a static include scan that ignores `#if`.

| Header | Version | SHA256 | `-I` folder(s) | Objects that reach it |
| --- | --- | --- | --- | --- |
| `include/strata/core/dflash2.hpp` | final (`files/include/strata/core/dflash2.hpp`) | `e160915127cff6e7dee5999cb2038d3e22a5ac9391204ef18303cf00995790ca` | `/data/build/q38-iq3s-tune5-20261106/df2-loan-build/include` | `loan-chunk1024-build/generate.cpp.o`, `df2-loan-build/dflash2.cpp.o` |
| `include/strata/core/expert_source.hpp` | final (`files/include/strata/core/expert_source.hpp`) | `197591762b7e408f1cb2f1546acfc957053292f2dd690dcce4fe2c0f61a9b60e` | `/data/build/q38-iq3s-20261106/large-hot-build/include`<br>`/data/build/q38-iq3s-tune5-20261106/tail-build/include (identical copy)` | `loan-chunk1024-build/generate.cpp.o`, `ecap-rank-build/verify.cpp.o`, `tail-build/expert_source.cpp.o` |
| `include/strata/core/demand_slots.hpp` | final (`files/include/strata/core/demand_slots.hpp`) | `67150c434520ba8a146ff99153b229e4ec69dd3baccd8c816041210a682294b3` | `/data/build/q38-iq3s-20261106/large-hot-build/include`<br>`/data/build/q38-iq3s-tune5-20261106/tail-build/include (identical copy)` | `loan-chunk1024-build/generate.cpp.o`, `ecap-rank-build/verify.cpp.o`, `tail-build/expert_source.cpp.o` |
| `include/strata/core/expert_source.hpp` | coder-tune4 stager overlay (`files/_overlay-variants/q38-coder-tune4-stager-build/include/strata/core/expert_source.hpp`) | `0d962ff7bc5a9852d07b74b08195afd3f47322ccd5295dfef0e45a683d54c977` | `/data/build/q38-coder-tune4-20261106/stager-build/include` | `lm-build-v3/prefill.cpp.o` (transitively) |
| `include/strata/core/demand_slots.hpp` | coder-tune4 stager overlay (`files/_overlay-variants/q38-coder-tune4-stager-build/include/strata/core/demand_slots.hpp`) | `424ae65833ebf6174531e238cfea7a09252991b003c21aa89f24522f99c6a4ae` | `/data/build/q38-coder-tune4-20261106/stager-build/include` | `lm-build-v3/prefill.cpp.o` (transitively) |
| `include/strata/core/dflash2.hpp` | serve base | `28b26008f5d5da50e7961a467218a88b7241406c4c949cd2554fca8efd185b94` | `/data/build/Strata-q38-serve-20261104/include` | all base objects (and the modified objects not listed above) |
| `include/strata/core/expert_source.hpp` | serve base | `531a75b5b3124857ad08972ea32a7472408d8f904cb5c9dc149cf7479fdc8a49` | `/data/build/Strata-q38-serve-20261104/include` | all base objects (and the modified objects not listed above) |
| `include/strata/core/demand_slots.hpp` | serve base | `84018371d858b0d9705a265759d540ecd2e6cb260586d9e6455d0c2d40501f62` | `/data/build/Strata-q38-serve-20261104/include` | all base objects (and the modified objects not listed above) |

The `tail-build/include` and `large-hot-build/include` copies are byte-identical (shutil.copytree), and both folders contained only these two headers (the IQ3_S and Tune5 archives keep every non-binary file of their build roots). `df2-loan-build/include` contained only `dflash2.hpp`; `stager-build/include` only the two headers shown (its archive kept every `.hpp`; its parent `bestfit-build/include` was written with one header).

## Serve-stage files (base tree for every base object)

The base tree `/data/build/Strata-q38-serve-20261104` = Strata commit `ffa80d73133ea5c548aefe57889a16e8085a938f` + `serve-base/mmq-candidate-full.patch` (identical to the serve evidence `final-source.patch`; 13 files; applies cleanly with `git apply`) + 6 untracked files copied by `build.sh` from the cycle tree (`tests/core/file_gpu_stage_test.cpp` then edited by `source.py`). `build-mmq.sh` appended the `ps5_mmq_native_parity` block to `CMakeLists.txt`; that block needs `/data/build/q38-serve-20261104/mmq-native-parity.cpp` at configure time (`serve-base/outside-tree/…`, the post-`finish-mmq.sh` version). Files below that were modified again later are listed with their serve-stage version here; their final version is in the table above.

| Repo path | Serve-stage SHA256 | Origin | Later modified? |
| --- | --- | --- | --- |
| `CMakeLists.txt` | `edb2f8858eff73de242571464bb1d366ac565519441c400fb9c08046aa0df95c` | ffa80d7 + `mmq-candidate-full.patch` (= `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/CMakeLists.txt`) | no (`files/CMakeLists.txt`) |
| `cmake/hip_backend.cmake` | `cf33418ff57c366d0a9d9af2299a4b0a32d1d29293950c8de16c8988c45dfc55` | ffa80d7 + `mmq-candidate-full.patch` (= `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/cmake/hip_backend.cmake`) | no (`files/cmake/hip_backend.cmake`) |
| `include/strata/core/expert_source.hpp` | `531a75b5b3124857ad08972ea32a7472408d8f904cb5c9dc149cf7479fdc8a49` | ffa80d7 + `mmq-candidate-full.patch` (= `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/include/strata/core/expert_source.hpp`) | yes, see above |
| `include/strata/core/mtp.hpp` | `5a06adce9e4445d526bcac8796b91001bc79a7232c96b7622387beb6cac07f82` | ffa80d7 + `mmq-candidate-full.patch` (= `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/include/strata/core/mtp.hpp`) | no (`files/include/strata/core/mtp.hpp`) |
| `include/strata/core/verify.hpp` | `9eb8a0d52bd907da4115d6ef8e0952587251933af902e5e206fe5d55345838b7` | ffa80d7 + `mmq-candidate-full.patch` (= `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/include/strata/core/verify.hpp`) | no (`files/include/strata/core/verify.hpp`) |
| `include/strata/hip_compat/intrinsics.hpp` | `e0174fb4557535b12174cce23f0a84987fd041b5b40ec61980aafeae5f419801` | ffa80d7 + `mmq-candidate-full.patch` (= `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/include/strata/hip_compat/intrinsics.hpp`) | no (`files/include/strata/hip_compat/intrinsics.hpp`) |
| `src/core/expert_source.cpp` | `ada14c3858c9b741ddbd8fc42d71278fe80fc55c3066b1170f8824eccf257c4c` | ffa80d7 + `mmq-candidate-full.patch` (= `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/src/core/expert_source.cpp`) | yes, see above |
| `src/core/mtp.cpp` | `daaa656a920d9707455c7f93711207bf375b2947942d49e0f7edebe2d6688c11` | ffa80d7 + `mmq-candidate-full.patch` (= `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/src/core/mtp.cpp`) | no (`files/src/core/mtp.cpp`) |
| `src/core/verify.cpp` | `7f48d3f0375a813de221d1a6d95b29107c4b07b5c6280f1ae46a806d6b24173c` | ffa80d7 + `mmq-candidate-full.patch` (= `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/src/core/verify.cpp`) | yes, see above |
| `src/kernels/cuda/iq_kernels.cu` | `ace55f590e662435f2862013756d82f9709d463d60aea2b3fa7483261619df84` | ffa80d7 + `mmq-candidate-full.patch` (= `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/src/kernels/cuda/iq_kernels.cu`) | no (`files/src/kernels/cuda/iq_kernels.cu`) |
| `src/kernels/cuda/native_router.cu` | `ced215a4b46a8035ba51624c7fc8cb4052ab6d241f36931688c7133f3fd28834` | ffa80d7 + `mmq-candidate-full.patch` (= `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/src/kernels/cuda/native_router.cu`) | no (`files/src/kernels/cuda/native_router.cu`) |
| `src/program/generate.cpp` | `ad47ba5c2133b2e43d13e5fe9dafc4b214aa50af3644234dd8602f82da5afb7d` | ffa80d7 + `mmq-candidate-full.patch` (= `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/src/program/generate.cpp`) | yes, see above |
| `src/qwen35/q36_engine.cu` | `d8f32934dc318273ec924a55b57cff0fd4ed8facdc0a2831c988d6c1625c17f4` | ffa80d7 + `mmq-candidate-full.patch` (= `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/src/qwen35/q36_engine.cu`) | no (`files/src/qwen35/q36_engine.cu`) |
| `include/strata/core/demand_copy.hpp` (untracked) | `a99079b3ef95e383f7ec19158174cb1b028d2aaae6a2943970437f0cfe87353d` | `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/include/strata/core/demand_copy.hpp`; same bytes in `results/q38-cycle-2026-11-04/evidence.tar.gz` : `build/source-files/include/strata/core/demand_copy.hpp` | no (`files/include/strata/core/demand_copy.hpp`) |
| `include/strata/core/demand_slots.hpp` (untracked) | `84018371d858b0d9705a265759d540ecd2e6cb260586d9e6455d0c2d40501f62` | `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/include/strata/core/demand_slots.hpp`; same bytes in `results/q38-cycle-2026-11-04/evidence.tar.gz` : `build/source-files/include/strata/core/demand_slots.hpp` | yes, see above |
| `include/strata/core/aio_completion.hpp` (untracked) | `feb861284f56e9a5d022d79af11416411b85d280c5123eeabc9dffaec7d8a91f` | `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/include/strata/core/aio_completion.hpp`; same bytes in `results/q38-cycle-2026-11-04/evidence.tar.gz` : `build/source-files/include/strata/core/aio_completion.hpp` | no (`files/include/strata/core/aio_completion.hpp`) |
| `src/qwen35/q36_attn.cuh` (untracked) | `0d9dcf67dc5f71c1f13332111215d3164fb4ea3834a9cec222dce386a4d667da` | `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/src/qwen35/q36_attn.cuh`; same bytes in `results/q38-cycle-2026-11-04/evidence.tar.gz` : `build/source-files/src/qwen35/q36_attn.cuh` | no (`files/src/qwen35/q36_attn.cuh`) |
| `tests/core/file_gpu_stage_test.cpp` (untracked) | `fe32420a6fdd8ce3737798db558eb8fc8cb7e20c315a2a8037a75f5ac77bdce8` | `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/tests/core/file_gpu_stage_test.cpp`; cycle evidence `build/source-files/` + `source.py` edit | no (`files/tests/core/file_gpu_stage_test.cpp`) |
| `tests/core/q38_transport_base.cpp` (untracked) | `2e34b9c1acace1d4ab24290ec1854bbbf22edc6728e0436b6524dd903538f85b` | `results/q38-serve-2026-11-05/evidence.tar.gz` : `source-files/tests/core/q38_transport_base.cpp`; same bytes in `results/q38-cycle-2026-11-04/evidence.tar.gz` : `build/source-files/tests/core/q38_transport_base.cpp` | no (`files/tests/core/q38_transport_base.cpp`) |

Which untracked files the engine needs: `q36_attn.cuh` (included by the serve-patched `q36_engine.cu`, `libstrata_qwen35.a`), `demand_copy.hpp`, `aio_completion.hpp` (included by `expert_source.cpp`), `demand_slots.hpp` (included by `expert_source.hpp`). The two test files are needed only so that CMake configures with `STRATA_BUILD_TESTS=ON`.

## Origin chains (base → final), every step verified

Each step: parent file + saved patch = child file. "OK" means the strict re-application here gave exactly the archived child (SHA256 shown). Copies are `shutil.copytree` of an include folder.

**generate.cpp**

| Step | Parent | Patch | Child | Child SHA256 | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | serve base `src/program/generate.cpp` | `results/q38-coder-tune5-2026-11-06/raw/release-build/release.patch` (unpacked) | `results/q38-coder-tune5-2026-11-06/raw/release-build/generate.cpp` (unpacked) | `3df9a41e6d0fa9f7344a842ad83c170852b020ff68b598e48214e9e88cc61b50` | OK |
| 2 | `results/q38-coder-tune5-2026-11-06/raw/release-build/generate.cpp` (unpacked) | `results/q38-coder-tune7-2026-11-06/q38-coder-tune7-evidence-20261106.tar.gz` : `raw/hot-build/generate.cpp.patch` | `results/q38-coder-tune7-2026-11-06/q38-coder-tune7-evidence-20261106.tar.gz` : `raw/hot-build/generate.cpp` | `71ca7dd125d8649fd76ab65df09214d1d47c50b22b79236628a26ff2f2c2a635` | OK |
| 3 | `results/q38-coder-tune7-2026-11-06/q38-coder-tune7-evidence-20261106.tar.gz` : `raw/hot-build/generate.cpp` | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/phase-build/generate.cpp.patch` | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/phase-build/generate.cpp` | `fc69787effe7262556cc28670c5fa1fa218634d83cf3a9338ddfb9df95b031c3` | OK |
| 4 | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/phase-build/generate.cpp` | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/large-hot-build/generate.cpp.patch` | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/large-hot-build/generate.cpp` | `da910a1024956539ca501805e43c5567a28599134935d6fdf7fcd4216ed88308` | OK |
| 5 | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/large-hot-build/generate.cpp` | `results/q38-iq3s-tune2-2026-11-06/q38-iq3s-tune2-evidence-20261106.tar.gz` : `raw/adaptive-build/generate.cpp.patch` | `results/q38-iq3s-tune2-2026-11-06/q38-iq3s-tune2-evidence-20261106.tar.gz` : `raw/adaptive-build/generate.cpp` | `d53049f9a7b73f505a2609a8e9869fcbe283678659b12f3db95a5771aa371381` | OK |
| 6 | `results/q38-iq3s-tune2-2026-11-06/q38-iq3s-tune2-evidence-20261106.tar.gz` : `raw/adaptive-build/generate.cpp` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/df2-loan-build/generate.cpp.patch` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/df2-loan-build/generate.cpp` | `e8013ac8762b65823ed62e0197f0cd85e9ec5061433283f04212d897a1c50d74` | OK |
| 7 | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/df2-loan-build/generate.cpp` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/loan-chunk1024-build/generate.cpp.patch` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/loan-chunk1024-build/generate.cpp` | `9d7d2fb9964eb487addb1579f392e9848b5b83624b34ac3b55482f82532b85fe` | OK |

**expert_source.cpp**

| Step | Parent | Patch | Child | Child SHA256 | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | serve base `src/core/expert_source.cpp` | `results/q38-coder-tune3-2026-11-05/evidence.tar.gz` : `bestfit.patch` [section `src/core/expert_source.cpp`] | `results/q38-coder-tune3-2026-11-05/evidence.tar.gz` : `bestfit-build/expert_source.cpp` | `2c74a5cbcd7e041a24e71b38be10bec7075dbbe585ae81d34b97091fe58ee68f` | OK |
| 2 | `results/q38-coder-tune3-2026-11-05/evidence.tar.gz` : `bestfit-build/expert_source.cpp` | `results/q38-coder-tune4-2026-11-06/raw/stager-build/expert_source.cpp.patch` (unpacked) | `results/q38-coder-tune4-2026-11-06/raw/stager-build/expert_source.cpp` (unpacked) | `5754f5672ad09a05871db3bf2986fead1368653a0963f9125555688c705eb7b2` | OK |
| 3 | `results/q38-coder-tune4-2026-11-06/raw/stager-build/expert_source.cpp` (unpacked) | `results/q38-coder-tune7-2026-11-06/q38-coder-tune7-evidence-20261106.tar.gz` : `raw/hot-build/expert_source.cpp.patch` | `results/q38-coder-tune7-2026-11-06/q38-coder-tune7-evidence-20261106.tar.gz` : `raw/hot-build/expert_source.cpp` | `5497d1a42e4a09c365ecfa1c953bf953e533bd4dd77b198b2f317b9c0e13353a` | OK |
| 4 | `results/q38-coder-tune7-2026-11-06/q38-coder-tune7-evidence-20261106.tar.gz` : `raw/hot-build/expert_source.cpp` | `results/q38-coder-tune9-2026-11-06/q38-coder-tune9-evidence-20261106.tar.gz` : `raw/ahead-build/expert_source.cpp.patch` | `results/q38-coder-tune9-2026-11-06/q38-coder-tune9-evidence-20261106.tar.gz` : `raw/ahead-build/expert_source.cpp` | `c434b2a4e9e7281965154c76e1cdccffc9708b3d89185c6b99bc30da0c37ec5e` | OK |
| 5 | `results/q38-coder-tune9-2026-11-06/q38-coder-tune9-evidence-20261106.tar.gz` : `raw/ahead-build/expert_source.cpp` | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/phase-build/expert_source.cpp.patch` | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/phase-build/expert_source.cpp` | `511f0a139b3a22956cfc5f7dd71eb3dd663f829bc441e0bac69bb789613d553d` | OK |
| 6 | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/phase-build/expert_source.cpp` | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/large-hot-build/expert_source.cpp.patch` | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/large-hot-build/expert_source.cpp` | `1cbd66ab385f86c11dd7200f13ea93eba1fcec1459f6238fc550c8254399439f` | OK |
| 7 | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/large-hot-build/expert_source.cpp` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/tail-build/expert_source.cpp.patch` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/tail-build/expert_source.cpp` | `7a5b05d7dfeab599e17f2cc7c088cae6cb70067b3300cbbcac13b7bb90254a0c` | OK |

**verify.cpp**

| Step | Parent | Patch | Child | Child SHA256 | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | serve base `src/core/verify.cpp` | `results/q38-coder-tune4-2026-11-06/raw/route.patch` (unpacked) | `results/q38-coder-tune4-2026-11-06/raw/route-build/verify.cpp` (unpacked) | `d202dd0c91a2578ea8aa3d3b6a6a60ed3b169ec649d832f8a99009d727586965` | OK |
| 2 | `results/q38-coder-tune4-2026-11-06/raw/route-build/verify.cpp` (unpacked) | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/small-stage-build/verify.cpp.patch` | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/small-stage-build/verify.cpp` | `decbd4e8e6305064b7aa0e33f63537c15889265dfe42f8f444992681e14e9cd2` | OK |
| 3 | `results/q38-iq3s-2026-11-06/q38-iq3s-evidence-20261106.tar.gz` : `raw/small-stage-build/verify.cpp` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/ecap-rank-build/verify.cpp.patch` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/ecap-rank-build/verify.cpp` | `49e9cf82fc2bbf851d115e0cba2ab4f25be4ff40ee95ca48795463a305b22ddc` | OK |

**prefill.cpp**

| Step | Parent | Patch | Child | Child SHA256 | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | serve base `src/prefill/prefill.cpp` | `results/q38-coder-tune4-2026-11-06/raw/stager-build/prefill.cpp.patch` (unpacked) | `results/q38-coder-tune4-2026-11-06/raw/stager-build/prefill.cpp` (unpacked) | `52ba1932ef8c7d4a9a37f77ceea74f401804ed4501753a43da7b678f49f334da` | OK |
| 2 | `results/q38-coder-tune4-2026-11-06/raw/stager-build/prefill.cpp` (unpacked) | `results/q38-iq3s-tune2-2026-11-06/q38-iq3s-tune2-evidence-20261106.tar.gz` : `raw/lm-build-v3/prefill.cpp.patch` | `results/q38-iq3s-tune2-2026-11-06/q38-iq3s-tune2-evidence-20261106.tar.gz` : `raw/lm-build-v3/prefill.cpp` | `a1c0ee41b9bc845fe6a10cccdba0a18dbfd148ae7cc51a14ad56c5d82d4deb06` | OK |

**dflash2.cpp**

| Step | Parent | Patch | Child | Child SHA256 | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | serve base `src/core/dflash2.cpp` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/df2-loan-build/dflash2.cpp.patch` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/df2-loan-build/dflash2.cpp` | `471e4551029dc679f69451d99c048e9bc934ef85c589b0fd293156daa0aeba81` | OK |

**gemm.cu**

| Step | Parent | Patch | Child | Child SHA256 | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | serve base `src/prefill/gemm.cu` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/dense-build-bf16-1024/gemm.cu.patch` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/dense-build-bf16-1024/gemm.cu` | `d390749244a256f425fff66e7cae59e10fa9cf8053f4ef82d2160aaa976959c8` | OK |

**moe_mmq.cu**

| Step | Parent | Patch | Child | Child SHA256 | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | serve base `src/prefill/moe_mmq.cu` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/mmq-down-build/moe_mmq.cu.patch` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/mmq-down-build/moe_mmq.cu` | `24a2ebf37f7e03f42171d5ceb257aaed2bafc650cd09f6dcafa6bfa52c70c91a` | OK |

**expert_source.hpp**

| Step | Parent | Patch | Child | Child SHA256 | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | serve base `include/strata/core/expert_source.hpp` | `results/q38-coder-tune4-2026-11-06/raw/stager-build/expert_source.hpp.patch` (unpacked) | `results/q38-coder-tune4-2026-11-06/raw/stager-build/include/strata/core/expert_source.hpp` (unpacked) | `0d962ff7bc5a9852d07b74b08195afd3f47322ccd5295dfef0e45a683d54c977` | OK |
| 2 | `results/q38-coder-tune4-2026-11-06/raw/stager-build/include/strata/core/expert_source.hpp` (unpacked) | `results/q38-coder-tune7-2026-11-06/q38-coder-tune7-evidence-20261106.tar.gz` : `raw/hot-build/expert_source.hpp.patch` | `results/q38-coder-tune7-2026-11-06/q38-coder-tune7-evidence-20261106.tar.gz` : `raw/hot-build/include/strata/core/expert_source.hpp` | `197591762b7e408f1cb2f1546acfc957053292f2dd690dcce4fe2c0f61a9b60e` | OK |

**demand_slots.hpp**

| Step | Parent | Patch | Child | Child SHA256 | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | serve base `include/strata/core/demand_slots.hpp` | `results/q38-coder-tune3-2026-11-05/evidence.tar.gz` : `bestfit.patch` [section `include/strata/core/demand_slots.hpp`] | `results/q38-coder-tune3-2026-11-05/evidence.tar.gz` : `bestfit-build/include/strata/core/demand_slots.hpp` | `424ae65833ebf6174531e238cfea7a09252991b003c21aa89f24522f99c6a4ae` | OK |
| 2 | `results/q38-coder-tune4-2026-11-06/raw/stager-build/include/strata/core/demand_slots.hpp` (unpacked) | `results/q38-coder-tune7-2026-11-06/q38-coder-tune7-evidence-20261106.tar.gz` : `raw/hot-build/demand_slots.hpp.patch` | `results/q38-coder-tune7-2026-11-06/q38-coder-tune7-evidence-20261106.tar.gz` : `raw/hot-build/include/strata/core/demand_slots.hpp` | `67150c434520ba8a146ff99153b229e4ec69dd3baccd8c816041210a682294b3` | OK |

**Copy steps** (`shutil.copytree` of the include folder, byte-identical): demand_slots.hpp copy bestfit->stager: OK; expert_source.hpp copy hot->ahead: OK; expert_source.hpp copy ahead->phase: OK; expert_source.hpp copy phase->large-hot: OK; expert_source.hpp copy large-hot->tail: OK; demand_slots.hpp copy hot->ahead: OK; demand_slots.hpp copy ahead->phase: OK; demand_slots.hpp copy phase->large-hot: OK; demand_slots.hpp copy large-hot->tail: OK.

**Edits without a saved patch**, replayed from the build scripts on the archived helper copies (`raw/evidence-continuation3/helpers/` and the identical local `ps5/` files): `dflash2.hpp` = serve `dflash2.hpp` + 3 declarations before `vram_bytes()` (OK); `dflash2.cpp` = serve `dflash2.cpp` + `<fstream>` + `q38-iq3s-tune5-df2-lease.inc` (OK, agrees with the saved patch); df2-loan `generate.cpp` = adaptive `generate.cpp` + `q38-iq3s-tune5-df2-lease-run.inc` (OK); `dense.hip` = `q38-iq3s-tune5-dense-v4.hip` + one launch replacement (OK); `bf16.hip`, `q38-iq3s-tune5-ecap-rank.hip` = byte copies (OK).

"(unpacked)" entries are local folders without a local tar.gz; they were checked against their own manifests: coder-tune4 `raw/evidence-remote-manifest.json` (183/183 entries match), coder-tune5 `manifest.json` (the 7 `release-build` entries match). All `results/…/*.tar.gz` paths are under `<original-checkout>/ps5/`.

## Exact compile commands of the modified objects

All ran with `cwd=/data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013` and the environment above. "Added -I" are the private folders the builds inserted in front of CMake's own command for that file; without them the command is CMake's command for the same target (with the source/object path changed).

### `/data/build/q38-iq3s-tune5-20261106/loan-chunk1024-build/generate.cpp.o`

Recorded in `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/loan-chunk1024-build/commands.json` index 0. Added -I: `-I/data/build/q38-iq3s-tune5-20261106/df2-loan-build/include`, `-I/data/build/q38-iq3s-20261106/large-hot-build/include`, `-I/data/build/Strata-q38-serve-20261104/src/program`. Object SHA256 (recorded): `2f0862d6ce8f198839dd542cdc8deb7cff8890d494de5bfdc675b4635ba9c99b`.

```
/usr/bin/c++ -I/data/build/q38-iq3s-tune5-20261106/df2-loan-build/include -I/data/build/q38-iq3s-20261106/large-hot-build/include -I/data/build/Strata-q38-serve-20261104/src/program -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_HAVE_QWEN35=1 '-DSTRATA_HIP_ARCHS="gfx1013"' -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_PREFILL_FUSED=1 -DSTRATA_PREFILL_MMQ=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 '-DSTRATA_VERSION="0.1.56"' -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat -I/data/build/Strata-q38-serve-20261104/include -I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include -isystem /opt/rocm/include -isystem /opt/rocm-7.2.4/include -O3 -DNDEBUG -std=c++20 -fPIE -Wall -Wextra -include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h -MD -MT /data/build/q38-iq3s-tune5-20261106/loan-chunk1024-build/generate.cpp.o -MF /data/build/q38-iq3s-tune5-20261106/loan-chunk1024-build/generate.cpp.o.d -o /data/build/q38-iq3s-tune5-20261106/loan-chunk1024-build/generate.cpp.o -c /data/build/q38-iq3s-tune5-20261106/loan-chunk1024-build/generate.cpp
```

### `/data/build/q38-iq3s-tune5-20261106/tail-build/expert_source.cpp.o`

Recorded in `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/tail-build/commands.json` index 0. Added -I: `-I/data/build/q38-iq3s-tune5-20261106/tail-build/include`. Object SHA256 (recorded): `21e8312ef4552a6d4dd46832ade508d90c7eec1b17212921acb5d90082015dfe`.

```
/usr/bin/c++ -I/data/build/q38-iq3s-tune5-20261106/tail-build/include -DSTRATA_HAVE_DFLASH2=1 '-DSTRATA_HIP_ARCHS="gfx1013"' -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 '-DSTRATA_VERSION="0.1.56"' -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -I/data/build/Strata-q38-serve-20261104/include -I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat -I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include -isystem /opt/rocm/include -O3 -DNDEBUG -std=c++20 -fPIC -Wall -Wextra -include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h -MD -MT /data/build/q38-iq3s-tune5-20261106/tail-build/expert_source.cpp.o -MF /data/build/q38-iq3s-tune5-20261106/tail-build/expert_source.cpp.o.d -o /data/build/q38-iq3s-tune5-20261106/tail-build/expert_source.cpp.o -c /data/build/q38-iq3s-tune5-20261106/tail-build/expert_source.cpp
```

### `/data/build/q38-iq3s-tune5-20261106/ecap-rank-build/verify.cpp.o`

Recorded in `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/ecap-rank-build/commands.json` index 2. Added -I: `-I/data/build/q38-iq3s-20261106/large-hot-build/include`. Object SHA256 (recorded): `5f91d19b78c0fa8f713dd9df6076abf17475b68272c55e6d6b4e2785cbdbf269`.

```
/usr/bin/c++ -I/data/build/q38-iq3s-20261106/large-hot-build/include -DSTRATA_HAVE_DFLASH2=1 '-DSTRATA_HIP_ARCHS="gfx1013"' -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 '-DSTRATA_VERSION="0.1.56"' -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -I/data/build/Strata-q38-serve-20261104/include -I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat -I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include -isystem /opt/rocm/include -O3 -DNDEBUG -std=c++20 -fPIC -Wall -Wextra -include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h -MD -MT /data/build/q38-iq3s-tune5-20261106/ecap-rank-build/verify.cpp.o -MF /data/build/q38-iq3s-tune5-20261106/ecap-rank-build/verify.cpp.o.d -o /data/build/q38-iq3s-tune5-20261106/ecap-rank-build/verify.cpp.o -c /data/build/q38-iq3s-tune5-20261106/ecap-rank-build/verify.cpp
```

### `/data/build/q38-iq3s-tune5-20261106/df2-loan-build/dflash2.cpp.o`

Recorded in `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/df2-loan-build/commands.json` index 0. Added -I: `-I/data/build/q38-iq3s-tune5-20261106/df2-loan-build/include`. Object SHA256 (recorded): `3b800c58ec2e1370b6edc117578a7fe4de75190f3ee1a3054f30822383fd0e01`.

```
/usr/bin/c++ -I/data/build/q38-iq3s-tune5-20261106/df2-loan-build/include -DSTRATA_HAVE_DFLASH2=1 '-DSTRATA_HIP_ARCHS="gfx1013"' -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 '-DSTRATA_VERSION="0.1.56"' -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -I/data/build/Strata-q38-serve-20261104/include -I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat -I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include -isystem /opt/rocm/include -O3 -DNDEBUG -std=c++20 -fPIC -Wall -Wextra -include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h -MD -MT /data/build/q38-iq3s-tune5-20261106/df2-loan-build/dflash2.cpp.o -MF /data/build/q38-iq3s-tune5-20261106/df2-loan-build/dflash2.cpp.o.d -o /data/build/q38-iq3s-tune5-20261106/df2-loan-build/dflash2.cpp.o -c /data/build/q38-iq3s-tune5-20261106/df2-loan-build/dflash2.cpp
```

### `/data/build/q38-iq3s-tune5-20261106/ecap-rank-build/ecap.o`

Recorded in `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/ecap-rank-build/commands.json` index 0. Added -I: none. Object SHA256 (recorded): `1dbb78947e015cca0abebdd0de17d6381ade28df8511f3195f77be087296a535`.

```
/opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 -x hip -c /data/build/q38-iq3s-tune5-20261106/ecap-rank-build/q38-iq3s-tune5-ecap-rank.hip -o /data/build/q38-iq3s-tune5-20261106/ecap-rank-build/ecap.o
```

### `/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/gemm.cu.o`

Recorded in `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/dense-build-bf16-1024/commands.json` index 2. Added -I: `-I/data/build/Strata-q38-serve-20261104/src/prefill`. Object SHA256 (recorded): `3339ba3ffb3b5765dcd25f7bd622b272c9aeb830d07b13ce09f759cc66fdd353`.

```
/opt/rocm/bin/amdclang++ -I/data/build/Strata-q38-serve-20261104/src/prefill -DHIPBLASLT_USE_ROCROLLER -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_HIPBLASLT_AVAILABLE=1 '-DSTRATA_HIP_ARCHS="gfx1013"' -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_PREFILL_FUSED=1 -DSTRATA_PREFILL_MMQ=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_ROCBLAS_AVAILABLE=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 '-DSTRATA_VERSION="0.1.56"' -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -I/data/build/Strata-q38-serve-20261104/include -I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat -I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include -isystem /home/ps5/opt/rocblas-gfx1013/include -O3 -DNDEBUG -std=c++20 --offload-arch=gfx1013 -fPIC -Wall -Wextra -include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h -MD -MT /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/gemm.cu.o -MF /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/gemm.cu.o.d -o /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/gemm.cu.o -x hip -c /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/gemm.cu
```

### `/data/build/q38-iq3s-tune2-20261106/lm-build-v3/prefill.cpp.o`

Recorded in `results/q38-iq3s-tune2-2026-11-06/q38-iq3s-tune2-evidence-20261106.tar.gz` : `raw/lm-build-v3/commands.json` index 0. Added -I: `-I/data/build/q38-coder-tune4-20261106/stager-build/include`, `-I/data/build/Strata-q38-serve-20261104/src/prefill`. Object SHA256 (recorded): `3cac21487b513496a5f24022a035381012851e2b50a991974c64ef7950a889d3`.

```
/usr/bin/c++ -I/data/build/q38-coder-tune4-20261106/stager-build/include -I/data/build/Strata-q38-serve-20261104/src/prefill -DHIPBLASLT_USE_ROCROLLER -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_HIPBLASLT_AVAILABLE=1 '-DSTRATA_HIP_ARCHS="gfx1013"' -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_PREFILL_FUSED=1 -DSTRATA_PREFILL_MMQ=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_ROCBLAS_AVAILABLE=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 '-DSTRATA_VERSION="0.1.56"' -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -I/data/build/Strata-q38-serve-20261104/include -I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat -I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include -isystem /opt/rocm/include -isystem /opt/rocm-7.2.4/include -isystem /home/ps5/opt/rocblas-gfx1013/include -O3 -DNDEBUG -std=c++20 -fPIC -Wall -Wextra -include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h -MD -MT /data/build/q38-iq3s-tune2-20261106/lm-build-v3/prefill.cpp.o -MF /data/build/q38-iq3s-tune2-20261106/lm-build-v3/prefill.cpp.o.d -o /data/build/q38-iq3s-tune2-20261106/lm-build-v3/prefill.cpp.o -c /data/build/q38-iq3s-tune2-20261106/lm-build-v3/prefill.cpp
```

### `/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/dense.o`

Recorded in `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/dense-build-bf16-1024/commands.json` index 0. Added -I: none. Object SHA256 (recorded): `1223da48014be76d8963361ff736a293e6d884de11e54a26c89601c9573287d0`.

```
/opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 -I/opt/rocm/include -x hip -c /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/dense.hip -o /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/dense.o
```

### `/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/bf16.o`

Recorded in `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/dense-build-bf16-1024/commands.json` index 1. Added -I: none. Object SHA256 (recorded): `c687fb9e953ac6f25ad563992ac25df9f4b9ff7e0e72956a7505a18b5b322136`.

```
/opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -fPIC -D__HIP_PLATFORM_AMD__=1 -I/opt/rocm/include -x hip -c /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/bf16.hip -o /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/bf16.o
```

### `/data/build/q38-iq3s-tune5-20261106/mmq-down-build/moe_mmq.cu.o`

Recorded in `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/mmq-down-build/commands.json` index 0. Added -I: `-I/data/build/Strata-q38-serve-20261104/src/prefill`. Object SHA256 (recorded): `f9678652bbd4975d4de10c4155e85c89d293aeead50ea1568cc160cb1ea5589a`.

```
/opt/rocm/bin/amdclang++ -I/data/build/Strata-q38-serve-20261104/src/prefill -DGGML_USE_HIP=1 -DSTRATA_MMQ_TQ=1 -DSTRATA_MMQ_TQP=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERIFY_MAX_T=16 '-DSTRATA_VERSION="0.1.56"' -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -I/data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013/ggml-tq-overlay -I/data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013/ggml-tq-overlay/include -I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/include -I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src -I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda -I/data/build/Strata-q38-serve-20261104/include -I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include -O3 -DNDEBUG -std=c++20 --offload-arch=gfx1013 -fPIC -MD -MT /data/build/q38-iq3s-tune5-20261106/mmq-down-build/moe_mmq.cu.o -MF /data/build/q38-iq3s-tune5-20261106/mmq-down-build/moe_mmq.cu.o.d -o /data/build/q38-iq3s-tune5-20261106/mmq-down-build/moe_mmq.cu.o -x hip -c /data/build/q38-iq3s-tune5-20261106/mmq-down-build/moe_mmq.cu
```

### Archive commands

`/data/build/q38-iq3s-tune5-20261106/df2-loan-build/libstrata_engine.a`: `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/df2-loan-build/commands.json` index 2, then `/usr/bin/ranlib` (next index).

```
/usr/bin/ar qc /data/build/q38-iq3s-tune5-20261106/df2-loan-build/libstrata_engine.a CMakeFiles/strata_engine.dir/src/core/layer.cpp.o CMakeFiles/strata_engine.dir/src/core/session.cpp.o /data/build/q38-iq3s-tune5-20261106/tail-build/expert_source.cpp.o CMakeFiles/strata_engine.dir/src/core/remote_experts.cpp.o CMakeFiles/strata_engine.dir/src/core/remote_expert_opt.cu.o CMakeFiles/strata_engine.dir/src/core/expert_cache.cpp.o CMakeFiles/strata_engine.dir/src/core/native_head.cpp.o CMakeFiles/strata_engine.dir/src/core/native_dense.cpp.o /data/build/q38-iq3s-tune5-20261106/ecap-rank-build/verify.cpp.o CMakeFiles/strata_engine.dir/src/core/mtp.cpp.o /data/build/q38-iq3s-tune5-20261106/df2-loan-build/dflash2.cpp.o CMakeFiles/strata_engine.dir/src/core/conversation_snapshot.cpp.o CMakeFiles/strata_engine.dir/src/core/conversation_state.cpp.o CMakeFiles/strata_engine.dir/src/core/conversation_memory.cpp.o CMakeFiles/strata_engine.dir/src/core/peer_experts.cpp.o CMakeFiles/strata_engine.dir/src/core/arch_defaults.cpp.o CMakeFiles/strata_engine.dir/src/core/nv_defaults.cpp.o CMakeFiles/strata_engine.dir/src/core/vmm.cpp.o CMakeFiles/strata_engine.dir/src/core/conversation_file.cpp.o /data/build/q38-iq3s-tune5-20261106/ecap-rank-build/ecap.o
```

`/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/libstrata_prefill.a`: `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/dense-build-bf16-1024/commands.json` index 3, then `/usr/bin/ranlib` (next index).

```
/usr/bin/ar qc /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/libstrata_prefill.a /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/gemm.cu.o CMakeFiles/strata_prefill.dir/src/prefill/kernels.cu.o /data/build/q38-iq3s-tune2-20261106/lm-build-v3/prefill.cpp.o CMakeFiles/strata_prefill.dir/src/prefill/wmma_gemm.cu.o /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/dense.o /data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/bf16.o
```

`/data/build/q38-iq3s-tune5-20261106/mmq-down-build/libstrata_mmq.a`: `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/mmq-down-build/commands.json` index 1, then `/usr/bin/ranlib` (next index).

```
/usr/bin/ar qc /data/build/q38-iq3s-tune5-20261106/mmq-down-build/libstrata_mmq.a /data/build/q38-iq3s-tune5-20261106/mmq-down-build/moe_mmq.cu.o CMakeFiles/strata_mmq.dir/src/prefill/moe_fused.cu.o CMakeFiles/strata_mmq.dir/src/prefill/moe_fused_iq.cu.o CMakeFiles/strata_mmq.dir/src/prefill/moe_f16_kq.cu.o CMakeFiles/strata_mmq.dir/src/prefill/ggml_cuda_host.cu.o CMakeFiles/strata_mmq.dir/ggml-tq-overlay/quantize.cu.o CMakeFiles/strata_mmq.dir/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda/template-instances/mmq-instance-q2_0.cu.o CMakeFiles/strata_mmq.dir/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_xxs.cu.o CMakeFiles/strata_mmq.dir/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_xs.cu.o CMakeFiles/strata_mmq.dir/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_s.cu.o CMakeFiles/strata_mmq.dir/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda/template-instances/mmq-instance-iq3_xxs.cu.o CMakeFiles/strata_mmq.dir/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda/template-instances/mmq-instance-iq3_s.cu.o CMakeFiles/strata_mmq.dir/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_nl.cu.o CMakeFiles/strata_mmq.dir/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_xs.cu.o CMakeFiles/strata_mmq.dir/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda/template-instances/mmq-instance-q8_0.cu.o CMakeFiles/strata_mmq.dir/ggml-tq-overlay/template-instances/mmq-instance-tq2_t.cu.o CMakeFiles/strata_mmq.dir/ggml-tq-overlay/template-instances/mmq-instance-tqk6.cu.o CMakeFiles/strata_mmq.dir/ggml-tq-overlay/template-instances/mmq-instance-tqk7.cu.o CMakeFiles/strata_mmq.dir/ggml-tq-overlay/template-instances/mmq-instance-tqp5.cu.o CMakeFiles/strata_mmq.dir/ggml-tq-overlay/template-instances/mmq-instance-tqp6.cu.o CMakeFiles/strata_mmq.dir/ggml-tq-overlay/template-instances/mmq-instance-tqp7.cu.o
```

## Base libraries (serve stage, CMake)

`libstrata_spec.a`, `libstrata_qwen35.a`, `libstrata_kernels.a`, `libstrata_core.a`, `libstrata_kernels_cpu.a`, `ggml/src/libggml-cpu.a`, `ggml/src/libggml-base.a`, and the base members of the three replaced archives, were built by `cmake --build /data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013 --target strata ps5_mmq_native_parity -j2` after this configure (from `serve-base/scripts/build-mmq.sh`):

```
cmake -S /data/build/Strata-q38-serve-20261104 -B /data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1013 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++ \
  -DCMAKE_PREFIX_PATH='/opt/rocm;/home/ps5/opt/rocblas-gfx1013' \
  -Dhip_DIR=/opt/rocm/lib/cmake/hip -Dhipblas_DIR=/opt/rocm/lib/cmake/hipblas \
  -Drocblas_DIR=/home/ps5/opt/rocblas-gfx1013/lib/cmake/rocblas \
  -DSTRATA_GGML_DIR=/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d \
  -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ_KQUANTS=OFF -DSTRATA_BUILD_TESTS=ON
```

Per-object base commands were not saved for every target. What is recorded (CMake's own command, recovered from commands that the builds took from `ninja -t commands` of this build folder):

| Target (library) | Recorded flags (defines and includes) | Source of the record |
| --- | --- | --- |
| strata (generate.cpp) | `-DSTRATA_HAVE_DFLASH2=1` `-DSTRATA_HAVE_QWEN35=1` `-DSTRATA_HIP_ARCHS="gfx1013"` `-DSTRATA_NATIVE_EXPERTS=1` `-DSTRATA_PREFILL_FUSED=1` `-DSTRATA_PREFILL_MMQ=1` `-DSTRATA_Q6K_EXPERTS=1` `-DSTRATA_USE_HIP=1` `-DSTRATA_VERIFY_MAX_T=16` `-DSTRATA_VERSION="0.1.56"` `-DUSE_PROF_API=1` `-D__HIP_PLATFORM_AMD__=1` `-I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat` `-I/data/build/Strata-q38-serve-20261104/include` `-I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include` `-isystem /opt/rocm/include` `-isystem /opt/rocm-7.2.4/include` `-O3` `-DNDEBUG` `-std=c++20` `-fPIE` `-Wall` `-Wextra` `-include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/loan-chunk1024-build/commands.json` #0 minus the added -I |
| strata_engine (.cpp) | `-DSTRATA_HAVE_DFLASH2=1` `-DSTRATA_HIP_ARCHS="gfx1013"` `-DSTRATA_NATIVE_EXPERTS=1` `-DSTRATA_Q6K_EXPERTS=1` `-DSTRATA_USE_HIP=1` `-DSTRATA_VERIFY_MAX_T=16` `-DSTRATA_VERSION="0.1.56"` `-DUSE_PROF_API=1` `-D__HIP_PLATFORM_AMD__=1` `-I/data/build/Strata-q38-serve-20261104/include` `-I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat` `-I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include` `-isystem /opt/rocm/include` `-O3` `-DNDEBUG` `-std=c++20` `-fPIC` `-Wall` `-Wextra` `-include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/df2-loan-build/commands.json` #0 minus the added -I |
| strata_prefill (.cu) | `-DHIPBLASLT_USE_ROCROLLER` `-DSTRATA_HAVE_DFLASH2=1` `-DSTRATA_HIPBLASLT_AVAILABLE=1` `-DSTRATA_HIP_ARCHS="gfx1013"` `-DSTRATA_NATIVE_EXPERTS=1` `-DSTRATA_PREFILL_FUSED=1` `-DSTRATA_PREFILL_MMQ=1` `-DSTRATA_Q6K_EXPERTS=1` `-DSTRATA_ROCBLAS_AVAILABLE=1` `-DSTRATA_USE_HIP=1` `-DSTRATA_VERIFY_MAX_T=16` `-DSTRATA_VERSION="0.1.56"` `-DUSE_PROF_API=1` `-D__HIP_PLATFORM_AMD__=1` `-D__HIP_ROCclr__=1` `-I/data/build/Strata-q38-serve-20261104/include` `-I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat` `-I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include` `-isystem /home/ps5/opt/rocblas-gfx1013/include` `-O3` `-DNDEBUG` `-std=c++20` `--offload-arch=gfx1013` `-fPIC` `-Wall` `-Wextra` `-include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/dense-build-bf16-1024/commands.json` #2 minus the added -I |
| strata_prefill (.cpp) | `-DHIPBLASLT_USE_ROCROLLER` `-DSTRATA_HAVE_DFLASH2=1` `-DSTRATA_HIPBLASLT_AVAILABLE=1` `-DSTRATA_HIP_ARCHS="gfx1013"` `-DSTRATA_NATIVE_EXPERTS=1` `-DSTRATA_PREFILL_FUSED=1` `-DSTRATA_PREFILL_MMQ=1` `-DSTRATA_Q6K_EXPERTS=1` `-DSTRATA_ROCBLAS_AVAILABLE=1` `-DSTRATA_USE_HIP=1` `-DSTRATA_VERIFY_MAX_T=16` `-DSTRATA_VERSION="0.1.56"` `-DUSE_PROF_API=1` `-D__HIP_PLATFORM_AMD__=1` `-I/data/build/Strata-q38-serve-20261104/include` `-I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat` `-I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include` `-isystem /opt/rocm/include` `-isystem /opt/rocm-7.2.4/include` `-isystem /home/ps5/opt/rocblas-gfx1013/include` `-O3` `-DNDEBUG` `-std=c++20` `-fPIC` `-Wall` `-Wextra` `-include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h` | `results/q38-iq3s-tune2-2026-11-06/q38-iq3s-tune2-evidence-20261106.tar.gz` : `raw/lm-build-v3/commands.json` #0 minus the added -I |
| strata_mmq (.cu) | `-DGGML_USE_HIP=1` `-DSTRATA_MMQ_TQ=1` `-DSTRATA_MMQ_TQP=1` `-DSTRATA_Q6K_EXPERTS=1` `-DSTRATA_VERIFY_MAX_T=16` `-DSTRATA_VERSION="0.1.56"` `-DUSE_PROF_API=1` `-D__HIP_PLATFORM_AMD__=1` `-D__HIP_ROCclr__=1` `-I/data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013/ggml-tq-overlay` `-I/data/build/Strata-q38-serve-20261104/build-hip-mmq-gfx1013/ggml-tq-overlay/include` `-I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/include` `-I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src` `-I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda` `-I/data/build/Strata-q38-serve-20261104/include` `-I/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/../include` `-O3` `-DNDEBUG` `-std=c++20` `--offload-arch=gfx1013` `-fPIC` | `results/q38-iq3s-tune5-2026-11-06/q38-iq3s-tune5-continuation3.tar.gz` : `raw/mmq-down-build/commands.json` #0 minus the added -I |
| strata_kernels (.cu) | `-DSTRATA_HAVE_DFLASH2=1` `-DSTRATA_HIP_ARCHS="gfx1013"` `-DSTRATA_Q6K_EXPERTS=1` `-DSTRATA_USE_HIP=1` `-DSTRATA_VERIFY_MAX_T=16` `-DSTRATA_VERSION="0.1.56"` `-DUSE_PROF_API=1` `-D__HIP_PLATFORM_AMD__=1` `-D__HIP_ROCclr__=1` `-I/data/build/Strata-q38-serve-20261104/third_party/ggml` `-I/data/build/Strata-q38-serve-20261104/include` `-I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat` `-O3` `-DNDEBUG` `-std=c++20` `--offload-arch=gfx1013` `-fPIC` `-Wall` `-Wextra` `-include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h` | `results/q38-coder-tune4-2026-11-06/raw/route_window_parity-commands.txt` (a `ninja -t commands` listing; its probe lines equal `route-build/commands.json`, which came from this build folder) |
| strata_kernels (.cpp) | `-DSTRATA_HAVE_DFLASH2=1` `-DSTRATA_HIP_ARCHS="gfx1013"` `-DSTRATA_Q6K_EXPERTS=1` `-DSTRATA_USE_HIP=1` `-DSTRATA_VERIFY_MAX_T=16` `-DSTRATA_VERSION="0.1.56"` `-DUSE_PROF_API=1` `-D__HIP_PLATFORM_AMD__=1` `-I/data/build/Strata-q38-serve-20261104/third_party/ggml` `-I/data/build/Strata-q38-serve-20261104/include` `-I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat` `-isystem /opt/rocm/include` `-O3` `-DNDEBUG` `-std=c++20` `-fPIC` `-Wall` `-Wextra` `-include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h` | `results/q38-coder-tune4-2026-11-06/raw/route_window_parity-commands.txt` (a `ninja -t commands` listing; its probe lines equal `route-build/commands.json`, which came from this build folder) |
| strata_core (.cu) | `-DSTRATA_HAVE_DFLASH2=1` `-DSTRATA_HIP_ARCHS="gfx1013"` `-DSTRATA_Q6K_EXPERTS=1` `-DSTRATA_USE_HIP=1` `-DSTRATA_VERIFY_MAX_T=16` `-DSTRATA_VERSION="0.1.56"` `-DUSE_PROF_API=1` `-D__HIP_PLATFORM_AMD__=1` `-D__HIP_ROCclr__=1` `-I/data/build/Strata-q38-serve-20261104/include` `-I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat` `-O3` `-DNDEBUG` `-std=c++20` `--offload-arch=gfx1013` `-fPIC` `-Wall` `-Wextra` `-include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h` | `results/q38-coder-tune4-2026-11-06/raw/route_window_parity-commands.txt` (a `ninja -t commands` listing; its probe lines equal `route-build/commands.json`, which came from this build folder) |
| strata_core (.cpp) | `-DSTRATA_HAVE_DFLASH2=1` `-DSTRATA_HIP_ARCHS="gfx1013"` `-DSTRATA_Q6K_EXPERTS=1` `-DSTRATA_USE_HIP=1` `-DSTRATA_VERIFY_MAX_T=16` `-DSTRATA_VERSION="0.1.56"` `-DUSE_PROF_API=1` `-D__HIP_PLATFORM_AMD__=1` `-I/data/build/Strata-q38-serve-20261104/include` `-I/data/build/Strata-q38-serve-20261104/include/strata/hip_compat` `-isystem /opt/rocm/include` `-O3` `-DNDEBUG` `-std=c++20` `-fPIC` `-Wall` `-Wextra` `-include /data/build/Strata-q38-serve-20261104/include/strata/hip_compat/cuda_runtime.h` | `results/q38-coder-tune4-2026-11-06/raw/route_window_parity-commands.txt` (a `ninja -t commands` listing; its probe lines equal `route-build/commands.json`, which came from this build folder) |
| strata_spec, strata_qwen35, strata_kernels_cpu, ggml-base, ggml-cpu | not recorded | produced by the configure above; ggml-cpu uses `GGML_NATIVE=ON` (`-march=native`, PS5 Zen 2 host) |

Recorded base build products (consistent in every later `preserved_hashes`): `strata` `64a39de44ef0b3201d0e195692b87882c8073d10ba3fa78dd8d672a553080c7e`, `libstrata_kernels.a` `148600ed0825a7f0a542d46cbeac53debed6f8502b311bf1b5001ae91821c48b`, `libstrata_core.a` `742aaea0897b59d2c681163022dbc987618f7a8f8cb868a21e18d5a23d696cc3`, `libstrata_mmq.a` `fa6fcccb8f7caa4df8ac8549837183a765cacd73d9c856b70b64e405199e3176` (not linked; its members are), `libstrata_engine.a` `67ad8660143be7bc83cc50b535a0851c6f0844ab410a03f2dbeff0fe0ef0cf08` (not linked), `libstrata_prefill.a` `ce4866cf0cbb5b92f6a376064e8d69b19a27f03235853a614e424c4cfef12f7e` (not linked). No hash was recorded for `libstrata_spec.a`, `libstrata_qwen35.a`, `libstrata_kernels_cpu.a` or the ggml libraries.

Serve-stage build history (from the serve evidence logs): `build-mmq.sh` did a full 163-step build (13:29, exit 127 from a script error after the strata link); a later fix (`mmq-loader-fix.log`, 13:36) re-ran CMake for the parity-test block and recompiled 20 `strata_mmq` objects from unchanged sources, then three parity-only rebuilds; the tree diff at 13:44 (`mmq-candidate-full.patch`) equals the one collected at the end of the stage (`final-source.patch`). The strata_mmq members used by `mmq-down-build` are those recompiled objects, from the same sources and flags.

## Not in the archives (external inputs, unmodified as far as all scripts show)

- **llama.cpp / ggml at `3cf03257f219afbe7334045ff7c6a06ac68c627d`** (`/data/build/llama-3cf03257…`, upstream ggml-org/llama.cpp, the commit Strata pins in `CMakeLists.txt` and `setup.py`). Used for ggml-base, ggml-cpu, the strata_mmq template instances and the configure-time `ggml-tq-overlay`. No local copy and no recorded file hashes; no script writes into it.
- **ROCm 7.2.4** (`/opt/rocm`, `/opt/rocm-7.2.4`: amdclang++, hipBLAS 3.2.70204, hipBLASLt 1.2.70204, libamdhip64 7.2.70204).
- **rocBLAS 5.8 built for gfx1013** (`/home/ps5/opt/rocblas-gfx1013`; its headers are on the include path of `gemm.cu` and `prefill.cpp`). Build recipe: `<original-checkout>/PS5_GFX1013_PORT.md` §5.2 (branch `gfx1013-cyanskillfish`, no pinned commit).
- `/home/ps5/compat` (libxml2/libicu for the host tools), `/usr/bin/c++`, CMake, Ninja on the PS5 Linux image.

## Output folder

| Path | Content |
| --- | --- |
| `files/` | final content at repo-relative paths: every file that differs from ffa80d7 in the final binary's sources (post-serve modifications, serve-only modifications, untracked files); `_overlay-variants/` (second header version) and `_ps5-new/` (non-repo GPU sources) |
| `serve-base/` | `mmq-candidate-full.patch` (apply on ffa80d7), `parent-full.patch`/`candidate-full.patch` (history), `untracked/`, `full/` (the 13 patched files in full), `outside-tree/` (`mmq-native-parity.cpp`), `scripts/` |
| `build-layout/` | the modified sources, include overlays, `commands.json` and `provenance.json` at their original `/data/build/...` paths, for replaying the recorded commands (see `rebuild.md`) |
| `serve-base/serve-tree.sha256` | expected hashes of the 19 serve-stage files plus the 11 base files that later builds recorded, relative to the tree root (`sha256sum -c`) |
| `build-layout.sha256` | hashes of `build-layout/` at their `/data/build/...` paths (`sha256sum -c` after copying) |
| `expected-outputs.sha256` | hashes the PS5 recorded for the base build products, every replayed object/archive, and the final binary |
| `rebuild.md` | ordered rebuild steps |

SHA256 of every file in this folder:

```
424ae65833ebf6174531e238cfea7a09252991b003c21aa89f24522f99c6a4ae  build-layout/data/build/q38-coder-tune4-20261106/stager-build/include/strata/core/demand_slots.hpp
0d962ff7bc5a9852d07b74b08195afd3f47322ccd5295dfef0e45a683d54c977  build-layout/data/build/q38-coder-tune4-20261106/stager-build/include/strata/core/expert_source.hpp
67150c434520ba8a146ff99153b229e4ec69dd3baccd8c816041210a682294b3  build-layout/data/build/q38-iq3s-20261106/large-hot-build/include/strata/core/demand_slots.hpp
197591762b7e408f1cb2f1546acfc957053292f2dd690dcce4fe2c0f61a9b60e  build-layout/data/build/q38-iq3s-20261106/large-hot-build/include/strata/core/expert_source.hpp
43ecd2c212866ea678641b567fe1bbac640628cf353537ed025cfa22af4a4527  build-layout/data/build/q38-iq3s-tune2-20261106/lm-build-v3/commands.json
a1c0ee41b9bc845fe6a10cccdba0a18dbfd148ae7cc51a14ad56c5d82d4deb06  build-layout/data/build/q38-iq3s-tune2-20261106/lm-build-v3/prefill.cpp
d7899fe6d2893941646076b70a1700f53673c5bbff42f7dcd0bd1100c5a59581  build-layout/data/build/q38-iq3s-tune2-20261106/lm-build-v3/provenance.json
4b8583250c5cba772bc714d20a3e0e125ce12caa22a027356c8dac5337eb1a87  build-layout/data/build/q38-iq3s-tune5-20261106/combohc-build/commands.json
bb14da4db4dd5da72350cee75ec98e034cbf1ceb80d4ee049e0cfd7d32d774c5  build-layout/data/build/q38-iq3s-tune5-20261106/combohc-build/provenance.json
59aeec143cf969f0d92dc1c55474efb00eabda1df47da433d0f4c3f2548508f5  build-layout/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/bf16.hip
0291bdffb9867fdf9e39033890c61ec97128ecfca9cc30a741d54a93452b48ea  build-layout/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/commands.json
c9dc990a4c4162d97f682014472ddb013a7064c46ebecab94fd0bad992d2eb5e  build-layout/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/dense.hip
d390749244a256f425fff66e7cae59e10fa9cf8053f4ef82d2160aaa976959c8  build-layout/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/gemm.cu
7dd0125fdd33fcdf25c973f922d67dc00fa7244831520ee736bc61d7f1772a8c  build-layout/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024/provenance.json
ccdfe4cf4abcc794d4d60e37c11b8fb9b647b289823963f6a23969dadef18189  build-layout/data/build/q38-iq3s-tune5-20261106/df2-loan-build/commands.json
471e4551029dc679f69451d99c048e9bc934ef85c589b0fd293156daa0aeba81  build-layout/data/build/q38-iq3s-tune5-20261106/df2-loan-build/dflash2.cpp
e160915127cff6e7dee5999cb2038d3e22a5ac9391204ef18303cf00995790ca  build-layout/data/build/q38-iq3s-tune5-20261106/df2-loan-build/include/strata/core/dflash2.hpp
595d551c09b1bb5219181a95670797a1de33823a76547c982847109c7fed7cbf  build-layout/data/build/q38-iq3s-tune5-20261106/df2-loan-build/provenance.json
f33b2019000fc9d7b8673b72f407aed864405a2a8d319b322e8a92a088533b26  build-layout/data/build/q38-iq3s-tune5-20261106/ecap-rank-build/commands.json
4358ef68faf6f858f4910e096264469d87969a73aeba26ace117be3e3dee252a  build-layout/data/build/q38-iq3s-tune5-20261106/ecap-rank-build/provenance.json
91211da27695aa3c360391d8f2a152da137951d28e3ecb93492e6ce245187507  build-layout/data/build/q38-iq3s-tune5-20261106/ecap-rank-build/q38-iq3s-tune5-ecap-rank.hip
49e9cf82fc2bbf851d115e0cba2ab4f25be4ff40ee95ca48795463a305b22ddc  build-layout/data/build/q38-iq3s-tune5-20261106/ecap-rank-build/verify.cpp
462ac06aa16c7414bc3e9b9ec5d8b5f7bd9754df4250efb5aa0ae14884effb5f  build-layout/data/build/q38-iq3s-tune5-20261106/loan-chunk1024-build/commands.json
9d7d2fb9964eb487addb1579f392e9848b5b83624b34ac3b55482f82532b85fe  build-layout/data/build/q38-iq3s-tune5-20261106/loan-chunk1024-build/generate.cpp
ebdf171fbcd6b326e80a6f3400514ba0b7b4f2b3053aaa38520fb15df84f6775  build-layout/data/build/q38-iq3s-tune5-20261106/loan-chunk1024-build/provenance.json
e7bccb1983ff238d7678d7e18b9cfe1417d809dc8ba90b9e817caca2f701b230  build-layout/data/build/q38-iq3s-tune5-20261106/mmq-down-build/commands.json
24a2ebf37f7e03f42171d5ceb257aaed2bafc650cd09f6dcafa6bfa52c70c91a  build-layout/data/build/q38-iq3s-tune5-20261106/mmq-down-build/moe_mmq.cu
6bd84867b6611f131be9d0d0cc78fccf651d3962725eb6c35436a661b2c45fb9  build-layout/data/build/q38-iq3s-tune5-20261106/mmq-down-build/provenance.json
ccc27bc73a896636215a0b1e3f186f7b84d597bffdf5edeff4b8598af1db2aa3  build-layout/data/build/q38-iq3s-tune5-20261106/tail-build/commands.json
7a5b05d7dfeab599e17f2cc7c088cae6cb70067b3300cbbcac13b7bb90254a0c  build-layout/data/build/q38-iq3s-tune5-20261106/tail-build/expert_source.cpp
67150c434520ba8a146ff99153b229e4ec69dd3baccd8c816041210a682294b3  build-layout/data/build/q38-iq3s-tune5-20261106/tail-build/include/strata/core/demand_slots.hpp
197591762b7e408f1cb2f1546acfc957053292f2dd690dcce4fe2c0f61a9b60e  build-layout/data/build/q38-iq3s-tune5-20261106/tail-build/include/strata/core/expert_source.hpp
f8f52c23117e1c574a238a84f746d550fc75e76982659f24bdd9e06f46f7468f  build-layout/data/build/q38-iq3s-tune5-20261106/tail-build/provenance.json
1bfbabc921407c1cf8d011a0d2c07e864c1e6ef3f2b67c9893cb10a882e6352c  build-layout/data/build/q38-serve-20261104/mmq-native-parity.cpp
807f5e860ccb5f400723d086932a4c6fd231db4702c5b0585154013a49d9d12d  build-layout.sha256
a7fd172f92f82bbcf49f683f95f8c13af93f1e1b0a3c230801abf2dbfe813724  expected-outputs.sha256
edb2f8858eff73de242571464bb1d366ac565519441c400fb9c08046aa0df95c  files/CMakeLists.txt
424ae65833ebf6174531e238cfea7a09252991b003c21aa89f24522f99c6a4ae  files/_overlay-variants/q38-coder-tune4-stager-build/include/strata/core/demand_slots.hpp
0d962ff7bc5a9852d07b74b08195afd3f47322ccd5295dfef0e45a683d54c977  files/_overlay-variants/q38-coder-tune4-stager-build/include/strata/core/expert_source.hpp
59aeec143cf969f0d92dc1c55474efb00eabda1df47da433d0f4c3f2548508f5  files/_ps5-new/bf16.hip
c9dc990a4c4162d97f682014472ddb013a7064c46ebecab94fd0bad992d2eb5e  files/_ps5-new/dense.hip
91211da27695aa3c360391d8f2a152da137951d28e3ecb93492e6ce245187507  files/_ps5-new/q38-iq3s-tune5-ecap-rank.hip
cf33418ff57c366d0a9d9af2299a4b0a32d1d29293950c8de16c8988c45dfc55  files/cmake/hip_backend.cmake
feb861284f56e9a5d022d79af11416411b85d280c5123eeabc9dffaec7d8a91f  files/include/strata/core/aio_completion.hpp
a99079b3ef95e383f7ec19158174cb1b028d2aaae6a2943970437f0cfe87353d  files/include/strata/core/demand_copy.hpp
67150c434520ba8a146ff99153b229e4ec69dd3baccd8c816041210a682294b3  files/include/strata/core/demand_slots.hpp
e160915127cff6e7dee5999cb2038d3e22a5ac9391204ef18303cf00995790ca  files/include/strata/core/dflash2.hpp
197591762b7e408f1cb2f1546acfc957053292f2dd690dcce4fe2c0f61a9b60e  files/include/strata/core/expert_source.hpp
5a06adce9e4445d526bcac8796b91001bc79a7232c96b7622387beb6cac07f82  files/include/strata/core/mtp.hpp
9eb8a0d52bd907da4115d6ef8e0952587251933af902e5e206fe5d55345838b7  files/include/strata/core/verify.hpp
e0174fb4557535b12174cce23f0a84987fd041b5b40ec61980aafeae5f419801  files/include/strata/hip_compat/intrinsics.hpp
471e4551029dc679f69451d99c048e9bc934ef85c589b0fd293156daa0aeba81  files/src/core/dflash2.cpp
7a5b05d7dfeab599e17f2cc7c088cae6cb70067b3300cbbcac13b7bb90254a0c  files/src/core/expert_source.cpp
daaa656a920d9707455c7f93711207bf375b2947942d49e0f7edebe2d6688c11  files/src/core/mtp.cpp
49e9cf82fc2bbf851d115e0cba2ab4f25be4ff40ee95ca48795463a305b22ddc  files/src/core/verify.cpp
ace55f590e662435f2862013756d82f9709d463d60aea2b3fa7483261619df84  files/src/kernels/cuda/iq_kernels.cu
ced215a4b46a8035ba51624c7fc8cb4052ab6d241f36931688c7133f3fd28834  files/src/kernels/cuda/native_router.cu
d390749244a256f425fff66e7cae59e10fa9cf8053f4ef82d2160aaa976959c8  files/src/prefill/gemm.cu
24a2ebf37f7e03f42171d5ceb257aaed2bafc650cd09f6dcafa6bfa52c70c91a  files/src/prefill/moe_mmq.cu
a1c0ee41b9bc845fe6a10cccdba0a18dbfd148ae7cc51a14ad56c5d82d4deb06  files/src/prefill/prefill.cpp
9d7d2fb9964eb487addb1579f392e9848b5b83624b34ac3b55482f82532b85fe  files/src/program/generate.cpp
0d9dcf67dc5f71c1f13332111215d3164fb4ea3834a9cec222dce386a4d667da  files/src/qwen35/q36_attn.cuh
d8f32934dc318273ec924a55b57cff0fd4ed8facdc0a2831c988d6c1625c17f4  files/src/qwen35/q36_engine.cu
fe32420a6fdd8ce3737798db558eb8fc8cb7e20c315a2a8037a75f5ac77bdce8  files/tests/core/file_gpu_stage_test.cpp
2e34b9c1acace1d4ab24290ec1854bbbf22edc6728e0436b6524dd903538f85b  files/tests/core/q38_transport_base.cpp
ea761fdefa55830f4c64818c6868defb071554b94d4bbadbd785e2f4a1bccc3f  serve-base/candidate-full.patch
edb2f8858eff73de242571464bb1d366ac565519441c400fb9c08046aa0df95c  serve-base/full/CMakeLists.txt
cf33418ff57c366d0a9d9af2299a4b0a32d1d29293950c8de16c8988c45dfc55  serve-base/full/cmake/hip_backend.cmake
531a75b5b3124857ad08972ea32a7472408d8f904cb5c9dc149cf7479fdc8a49  serve-base/full/include/strata/core/expert_source.hpp
5a06adce9e4445d526bcac8796b91001bc79a7232c96b7622387beb6cac07f82  serve-base/full/include/strata/core/mtp.hpp
9eb8a0d52bd907da4115d6ef8e0952587251933af902e5e206fe5d55345838b7  serve-base/full/include/strata/core/verify.hpp
e0174fb4557535b12174cce23f0a84987fd041b5b40ec61980aafeae5f419801  serve-base/full/include/strata/hip_compat/intrinsics.hpp
ada14c3858c9b741ddbd8fc42d71278fe80fc55c3066b1170f8824eccf257c4c  serve-base/full/src/core/expert_source.cpp
daaa656a920d9707455c7f93711207bf375b2947942d49e0f7edebe2d6688c11  serve-base/full/src/core/mtp.cpp
7f48d3f0375a813de221d1a6d95b29107c4b07b5c6280f1ae46a806d6b24173c  serve-base/full/src/core/verify.cpp
ace55f590e662435f2862013756d82f9709d463d60aea2b3fa7483261619df84  serve-base/full/src/kernels/cuda/iq_kernels.cu
ced215a4b46a8035ba51624c7fc8cb4052ab6d241f36931688c7133f3fd28834  serve-base/full/src/kernels/cuda/native_router.cu
ad47ba5c2133b2e43d13e5fe9dafc4b214aa50af3644234dd8602f82da5afb7d  serve-base/full/src/program/generate.cpp
d8f32934dc318273ec924a55b57cff0fd4ed8facdc0a2831c988d6c1625c17f4  serve-base/full/src/qwen35/q36_engine.cu
1791f69a42b8f9f16a2de5c56ac65d1f367f7156b0d8a4df811c9444b8a01829  serve-base/mmq-candidate-full.patch
1bfbabc921407c1cf8d011a0d2c07e864c1e6ef3f2b67c9893cb10a882e6352c  serve-base/outside-tree/data/build/q38-serve-20261104/mmq-native-parity.cpp
bce75a835ee56cb77a245437e7872aed66618cf50155ca0143cc5ecdaaea09ce  serve-base/parent-full.patch
a4aa2312bf75e01270d05e4147a0a2be781c3c81084b097dbed34b6b5aee6232  serve-base/scripts/build-mmq.sh
adef88469b3e7d00de70bad167e78ca208f034e8c44803127616396fe1fe380d  serve-base/scripts/build.sh
7f0dbb8ea3f707fd5ba74746584df01e180c983a62910046727bfa95e238276e  serve-base/scripts/finish-mmq.sh
4f63e7e3600f7d1a8ba100a0baf63acea2374837cde3c7cb45823fe93f9a1050  serve-base/scripts/source.py
614e53af4722c876e921ce8cc5277a759727cc587501b4df320d4a366ae76e97  serve-base/serve-tree.sha256
feb861284f56e9a5d022d79af11416411b85d280c5123eeabc9dffaec7d8a91f  serve-base/untracked/include/strata/core/aio_completion.hpp
a99079b3ef95e383f7ec19158174cb1b028d2aaae6a2943970437f0cfe87353d  serve-base/untracked/include/strata/core/demand_copy.hpp
84018371d858b0d9705a265759d540ecd2e6cb260586d9e6455d0c2d40501f62  serve-base/untracked/include/strata/core/demand_slots.hpp
0d9dcf67dc5f71c1f13332111215d3164fb4ea3834a9cec222dce386a4d667da  serve-base/untracked/src/qwen35/q36_attn.cuh
fe32420a6fdd8ce3737798db558eb8fc8cb7e20c315a2a8037a75f5ac77bdce8  serve-base/untracked/tests/core/file_gpu_stage_test.cpp
2e34b9c1acace1d4ab24290ec1854bbbf22edc6728e0436b6524dd903538f85b  serve-base/untracked/tests/core/q38_transport_base.cpp
```
