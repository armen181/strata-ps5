# Native Strata on PS5 OS: continuation log

Last updated: 10 November 2026. This is the main handover for another coding agent.

**Latest checkpoint:** see [CURRENT_STATE.md](CURRENT_STATE.md). The native
title runs our engine and serves the 68 GB IQ2_XS model on the console. The
second completion audit's three defects are fixed, MTP drafting is implemented
and host-tested, and the third audit's four reproduced defects are fixed
([strata-missing-audit-3-fixes.md](strata-missing-audit-3-fixes.md)). The title
now reads its settings from `/data/strata/engine.conf`. **A fresh title is
linked from this source — eboot
`af1f6b57a06400a4f8ba168896817b3770ae696001b75b72c60e7a2643cb876e`,
50,712,885 bytes — but it has not been deployed or run on a console**, and no
number is claimed for it. The console checklist is
[docs/CONSOLE_VALIDATION.md](docs/CONSOLE_VALIDATION.md). Everything measured on
the console below belongs to earlier builds (last deployed `3d25c260...`,
50,443,077 bytes); do not carry those numbers over. Historical sections
describe earlier states; do not mistake them for this checkpoint.

## Objective and scope

Port Strata's expert-streaming workload to native PS5 OS. The user now explicitly
chooses **IQ2_XS from ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF** and authorizes
a fresh download to native storage. Earlier IQ3_S work and Linux files stay
preserved. The priority is **single-M.2 inference first**: download and validate
the selected model, then generate text before simultaneous-SSD work.
The native mount mapping does not yet establish access to the Linux model data.
Preserve the existing Linux setup.
The user has now authorized implementation and console work.

Work only in `ps5-native/` and its own native application directory on the
console. Do not change the other agent's Linux engine files, models, drivers,
clocks, boot files or partitions. Do not format the ext4 M.2. See
[the existing storage policy](../docs/background/CRITICAL_M2_PS5_STORAGE.md).

## Historical starting point (before the first native console run)

- Console address supplied by the user: `<ps5-ip>`.
- TCP 9021 accepted a connection. The port has not yet executed our program.
- TCP 2121 (FTP) and 2323 (shsrv) refused connections in the last checks.
- Exact firmware, active homebrew environment and native-title loader are
  unknown. Prefer a small read-only native identification probe before choosing
  further integration. Do not update firmware.
- No program from this project has yet been uploaded or run on the console.
- Existing C++17 storage library and host CLI are implemented, with persistent
  workers, batch barriers, weighted/hash placement, direct-read alignment,
  checksum verification and JSON metrics.
- GCC/Clang host checks, ASan/UBSan and TSan checks passed. Native static-library
  compilation passed using public SDK v0.42 and Clang 22.1.8. Native title linking
  and inference have not been implemented or measured.

## Useful files

- [README.md](README.md): host build, trace format, measurement limits and SDK setup.
- [CURRENT_STATE.md](CURRENT_STATE.md): initial implementation and validation.
- [REMOTE_ACCESS.md](REMOTE_ACCESS.md): native access preparation and default ports.
- [Initial validation record](validation/host-and-cross-build-2026-11-08.json).
- [Native model bring-up validation](validation/native-model-bringup-2026-11-08.json).
- [Current IQ2_XS transfer validation](validation/native-iq2xs-download-2026-11-08.json).
- [Strata reader/discovery implementation](src/model_check.cpp) and
  [eight reader checks](tests/test_model_check.py).
- [Feasibility investigation](../docs/background/PS5_NATIVE_STRATA_FEASIBILITY_2026-11-08.md).
- SDK cache: `build-deps/ps5-payload-sdk`; SDK archive SHA-256
  `8cfbc7cd5811e719eb4f0c47eea668d3dc7b40bc8ab11c4a5031d40c23ec02da`.

## Current implementation plan

1. Finish the newly authorized IQ2_XS download to native-readable M.2 storage.
   Verify both full SHA-256 hashes on PS5; the background relay handles this.
2. Port model reading. **Component passed:** the unchanged Strata GGUF reader
   runs on a synthetic IQ3_S file; real-model admission is still pending.
3. Build the native title/lifecycle and GPU backend for `qwen4exp`. A loader
   payload has no direct-memory pool and is not the title's compute context.
4. Load the selected real IQ2_XS model and generate a short greedy continuation
   as a functional check. No speed claim from a synthetic fixture.
5. Only after functional generation, measure actual inference and then consider
   two-SSD placement. Speed checks use 2K–32K inputs and at least 1,000 actual
   generated tokens. Do not prefill 128K. A short bring-up check is not a benchmark.

## Current transfer: IQ2_XS on native M.2

- Source lock: [models/iq2-xs.json](models/iq2-xs.json). Metadata was fetched
  afresh from Hugging Face and matched the pinned revision, sizes and LFS hashes.
  Two GGUF shards total **68,026,093,024 bytes / 63.35 GiB**. No API token is used.
- Destination: `/mnt/ext1/strata-native/models/qwen38-iq2-xs`. This is native
  filesystem storage, not the inaccessible old Linux `/data/models` path.
- Native space probe reported 931.48 GiB available on M.2 before this download.
  Receiver admission checks remaining bytes plus 4 GiB headroom. It writes only
  the two fixed model names, their `.part` files and status in that directory.
- Direct `libSceHttp2` initialized but `sceHttp2SendRequest` failed with
  `0x8095f00c`. This matches PS5LM's documented payload limitation. No certificate
  checks or system settings were disabled. The workstation relays ordinary
  verified HTTPS into the native file receiver instead, with no local model copy.
- Receiver: native payload PID **102**, TCP **9023**, only this workstation's
  current IP (`<pc-ip>`) plus a random per-run transfer key. This is not an
  inference API or a general shell/FTP server. It expires after eight hours;
  the relay asks it to stop after both shards are verified. Keep its private
  `transfer.json`/`transfer_config.h` in the ignored build directory.
- Native receiver ELF is retained in
  `results/native-iq2xs-receiver-2026-11-08-run3/`, SHA
  `72ff199c65cd38e98c26455cecbdea530edbc10af5f55f416d00f919e94bb2f2`.
  The first two starts failed before listening. `fstatat` gave unusable results
  in this runtime; ordinary `lstat`/`open`/`rename` fixed startup. Snapshot files
  and actual partial-file size were independently read through another payload.
- A controlled interruption after about 2 GiB tested resume on-console. The
  same `.part` was resumed from its confirmed native size. A historical
  `last_error: interrupted part retained` in the receiver snapshot can remain
  from this test; inspect phase, current file size and relay progress together.
- Persistent host relay PID **944269** (verify it is still alive before starting
  another). It is detached from the tool session and streams through a 1 MiB
  buffer. Requests cover at most 128 MiB and require exact HTTP `Content-Range`.
  The receiver only accepts writes at the current file end and fsyncs each
  completed request. Network interruptions retain bytes for resume.
- Status/log/PID: `build-iq2xs-download/download-progress.json`, `download.log`,
  `download.pid`. `confirmed_bytes` is receiver-acknowledged; intra-request
  `received_bytes` is relay progress and can run slightly ahead of disk writes.
- Full completion requires **both native SHA-256 checks**, then rename from
  `.part` to `.gguf`. Downloading bytes or seeing a final-sized `.part` is not
  completion. SHA implementation is checked against Python hashlib and the
  standard `abc` vector in the seven loopback transfer checks.
- Automatic next operation: execute
  `build-iq2xs-reader/strata-native-model-check.elf` (SHA
  `991da14ba140e42590c5675141f20e026439dc109a769be4559c8988287d7518`)
  against the actual two native GGUFs, using target quantization IQ2_XS. Evidence
  goes to `build-iq2xs-download/post-download-model-check/`. This does **not**
  implement the native title/GPU engine. The result always distinguishes
  inspection from inference (`inference_available: false`).
- Earlier IQ3_S fixture/tests remain preserved. The checker now reports both
  IQ2_XS and IQ3_S tensor counts, with an explicit selected quantization. Use
  `--target-quant IQ3_S` only when intentionally revisiting the old target.
- Latest checks passed five CTest suites in GCC Release, Clang Release and the
  ASan/UBSan build. These include nine reader cases and seven transfer cases.
  The transfer suite builds its own loopback C receiver with `cc -O2`; it is
  not an ASan-instrumented executable. Native payloads are not sanitized.
  [The validation record](validation/native-iq2xs-download-2026-11-08.json)
  preserves exact console outcomes and a point-in-time progress snapshot.
- No dual-SSD workload, partition change, Linux service restart or model deletion
  was performed to deliver this download.

### Check or resume this transfer

Read local status/log first; do not start a second relay while the recorded one
is running. A read-only native progress query does not interfere with receiving:

```sh
python3 ps5-native/tools/build_payloads.py --kind download-status \
  --transfer-config ps5-native/build-iq2xs-download/transfer_config.h
python3 ps5-native/tools/console.py --host <ps5-ip> \
  --elf ps5-native/build-payloads/strata-native-download-status.elf --timeout 15 \
  --output ps5-native/results/NEW-PROGRESS-DIRECTORY
```

If the relay has stopped and receiver 9023 still works, resume with the existing
config (same fixed files/key; do not regenerate it):

```sh
python3 -u ps5-native/tools/download_model.py run \
  --config ps5-native/build-iq2xs-download/transfer.json \
  --after-check-elf ps5-native/build-iq2xs-reader/strata-native-model-check.elf
```

If the console restarted or the receiver expired, first verify the old receiver
is gone, then rebuild/start the **same** receiver/config via elfldr and resume.
Never remove an existing `.part` to resume. The new user instruction explicitly
authorizes this fresh IQ2_XS download, superseding the old no-redownload note
below. It does not authorize changing the preserved Linux disk layout.

## Previous phase: IQ3_S location and native reader bring-up

### Model location and the storage blocker

The historical Linux configuration in
`ps5/results/q38-iq3s-tune6-20261107/ahead2-workers2-config.json` names:

- `/data/models/qwen38-iq3-s/contiguous-pack`
- `/data/models/qwen38-iq3-s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
- `/data/models/qwen38-iq3-s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf`
- `/data/models/qwen38-iq3-s/pack/tokenizer`

The download record says the shards are 54,817,524,224 and 28,800,138,432 bytes:
83,617,662,656 bytes combined (about 77.9 GiB). These are historical Linux
records, **not fresh native file verification**. The normal serving configuration
also has a DFlash2 drafter and other assets; start native inference without
speculation before porting those optional paths.

Native `/data` is internal `/user/data`, not that Linux path. Additional native
probes found `/mnt/ext1/user` contains only `bgft` (`task` and `trash`);
`/mnt/ext1/user/data`, `/mnt/ext1/data`, `/data/models`, `/data/strata` do not
exist. The mount identifies itself as BFS, not an established ext4 reader.

`native-model-discovery-2026-11-08-run1` walked nine directories and ten entries,
without truncation/errors, and found **no GGUF, experts.bin or dense.bin**.
Discovery is capped at 256 directories, 4,096 entries, depth eight and a checked
three-second clock budget. It skips symlinks and other filesystems. The final
code also excludes our own `/mnt/ext1/strata-native` diagnostic fixtures.
See the later run listed in the validation record for the final discovery code.

Storage device discovery lists `nvme1`, `nvme1ns1`, `ssd1`, `ssd1.user`,
`ssd1.system`. One read-only raw-device probe stalled before printing an open
outcome for `/dev/nvme1ns1`; transport timed out after 15 seconds. It did not
produce a complete JSON result. Remote termination is **unconfirmed**. Do not
repeat the raw NVMe open or infer a partition layout from that attempt.

A revised probe uses `O_RDONLY | O_NONBLOCK` on PS5's logical M.2 volumes only.
`/dev/ssd1.user`, `/dev/ssd1.system` and `/dev/ssd1` all returned **EACCES (13)**.
No disk bytes, GPT or ext4 superblock were read. No mount, ioctl, format,
repartition, firmware, driver, boot or privilege change was performed.
The current loader cannot provide an ext4 read path through these devices.

Raw evidence is in `results/native-model-paths-2026-11-08-run1..run3/` and
`results/native-disk-info-2026-11-08-run1..run2/`. Each retains the executed ELF.
The negative result is useful: the fact the model exists in Linux does not
establish that native PS5 OS can currently open it. Resolve model exposure
without changing the preserved disk layout; do not silently redownload 84 GB or
move/delete existing files.

### Implemented and executed Strata reader

- `src/model_check.cpp` includes the **unmodified** engine
  `strata/artifact/gguf_reader.hpp`, shard resolver and architecture guard.
- It prechecks regular GGUF v3 files and diagnostic count/size limits, requires
  every shard, checks tensor byte ranges and overlaps, inventories types and
  samples the first/last byte of each tensor. This is not a complete checksum.
- With no path, it discovers model files in native `/mnt/ext1`; it does not
  automatically select or run any candidate. With a path, it reports parsing
  and geometry. Every result says `inference_available: false` and
  `generated_tokens: 0`. `status: ok` means that stated operation succeeded.
- Host executable: `ps5-strata-model-check`. Native build kind: `model-check`.
  `--model-path` embeds the exact native path because elfldr passes no CLI args.
- The optional `--diagnostic-fixture` mode wrote one new **238-byte** file at
  `/mnt/ext1/strata-native/gguf-reader-diagnostic-v1.gguf` using exclusive create.
  It contains one synthetic 256-element/110-byte IQ3_S tensor and the architecture
  string only. It has no trained weights, tokenizer, layers or complete geometry.
  Do not rerun creation on that existing file; use explicit-path read-only mode.
- Native self-test and an independent read-only build both passed. They report
  one IQ3_S tensor, two sampled bytes, FNV `8512007b5056fc4`, and
  `geometry_error: missing qwen4exp.block_count`. `target_metadata_matches` is
  correctly false. This establishes reader/mmap/C++ behavior on a tiny file,
  not 84 GB virtual mapping, model memory admission or arithmetic.
- Latest read-only run: `results/native-strata-reader-2026-11-08-run2/`, ELF SHA
  `44f8a861e60ea3e5c8345817c9a90e6854d71a234eec133e66876ff824a41b4b`.
- The only new console data in this phase is the 238-byte M.2 diagnostic.
  No new internal-SSD files or simultaneous-drive fixtures were created.
- Eight host reader checks cover IQ3_S sampling, truncated payloads, overlapping
  tensors, missing and valid two-shard sets, count limits and shape overflow.
  GCC Release, Clang Release and ASan/UBSan passed all four CTest suites.
  No root engine file was edited by this work.
  Standalone CMake treats the root reader headers as a system dependency to avoid
  GCC Debug's formatter warning in the untouched five-digit shard helper.

### Compute port: still required

The requested model is **`qwen4exp` / Flash-Next**, using Strata's main
`strata_engine` path in `src/core`, not `src/qwen35/q36_engine.cu`. The latter is
for the different `qwen35moe` family. Use the real GGUF metadata to confirm once
the files are visible; the synthetic test does not verify the downloaded model.

Static source findings, not native full-engine execution:

- Root `CMakeLists.txt` builds `strata_core`, `strata_engine`, GPU kernels and
  `strata` inside the CUDA/HIP backend block. CPU expert kernels do not constitute
  a CPU-only model engine. Copying the Linux executable/ROCm libraries cannot
  implement native PS5 inference.
- `src/core/session.cpp:233` creates a non-null stream and captures layer work;
  `src/core/graph.cpp` requires graph capture/instantiate/launch and events.
  `src/core/native_head.cpp`, `verify.cpp` and expert paths require host/GPU
  mapped memory; prefill `src/prefill/gemm.cu:669` creates a BLAS handle.
- Inspected ps5-hip revision `4d9480d5302fd39d30b82abdeb8ed317409a3d0e` rejects
  non-null launch streams at `src/hip_runtime.cpp:409`. Its synchronous bounded
  TinyLlama evidence does not provide Strata's stream/graph/BLAS interfaces or
  Qwen4Exp operators. No ps5-hip implementation was imported.
- PS5LM `73dd67421bcd0bab3c4518c7a8b722b672412e75` demonstrates a native title and
  Vulkan inference with its own engine. Its resident-model planner cannot admit
  this 77.9 GiB model in PS5 RAM. A Strata operator/backend and expert-streaming
  port is needed. Running PS5LM alone would not satisfy this task.
- Our loader process still has zero direct-memory pool bytes. A native title,
  its lifecycle/registration, direct-memory qualification and real compute
  operators remain pending. Do not force zero streams or fake successful BLAS
  calls simply to get a link. Do not run exploit/privilege-modification work.

**Acceptance remains open:** expose the real files, implement the native title
and supported compute path, qualify IQ3_S/dense/GDN/QSA/hyper-connection math,
then perform a short real generation. No native prefill/decode result exists.

Validation receipt: [native model bring-up](validation/native-model-bringup-2026-11-08.json).

## Results and outstanding work

Implementation and console outcomes will be appended below during this turn.
No PS5 performance result exists yet. The archived routing conversion includes
cache hits and must not be described as exact SSD-miss replay or tokens/s.

### Native identification: first successful console run

- Built and linked `src/native_info.c` with the public SDK. Executed it once
  through the existing ELF loader; a complete framed JSON result was received.
- Firmware: `13.590.001`, API version `0x13590001`. `kern.sdk_version` reports
  `0x13600007`; this is a different field and is not the installed firmware.
- Native uname: FreeBSD, `0.0-prototype`, amd64. Process uid 1.
- The loader payload reports **zero direct-pool bytes**. This is not a test of
  the title's pool; GPU/application admission still needs a native title.
- Native `/data` is mounted from `/user/data`. Directory names include
  `shadowmount`, `etaHEN` and `homebrew`. Names alone do not establish active
  versions. `/data/homebrew` contains `PPSA99000`.
- `/mnt` contains directory names `original_m2`, `ext0`, `ext1` and USB paths.
  Directory presence does not establish mounted/readable model storage.
- Initial mount output captured only the first 128 of 1,079 mount entries,
  mostly sandbox mounts. A filtered follow-up is being prepared.
- Raw evidence: `results/native-info-2026-11-08-run1/` (local, ignored).
  Payload SHA-256: `e94946953661809748da6afcdc85e89709db09045a13cada9dbcc1939efe4356`.
- New tools: `tools/build_payloads.py` links our probe; `tools/console.py` sends
  one explicit ELF, imposes local receive/output limits and saves raw results.
  `tests/test_console.py` passed seven loopback transport checks.

### Filtered mount identification and native runtime replay

- Follow-up evidence: `results/native-info-2026-11-08-run2/`. Native mounts
  report `/user` from `ssd0.user`, `/data` as `/user/data`, and `/mnt/ext1`
  from `/dev/ssd1.user` with filesystem type `bfs`. `/mnt/original_m2` is a
  nullfs alias of `/mnt/ext1`. Both paths were readable.
- This differs from the older Linux ext4 storage note. We did not format,
  mount, repartition or change boot settings. Do not infer that the existing
  Linux partition layout has been verified from these native mount labels.
- `src/native_replay.cpp` links the existing replay library into a native
  payload. It creates only fresh fixtures under `/data/strata-native` and
  `/mnt/ext1/strata-native`, refuses existing fixture directories/files and
  rejects symlink app roots. Each file is exactly 4 MiB.
- Executed payload SHA-256:
  `9896fa4eb8f2836cff27eaaa5d9c6f94c2d9f26cc3d58f473714cedf2afd71c3`.
- Evidence: `results/native-replay-2026-11-08-run1/`. All cases passed:
  buffered single0, buffered single1, buffered balanced, buffered hash, and
  requested-direct balanced. Every case verified 64 requests / 4,194,304
  logical bytes. Requests deliberately include unaligned offsets.
- Concurrent cases observed two overlapping reader sources. Direct balanced
  returned 4,325,376 read bytes including alignment padding. The byte checks
  passed on both sources. This verifies native POSIX reads, alignment handling,
  C++ threads/condition variables, error-capable execution and the library path.
- The data is newly written, small and cache state is uncontrolled. No result
  establishes sustained media bandwidth, additive SSD bandwidth, GPU overlap,
  prefill or tokens/s. Verification work is inside the replay timings.
- Retained console files, total 8 MiB:
  - `/data/strata-native/fixture-v1-87/source.bin`
  - `/mnt/ext1/strata-native/fixture-v1-87/source.bin`
- No general-purpose FTP/shell daemon was needed or installed. Our bounded
  payload transport receives results over the existing ELF-loader connection.

### Final evidence and repeatability check

- Relinking unchanged payload source produced a different ELF hash. No binary
  byte-reproducibility claim is made. The transport now preserves the exact ELF
  in each new result directory before sending it.
- Repeated the same bounded correctness workload once with the final linked
  artifact, solely to retain the executed binary. All five cases again passed;
  no timing-based speed conclusion is drawn from the repeat.
- Final replay evidence: `results/native-replay-2026-11-08-run2/`, including
  `payload.elf` with SHA-256
  `79b2e083299eb4f4e3a1751d33351c1da21548241e549968c06c4f21a0ee2fba`.
- Additional retained files:
  `/data/strata-native/fixture-v1-88/source.bin` and
  `/mnt/ext1/strata-native/fixture-v1-88/source.bin`.
  Total retained fixture data across both runs is **16 MiB**, not model data.
- Native console summary and current code hashes are retained in
  [the console validation record](validation/native-console-2026-11-08.json).
- Final host validation covers three CTest suites: core, 12 CLI checks, and
  seven loopback-only transport checks, with GCC, Clang, ASan/UBSan and TSan.
- Full native title, GPU backend, model loading and inference remain pending.
  No speed target was achieved or claimed by these storage correctness checks.

## Commands for the next agent

From the repository root:

```sh
cmake -S ps5-native -B ps5-native/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build ps5-native/build -j 4
ctest --test-dir ps5-native/build --output-on-failure

python3 ps5-native/tools/build_payloads.py --kind info
python3 ps5-native/tools/console.py --host <ps5-ip> \
  --elf ps5-native/build-payloads/strata-native-info.elf --timeout 15 \
  --output ps5-native/results/NEW-UNUSED-INFO-DIRECTORY --summary

python3 ps5-native/tools/build_payloads.py --kind model-check \
  --target-quant IQ3_S \
  --model-path /mnt/ext1/strata-native/gguf-reader-diagnostic-v1.gguf
python3 ps5-native/tools/console.py --host <ps5-ip> \
  --elf ps5-native/build-payloads/strata-native-model-check.elf --timeout 15 \
  --output ps5-native/results/NEW-UNUSED-READER-DIRECTORY --summary
```

Result directories must be new. `run.json`, `stdout.bin` and `stdout.txt` preserve
the complete result; newer runs also retain the exact `payload.elf`.
`--summary` only limits terminal output. A host timeout does
not mean the remote process was terminated. The native replay makes fresh 8 MiB
fixtures on each successful invocation; inspect retained paths instead of
repeating it to obtain a supposed SSD speedup. Do not use TCP acceptance alone
as proof that a payload executed: require our complete framed JSON and checks.

## Next engineering milestone

1. Finish the active IQ2_XS download and native whole-file hash checks. Existing
   Linux model access remains unresolved but is not required for this new copy.
2. **Cross-build/staging done:** the minimal native title has local ID
   `PPSA99584`. Resolve registration through the existing homebrew environment
   and then qualify title memory/imports. Do not overwrite `PPSA99000` or restart
   the model receiver. Directory presence does not establish active versions.
3. Implement a native compute path for the main `qwen4exp` engine and qualify
   real IQ2_XS/dense/GDN/QSA/hyper-connection operators. The GGUF reader is one
   working component; GPU execution and speculative generation are not ported.
4. Generate a short real continuation before any speed target or SSD experiment.
   Then use 2K–32K input and at least 1,000 output tokens for speed measurements.
   Full 128K memory admission is later work; do not prefill 128K for tests.
5. Two-SSD placement and exact SSD-miss replay stay deferred until inference works.


## 8 November 2026: native title build/staging and real IQ2_XS CPU arithmetic

### What was implemented

- `tools/setup_title_tools.py` prepares a **separate** public native-title SDK,
  host converter and reproducible clean-room libc. PS5_Vulkan is pinned to
  `f410e67a0241b3e8edcdbcd2a9b285dfc4a412ed`, SDK fork to
  `b83202be73e930050e00de0f1b4d9ec46c0391bf`, matching PS5LM's native CI.
  Sources/licenses stay in `build-deps/title-src`; the active download's SDK
  was not replaced. No GPU driver, elevation helper or proprietary runtime was
  imported. Runtime hash matched upstream's independently rebuilt artifact.
- `src/runtime.c` and `include/ps5_native/runtime.h`: finite 2 MiB direct-memory
  admission with error-capable allocation/map/unmap/release. If unmap fails,
  physical memory is retained rather than released while possibly mapped.
  Ten host success/failure cases verify the cleanup contract.
- `src/title_main.c`: native title with upstream startup, memory query/check,
  bounded read-only model-header inspection, build-specific outbound callback
  to workstation TCP 9024 and file report under `/download0`. It owns no display,
  executes no shader and requests `sceSystemServiceLoadExec("exit")` after the
  report. Neither a callback nor a launch return alone proves shell teardown.
- `tools/build_title.py`: compile, native conversion, development container,
  companion runtime, metadata/licenses, static checks and hashes. Title ID is
  **PPSA99584**, a local development ID, not an official allocation.
- `src/title_install.c`, `tools/build_title_deploy.py`: exact embedded title
  files, exclusive creation and full on-console SHA-256 readback. Existing
  directories, including prior Strata builds, are refused. Four host filesystem
  checks passed, including existing-file/symlink preservation and bad hashes.
  No general FTP/shell/file deployment service was installed.
- `src/title_launch.c`, `src/title_status.c`, `tools/run_title.py`: one fixed
  launch request, bounded build-matched callback collection, and read-only
  own-title/selected-loader-log visibility. They do not register titles or
  change the homebrew loader. `run_title.py` now retains launch return details.

### Exact title console outcome

- Built/staged **v2**, build ID `10578c886ee4b2abb4844682`, path
  `/data/homebrew/PPSA99584`. Native installer verified all seven files.
  Eboot SHA `2e189662f00bb3e8061268350fde608e5cbacdf9cbe6864f1eeedfa88d8e5e5e`.
  Installer payload SHA
  `76b10b82123f312ce9728952e6b22eaee9d7b33c413e3f25702a39d522171af2`.
  Evidence: `results/native-title-install-2026-11-08-run1/`.
- One launch was attempted. User service initialized and supplied a foreground
  user; launch returned **0x80940031**. No title callback. Its precise meaning
  was not established from an authoritative error table. Own-title status
  showed the staged files, but `/system_ex/app/PPSA99584` was absent.
  Evidence: `results/native-title-launch-2026-11-08-run1/` and
  `results/native-title-status-2026-11-08-run{1,2}/`.
- Selected ShadowMount log rows describe an **older** v1.6test8-fix1 / FW9.60
  session followed by a shutdown. These rows do not identify a currently active
  loader. Current firmware remains the separately measured 13.590.001.
  Do not infer that a service is active or absent from this old log alone.
  An optional question about the current title launcher was sent to the user.
- **No title execution, memory budget, GPU mapping or shell exit is confirmed.**
  Registration through the existing homebrew environment is the immediate
  native-title dependency. Do not install/reload system support or restart the
  console while the download is active. Do not manipulate app databases or
  overwrite PPSA99000. Do not replay launch requests until state changes.
- The latest **v3** title (`build-title-v3`) has also passed raw/container static
  checks. It adds MSG_NOSIGNAL on the callback socket. Its installer uses standard
  readable modes (directories 0755, files 0644), unlike staged v2's 0700/0600.
  **v3 is local only**; it has not replaced v2. Source hashes in v2 receipts
  intentionally identify the older executed installer. A future update needs
  an explicit owned-title update path; the create-only installer will refuse
  v2's existing directory. Do not delete it to bypass the refusal.

### Real Strata CPU arithmetic executed on PS5

- `tools/build_cpu_check.py` snapshots the unchanged main engine AVX2 kernel,
  its include/inl dependencies and original ggml codebooks into each build.
  It cross-compiles only the real IQ2_XS rows and gate/up entry paths needed by
  this test; unused functions are removed at link. No fake CPU feature probe,
  AVX-512 or AVX-VNNI fallback was added. Baseline entry checks CPU and OS
  AVX2/FMA/F16C state before calling the AVX2 code.
- `src/cpu_iq2_check.cpp` independently decodes synthetic IQ2_XS weights and
  calculates scalar double-precision dots and fused gate/up expectations.
  It covers width 256/512/2560, token windows 1/4/8, thirteen rows, finite
  signed FP16 scales including zero blocks, and signed Q8_K activations.
- Host and **native PS5** runs passed **18 cases / 1,014 comparisons**, zero
  failures. Worst scaled error `2.6210223e-7`, tolerance `1e-5`.
- Executed native payload SHA
  `a38388a94a9480baaae972290bafb7a171a2c8e64ff8b82b23a9ff23f4e7f19e`.
  Evidence: `results/native-cpu-iq2-2026-11-08-run1/`, exact retained ELF.
  Working build: `build-cpu-iq2-native-v3`; host: `build-cpu-iq2-host-v3`.
- This is an arithmetic component port with synthetic data. It is **not** a
  complete CPU model engine, trained-model execution, GPU execution, prefill,
  generation or a speed measurement. The full target is main `qwen4exp`, not
  `qwen35moe`. GPU IQ2_XS, dense projections, GDN/QSA, hyper connections, MoE,
  streams/events/graphs, BLAS prefill and native file-tier integration remain.

### Verification and continuation

- Seven CTest suites passed in GCC Release, Clang Release and ASan/UBSan builds.
  New runtime C code is instrumented in the sanitizer configuration. The Python
  installer/transfer tests compile separate C subprocesses without sanitizers.
  No new TSan claim. Native code is not sanitizer-instrumented.
- Static storage library cross-build with explicit native C and C++ compilers
  passed in `build-ps5-runtime`. Python tools syntax-check successfully.
- Detailed hashes/results: `validation/native-title-and-cpu-2026-11-08.json`.
- All changes remain under `ps5-native/`. No commit was requested this turn;
  directory is still untracked. Other agent's root/Linux work was preserved.
- Do not stop the detached IQ2_XS download. Its worker still handles complete
  shard SHA-256, final names and automatic model check after download.
- Next: resolve existing title registration, qualify title memory/start/exit,
  then port actual GPU operator execution and connect file-tier streaming.
  First real model continuation precedes all speed claims. Later benchmarks
  use 2K–32K inputs and at least 1,000 actual generated tokens; no 128K prefill.

Useful build-only commands (outputs must be new):

```sh
python3 ps5-native/tools/setup_title_tools.py
python3 ps5-native/tools/build_title.py --callback-ip <pc-ip> \
  --output ps5-native/build-title-NEW
python3 ps5-native/tools/build_title_deploy.py \
  --title-build ps5-native/build-title-NEW
python3 ps5-native/tools/build_cpu_check.py --output ps5-native/build-cpu-native-NEW
```

Only after the **exact staged v2** is registered, collect a single finite run:

```sh
python3 ps5-native/tools/run_title.py --host <ps5-ip> \
  --title-build ps5-native/build-title-v2 \
  --launcher ps5-native/build-title-v2/deploy-v2/launch.elf \
  --output ps5-native/results/NEW-TITLE-RUN
```

Transfer snapshot at 2026-11-08T12:59:43.191552+00:00: worker 944269 alive; 13483237504 bytes acknowledged, 0 complete shards verified. This is a snapshot, not a completion claim.


## 8 November 2026: Vulkan operators, expert streaming and linked native RADV title

User direction: continue the remaining native implementation while IQ2_XS is
being delivered. All edits stayed under `ps5-native/`; no commit was requested.
Other agent's root/Linux modifications were preserved. Single M.2 inference
remains the first target. No simultaneous-drive experiment was added.

### Implemented

- `shaders/quant_rows.comp`: IQ2_XS (17), IQ4_NL (20), FP16 (1), BF16 (30) and
  FP32 (0) row products, including unaligned byte offsets/row strides.
- `shaders/elementwise.comp`: SiLU(gate)*up, weighted MoE combine, residual add.
- `shaders/rms_norm.comp`: weighted RMS norm with positive finite epsilon.
- `src/vulkan_compute.cpp`, `include/ps5_native/vulkan_compute.hpp`: resolver-only
  Vulkan 1.1 device/queue setup, persistent pipelines/descriptors/command buffer,
  mapped storage buffers with noncoherent flush/invalidate, bounds/alias checks
  and synchronous fence completion. The shader-write barrier also grants
  visibility to later shader reads. No subgroup-width/int64/8-bit-storage need.
- `tools/compile_shaders.py`: compile and validate SPIR-V, embed it, record hashes.
  `PS5_NATIVE_VULKAN_OPERATORS=ON` is opt-in; the default build needs no Vulkan.
- `src/expert_layout.cpp`: role spans from the unchanged Strata `GgufModel` and
  `read_geometry`; gate/up/down may live in different shards and have different
  quant types. Shape, payload and integer limits are checked. The helper derives
  expert geometry; it is not a complete model/executor admission check.
- `src/expert_stream.cpp`, `include/ps5_native/expert_stream.hpp`: persistent pread
  workers, bounded slots, nonblocking admission/backpressure and move-only leases.
  A slot is not recycled until its lease is released, even after the reader owner
  is destroyed. Queued reads are canceled on shutdown; active reads finish and
  workers join. Failures propagate through futures and free the slot for reuse.
  External mapped buffers require shared ownership and nonoverlapping ranges.
  Buffered reads only; the optional direct-I/O expansion from replay is separate.
- `src/expert_compute.cpp`, `include/ps5_native/expert_compute.hpp`: file reads
  directly into mapped GPU staging, then gate/up -> SiLU -> down; persistent
  scratch buffers. One expert's arithmetic, not a full MoE/transformer executor.
- `tools/setup_vulkan_headers.py`: pinned Khronos headers, revision
  `577baa05033cf1d9236b3d078ca4b3269ed87a2b` (`vulkan-sdk-1.3.280.0`).
- `tools/setup_radv.py`: reproducible public native RADV build with isolated
  Python packages, pinned Mesa and the existing pinned title SDK. It retains
  Ninja in PATH; the first isolated Meson invocation had failed to find it.
- Native CMake try-compile now derives compiler wrappers from its propagated
  SDK root when explicit compiler environment overrides are absent. The first
  old-cache reconfigure lacked PS5_NATIVE_CXX; new native builds pass.
- `build_title.py --gpu-check`, `tools/link_gpu_title.sh`: native RADV-linked finite
  operator check after memory admission; nested GPU JSON returns on the existing
  bounded title report channel. `run_title.py` treats GPU-check failure as failure
  for this opt-in build. No model inference is claimed by the title.
- GPU-title installer is about 26.5 MB. `console.py --max-payload-mib 32` explicitly
  admits large embedded installers; default remains 16 MiB. Host loopback verified
  default refusal plus explicit admission. Large-payload support in the PS5 ELF
  loader is untested. Do not send the create-only installer over an existing title.

### Measured validation

- Workstation Intel(R) Arc(tm) Graphics (MTL), Mesa 26.2.3: 14 standalone operator
  cases, 3,433 scalar comparisons, zero failures, worst scaled error 7.0886643e-7
  (tolerance 2e-5). Original ggml codebooks with independent scalar calculations.
- Split synthetic GGUF -> expert plan -> pread directly to mapped GPU stage ->
  gate/up -> SiLU -> down: 12 cases, 42,240 comparisons. H/FF 2560/640 and 256/32,
  three experts each, token windows 1/4, IQ2_XS gate/up and IQ4_NL down. Worst
  scaled error 8.4957363e-9, tolerance 2e-5. Prefetch can use the other slot while
  a compute lease is held. These tests do not measure I/O/GPU overlap throughput.
- Ten CTest suites passed in GCC Release and Clang ASan/UBSan. Default no-Vulkan
  build passed all eight suites. Runtime/storage/operator C++ is instrumented;
  separate installer/transfer C subprocesses and native code are not. No new TSan.
- Native libraries cross-built with payload SDK v0.42, and again with the pinned
  title SDK for the GPU title. Native shader compilation/spirv-val passed.
- **Native PS5 expert-stream check passed**, five lifecycle groups: cross-shard
  reconstruction, held leases/lifetime, error recovery, gated worker overlap,
  shutdown cancellation, mapped/external owner handling and real M.2 short read.
  Offsets above 4 GiB and overlapping worker cases use a synthetic ReadSource;
  the actual M.2 fixture is tiny, not a model or sustained storage benchmark.
  Evidence: `results/native-expert-stream-2026-11-08-run1/`.
  ELF SHA-256 `5bb64206a4ab19749d827aa900273454e9cf46b1b69adbc5872f121fb77b0dde`.
  Retained native fixture `/mnt/ext1/strata-native/expert-stream-check-b6Xem9`:
  initially 4,096 bytes, intentionally truncated to 16 bytes by the short-read test.
- Native RADV release driver **built successfully**. Mesa revision
  `1ba9874f478657ccf6da72ce55f0260164cc0bd0`; title SDK revision
  `b83202be73e930050e00de0f1b4d9ec46c0391bf`; PS5_Vulkan revision
  `f410e67a0241b3e8edcdbcd2a9b285dfc4a412ed`.
  Archive SHA-256 `f0010e15662509c5735968e543fbe70a66a52af2eb70cb584031a39c9f1b4f27`.
  Archive `build-deps/title-src/PS5_Vulkan/.deps/native/radv-release/lib/libvulkan_radeon.ps5.a`.
  Host mesa_clc/vtn_bindgen2 were built from the same source. This establishes
  compilation/linking, not driver qualification on our native firmware 13.590.001.
- Local GPU-check title `build-title-gpu-v2`: valid signed plaintext SELF and
  zero static ELF errors. Default admission title `build-title-admission-v4`
  also passed static inspection. Neither was installed or executed.
- Read-only console status run4 still found `/system_ex/app/PPSA99584` absent.
  Evidence: `results/native-title-status-2026-11-08-run4/`. No repeat launch.
  Previously installed **v2 admission title stays untouched**. Its earlier launch
  returned 0x80940031; registration, title execution, memory budget and shell
  teardown remain unconfirmed. Old ShadowMount log is not proof of active loader.

### Latest local build identities

- GPU title build ID `12e426b7b7ef4f358ada14d8`; eboot.bin SHA-256 `c69dd3889ca2f3dfe9c4609e01fea526126015f32fac1b06f29e50bb2bffa5a1`.
- Installer `26473112` bytes; SHA-256 `b81cf1d70eb93dfcc3233e678671b6707f943f09961c4a691fda49be1f66b2f2`.

- This title uses the same PPSA99584 identity as the staged v2. The create-only
  installer will refuse that existing directory. No overwrite/update was attempted.
- Exact build receipts, sources/hashes, passed checks, resolved setup failures and
  unrun work: `validation/native-vulkan-stream-2026-11-08.json`.
  Logs and report snapshots: `results/native-vulkan-stream-2026-11-08/`.

### Reproduction and continuation

Existing successful build directories may be inspected/rebuilt. `build_title.py`
and `build_title_deploy.py` require new output directories for fresh builds.

```sh
python3 ps5-native/tools/setup_vulkan_headers.py
cmake -S ps5-native -B ps5-native/build-operators-NEW -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPS5_NATIVE_VULKAN_OPERATORS=ON \
  -DVulkan_INCLUDE_DIR="$PWD/ps5-native/build-deps/Vulkan-Headers/include"
cmake --build ps5-native/build-operators-NEW -j 4
ctest --test-dir ps5-native/build-operators-NEW --output-on-failure

# Build only: exact public driver and a finite title. No console action.
python3 ps5-native/tools/setup_radv.py
python3 ps5-native/tools/build_title.py --callback-ip <pc-ip> \
  --gpu-check --output ps5-native/build-title-gpu-NEW
python3 ps5-native/tools/build_title_deploy.py \
  --title-build ps5-native/build-title-gpu-NEW

# Already cross-built native archive can link a new small reader diagnostic.
PS5_PAYLOAD_SDK="$PWD/ps5-native/build-deps/ps5-payload-sdk" \
  python3 ps5-native/tools/build_payloads.py --kind expert-stream \
  --library-build ps5-native/build-operators-native \
  --output ps5-native/build-stream-native-NEW
# Running it creates a fresh tiny fixture in our M.2 directory.
python3 ps5-native/tools/console.py --host <ps5-ip> \
  --elf ps5-native/build-stream-native-NEW/strata-native-expert-stream.elf \
  --timeout 25 --output ps5-native/results/NEW-READER-RUN --summary
```

1. Preserve the detached download (worker 944269, native receiver PID 102 on TCP
   9023). Check its progress file. Full SHA-256 and native GGUF inspection still
   run automatically after both shards are complete; do not admit `.part` files.
2. Resolve registration using the console's actual existing homebrew launcher.
   Need a supported way to register/launch our title, without changing another app,
   app databases, boot/firmware or the active transfer. Do not retry failed launches
   until this changes. An earlier question about the active launcher is unanswered.
3. First qualify the installed v2 admission title: memory mapping/allocation, its
   exact callback identity, then title teardown. Before replacing it, implement a
   verified owned-title update/rollback path or choose and check a fresh app identity.
   Do not delete the staged title to bypass the create-only installer.
4. Then run the native GPU-check title and retain real console results. It uses
   native RADV, not the workstation Vulkan loader. Static build success and Intel
   arithmetic results are not PS5 GPU execution or firmware compatibility proof.
5. Once model delivery and GPU execution work, connect complete GGUF admission to
   real expert reads. Remaining full executor: resident dense tensors/projections,
   GDN/QSA and their state, hyper connections, router/top-k, full MoE scheduling,
   KV/state memory planning, tokenizer, sampling and generation. `ExpertCompute`
   covers one routed expert only. Shared experts and complete layer execution remain.
6. Add asynchronous/batched submission, optimized multi-token matrix work and then
   speculation/MTP only after correct real generation. Benchmark 2K–32K input and
   at least **1,000 actual generated tokens**, never a 128K prefill in these tests.

This pass generated zero model output tokens and measured no decode/prefill rate.
There is no new native 20/30 tokens/s or 250/350 tokens/s result.

Transfer snapshot at 2026-11-08T13:48:46.030424+00:00: worker 944269 alive; 26233921664 bytes acknowledged, 0 complete shards verified. Not a completion claim.

### IQ2_XS download completion (2026-11-08T16:54:20.357059+00:00)

Both pinned GGUF shards have been SHA-256 verified on native M.2.
Destination: `/mnt/ext1/strata-native/models/qwen38-iq2-xs`. Receiver was asked to stop.
Native reader result: `error`.
Progress/verification receipt: `<repo>/native/build-iq2xs-download/download-progress.json`.
This is model delivery, not native GPU inference or a tokens/s measurement.

## 8 November 2026: download verified, bounded real reader and mixed expert formats

This entry supersedes the earlier paragraphs saying the transfer is running,
the staged title is still admission v2, or an owned-title updater is missing.
All changes stayed under `ps5-native/`. No commit was requested.

### Download and real model inspection

- At 2026-11-08T16:54:20Z the detached worker completed the transfer. Both shards
  passed full SHA-256 **on the PS5**, total 68,026,093,024 bytes. Destination:
  `/mnt/ext1/strata-native/models/qwen38-iq2-xs`.
- Shard 1: 39,225,954,592 bytes;
  `92cee27ae5bbadcd732416a0f7a7f0acc092399dbbe8f5a5efa707c2ec0a49d7`.
- Shard 2: 28,800,138,432 bytes;
  `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`.
- Host worker PID 944269 exited; native receiver PID 102 is absent from the
  post-download process listing. Do not restart either or download again.
- The automatic inspection failed: `mmap failed`. Its original evidence remains
  in `build-iq2xs-download/post-download-model-check/`.
- Implemented `tools/snapshot_gguf.py`, an exact-anchor local override of the
  existing reader. Default construction retains whole-file mapping. Explicit
  bounded construction maps at most the requested header view; parsing cannot
  read past that view; tensor access beyond it is refused; `read_tensor_bytes`
  validates spans and uses EINTR/short-read-aware bounded POSIX `pread` calls.
  The local cursor also rejects overflowing string lengths. Root engine sources
  are untouched; source, override and recipe hashes are retained in receipts.
- Native model-check builds now select 16 MiB per shard. Native run3 successfully
  checked split metadata, qwen4exp architecture and compiled geometry, all 1,224
  tensor spans and overlap checks, and 2,448 sampled bytes. Sample FNV-1a-64:
  `43ddff24c6084c97`. It does not rehash entire shards or admit a full executor.
- Reader evidence: `results/native-model-bounded-2026-11-08-run3/`; build
  `build-model-bounded-v3`; ELF SHA
  `e017df576dd7516fc031355385e6bfe3f021de96207a58d2f72193048edbc4a2`.
- The live progress receipt now records `model_inspection.status: ok` and retains
  the first failure as `initial_model_inspection`. The original completion receipt
  was copied before this update to
  `results/native-model-mixed-2026-11-08/download-completion-original.json`.
  The old DNS retry text is historical; download status is complete.

### Actual formats: do not infer them from the IQ2_XS filename

The SHA-verified IQ2_XS pack contains **zero literal type-17 tensors**. Its
routed-expert projections across 48 layers are:

| Projection | IQ2_XXS (16) | IQ2_S (22) | IQ1_M (29) | Q2_0 (42) |
| --- | ---: | ---: | ---: | ---: |
| gate | 11 | 34 | 3 | 0 |
| up | 11 | 34 | 3 | 0 |
| down | 0 | 0 | 0 | 48 |

Overall tensor inventory: BF16 484, F16 1, F32 292, IQ1_M 6, IQ2_S 68,
IQ2_XXS 22, IQ3_S 44, IQ4_NL 37, IQ4_XS 181, Q2_0 53, Q6_K 29, Q8_0 7.
The first inventory printed IQ1_M as `?`; the current diagnostic names type 29.
Early bounded runs also tied `target_metadata_matches` to literal type-17
presence. Run3 separates architecture/geometry from `literal_target_format_present`
so that a valid mixed pack is not reported as a metadata mismatch.

### Real-weight CPU checks and Vulkan implementation

- Extended `build_cpu_check.py --model-shard /complete/file.gguf`; `.part` paths
  are refused. It snapshots unchanged Strata AVX2 kernels and the bounded reader.
  The output is one JSON object with nested synthetic/real results. An incomplete
  earlier patch printed two JSON objects in one frame; fixed before any run.
- Native **real gate/up** check: one tensor per actual IQ2_XXS/IQ2_S/IQ1_M type,
  13 rows from first and last expert, windows 1/4/8, deterministic Q8_K inputs.
  Eighteen cases / 1,014 scalar comparisons, zero failures, worst scaled error
  `9.7497832e-8`, tolerance `1e-5`. Synthetic IQ2_XS: 18 cases / 1,014 comparisons,
  worst `2.6210223e-7`. Actual down/full-expert/inference CPU behavior is untested.
- Native CPU build `build-cpu-real-v2`; ELF SHA
  `f211c19beb508ef0690db9b1d2934a7ef2dfd4d659e9770f320f08827e378f45`;
  evidence `results/native-cpu-real-2026-11-08-run2/`.
- Added Vulkan IQ2_XXS, IQ2_S, IQ1_M and Q2_0 row decoding, geometry and codebook
  bounds. The persistent combined codebook preserves IQ2_XS at offset zero and
  adds the other grids. No int64/subgroup-width/8-bit-storage shader requirement.
  `ExpertCompute` now accepts every routed-expert format combination in this pack.
- Workstation Intel Arc MTL: **22 operator cases / 3,693 comparisons**, worst
  scaled error `1.90734863e-6`, tolerance `2e-5`.
- Synthetic split files -> pread into mapped GPU slots -> gate/up -> SiLU -> down:
  **30 expert cases / 157,440 comparisons**, worst `8.4957363e-9`, tolerance
  `2e-5`. Includes each pack gate/up format with Q2_0 down at H/FF=2560/640,
  windows 1/4, three experts; retains original and small fixture cases.
  This does not establish real-model GPU arithmetic or PS5 GPU throughput.
- Native CMake exports its generated reader include path, so callers and
  `expert_layers` use the same extended GgufFile/GgufModel layout. Never pass an
  original-root reader object to a library compiled against the override.

### Owned title updates and actual current console files

The earlier installer used restrictive modes. A verified updater was implemented:
`src/title_update.c`, `build_title_deploy.py --previous-title-build`, eight host
checks in `tests/test_title_update.py`. It verifies the exact old manifest,
rejects changed/extra files and symlinks and an active copy of this title,
prepares and hashes a fresh stage with explicit 0755/0644 modes, rechecks the old
files and atomically publishes with a retained backup. It restores the old title
if publication fails. No registration/database changes are performed.

The first native updater attempts safely refused before mutation: native
`fstatat` returned an unexpected failure (errno 3) on a missing path. Namespace
operations now use fixed absolute `lstat/mkdir/rename`, retaining directory-FD
and O_NOFOLLOW checks for files. Only `fstatat` was observed failing; the other
`*at` functions were not tested. Environment run1 also had service log output
inside its JSON frame; service calls moved before the frame, later runs passed.

Previous successful stages: original admission v2 -> admission v4 -> GPU v2.
Their evidence remains under `results/native-title-update-2026-11-08-run3/` and
`results/native-gpu-title-update-2026-11-08-run1/`. The admission-v4 launch still
returned `0x80940031`; user initialization/getter worked, but no title callback.

**Current deployed title** is the mixed-format GPU check:

- Local build `build-title-gpu-mixed-v2`, title PPSA99584.
- Build ID `8a53a5f5b1fb1f0919680210`.
- eboot SHA `23cb5964d2a7f51b1e5ead787c629548e676b96f07ae5d4984a891c36de16390`.
- Valid SELF and zero static ELF errors; native RADV linked from the previously
  pinned archive. Native cross-build passed. Local `build-title-gpu-mixed-v1`
  is superseded and was never deployed.
- Deployer `build-title-gpu-mixed-v2/deploy-owned/` was built from exact GPU v2.
  Update ELF 26,547,280 bytes, SHA
  `d4cbe19c3abbf2e3151d8a9571b50d8eac4e8108bf3e4ac71f25540f320420fa`.
- Console update passed: 10 previous files and 10 new files verified, published,
  previous build retained; elapsed 5.996 s. Evidence:
  `results/native-gpu-mixed-title-update-2026-11-08-run1/`.
- Retained backup `/data/homebrew/.strata-PPSA99584-12e426b7b7ef4f358ada14d8.backup`.
  Older admission backups ending `10578c886ee4b2abb4844682` and
  `504049d6655ddd23214ee15c` remain. PPSA99000 was never overwritten.
- Callback endpoint compiled into this title: workstation `<pc-ip>:9024`.

### What still prevents native inference

Read-only post-update status still finds the registered title path absent:
`results/native-title-status-post-mixed-2026-11-08/`. Fresh process metadata
in `results/native-environment-post-download-2026-11-08/` lists elfldr but no
etaHEN or ShadowMountPlus process, no running big app, and no download receiver.
Saved launcher logs date from June. The earlier ShadowMount version API refused
connection. These files do not prove a usable launcher is active now.

**The current mixed-format title has not been launched.** Do not retry it until
native-title registration works. No native GPU execution, title memory admission,
cleanup/teardown or generation rate is confirmed. A factual question about the
active launcher remains unanswered. Do not install hooks, edit app databases,
change firmware/boot, reboot, or touch the older stalled PID 92 to bypass this.

When the compatible existing title launcher is active and Strata is registered,
run the exact current finite title once:

```sh
python3 ps5-native/tools/run_title.py --host <ps5-ip> \
  --title-build ps5-native/build-title-gpu-mixed-v2 \
  --launcher ps5-native/build-title-gpu-mixed-v2/deploy-owned/launch.elf \
  --timeout 30 --output ps5-native/results/NEW-MIXED-TITLE-RUN
```

To repeat the bounded read-only model or CPU component checks, use new evidence
directories (the existing ones are immutable run records):

```sh
python3 ps5-native/tools/console.py --host <ps5-ip> \
  --elf ps5-native/build-model-bounded-v3/strata-native-model-check.elf \
  --timeout 60 --output ps5-native/results/NEW-MODEL-RUN
python3 ps5-native/tools/console.py --host <ps5-ip> \
  --elf ps5-native/build-cpu-real-v2/cpu-iq2-check.elf \
  --timeout 30 --output ps5-native/results/NEW-CPU-RUN
```

Remaining code: dense IQ3_S/IQ4_XS/Q6_K/Q8_0 Vulkan rows and residency; GDN/QSA,
hyper connections, router/top-k/full MoE scheduling, KV/state planning,
tokenizer/sampling and actual generation. Original metadata arrays retain only
64 samples, so do not use that sample as a complete tokenizer vocabulary.
Then asynchronous/batched execution, optimized prefill and MTP/speculation.
Use 2K–32K input and **1,000 actual generated tokens** for future speed tests.
No 128K prefill or simultaneous-SSD experiment in this phase.

### Validation receipts

- Thirteen host suites passed in GCC Release and Clang ASan/UBSan. Durable full
  logs: `results/native-model-mixed-2026-11-08/release-ctest.log` and
  `sanitize-ctest.log`.
- Bounded reader tests use a genuine sparse file with data beyond 5 GiB and
  check pointer-view refusal, explicit read bounds, short reads, header limits
  and overflowing string length. Split metadata mismatch is also refused.
- Separate `python3 ps5-native/tests/test_cpu_real_check.py` passed two tests:
  deterministic mixed IQ256 rows for seven formats (42 cases / 2,366 scalar
  comparisons), and failed overall status when its input is unavailable.
- No new TSan. Separate native and installer/transfer subprocesses are not
  sanitizer-instrumented. No model output tokens were generated.
- Structured record: `validation/native-model-mixed-2026-11-08.json`.

Download and these component tests are complete. Full native inference and
performance goals are still unfinished; no new PS5 decode/prefill speed is claimed.


## 8 November 2026: launch investigation, dense executor and GDN pipeline

The user asked why title registration and full generation were still unfinished.
Continued both the ordinary launch investigation and independent backend work.
The authoritative latest state, artifact identities and next steps are in
[CURRENT_STATE.md](CURRENT_STATE.md). Full inference remains a pending task.

### Launch investigation and limits

- Existing read-only environment payload confirms the console remains healthy.
- Pinned ShadowMount `src/sm_install.c` skips its ordinary TitleDir resolver on
  firmware 12+. Its own existing ShellCore bridge is its registration route.
- Pinned PS5LM `73dd67421bcd0bab3c4518c7a8b722b672412e75` uses the same ordinary
  foreground-user launch as our original helper. Read-only reference files are
  under `build-deps/ps5lm-reference-native/`.
- The PS5_Vulkan controller documents a second ordinary route. Added explicit
  `--launch-method system-service-login` to `build_title_deploy.py` and tried it
  once against `build-title-gpu-mixed-v2`. It returned `0x80940031`, valid user,
  no other app running, no callback. Receipt:
  `results/native-title-system-login-2026-11-08-run1/`.
- The launcher now observes the running app before making any request and
  refuses to displace another app. Six host service-stub tests cover method/user
  selection, missing users, failures, one-call behavior and already-running apps.
- The two AppInstUtil probes from the interrupted pass timed out during module
  load, before resolution or registration. PID 134 was printed by probe two and
  remains listed. The first probe did not print a PID. PID 133 is also listed;
  do not infer exact ownership from its generic name. Neither probe's exit is
  confirmed. No process was killed, and unrelated stalled PID 92 is untouched.
  Evidence: `results/native-app-api-2026-11-08-run{1,2}/`.
- Source now guards against those module calls on firmware 12+ or an unknown
  firmware. `build-app-api-guard-v3` cross-builds; it has not run on PS5.
- Read-only metadata identifies `PPSA99000` as ProsperoStore. It was not modified.
  Latest health evidence: `results/native-environment-dense-gdn-2026-11-08-final/`.
  No compatible launcher process is listed; old ShadowMount logs are historical.
  A concise question about the user's installed/enabled launcher is pending.

### Executable backend work

- Completed the previously untested IQ3_S, IQ4_XS, Q6_K and Q8_0 row kernels.
  The actual pack's storage types now have row coverage. This does not establish
  full model semantics or transform coverage.
- Added `DenseCompute`: bounded whole-row tiles, direct reads into mapped
  buffers, resident reuse for small tensors, arbitrary token windows up to 32,
  limits and I/O-error propagation. Odd BF16 row sizes exposed an allocation
  padding issue; the final executor admits padded buffers within its budget.
- Added `GdnCompute` and four shaders: causal convolution/SiLU; Q/K L2 and gate
  preprocessing; state recurrence with modulo head mapping; per-head output
  RMSNorm/gamma/sigmoid(z). Reset and sequence carry are implemented. The scalar
  FP64 oracle checks both final state/history and outputs, including full
  S/HK/HV=128/16/48 geometry and batched-versus-individual-token calls.
- After the native plan measured actual decay magnitudes up to 157.984985, added
  those ranges to fixtures and corrected the shader's softplus evaluation to
  retain negative tails around float rounding of 1+exp(a).
- Added `load_gdn_weights` and a dense span resolver. Constants decode their
  actual F32/F16/BF16 representation; wrong shapes, nonfinite values, positive
  decay coefficients and truncated data fail. Ten independently serialized
  GGUF fixture cases exercise constants and dense spans.
- Added `model_plan.cpp` / `build_payloads.py --kind model-plan`. The real native
  run validates 736 dense matrices (3,684,026,880 bytes), 48 expert-layer plans,
  and loads 1,482,624 GDN constants. Decoded FNV `c01d7c52b60d7baa`; all decay
  coefficients finite and nonpositive, min/max -157.984985/-0.000804733019.
  Evidence: `results/native-model-plan-2026-11-08-run1/`.

### Validation and exact staged build

Workstation Intel Arc MTL: 54 operator/pipeline cases, 3,750,777 comparisons,
worst scaled error 1.63682463e-6 at tolerance 2e-5. Fifteen suites pass in Release
and Clang ASan/UBSan; 13 pass without Vulkan. Full logs and final operator JSON:
`results/native-dense-gdn-2026-11-08/`. No new TSan or native GPU execution.

The earlier intermediate GDN title was published in
`results/native-gdn-title-update-2026-11-08-run1/`. The **latest** title is:

- Local build `build-title-dense-gdn-v2`, build ID `3c3e931d4fb46e20d1be211c`.
- eboot SHA `578b15d31c5b26131d3ec6c6f563d08d50b0357b11bc70fe7611bb480598bbed`.
- Owned updater ELF SHA
  `994d6e84a26817295da70c8d501371d6d99b282207d7e33a81882689354cf772`.
- New and previous ten-file trees verified on PS5, published in 5.308 s.
- Backup `.strata-PPSA99584-c0c3d14417ec4e65fd5d5772.backup` retained; older
  mixed/admission backups also remain. No other application was changed.
- Update evidence `results/native-dense-gdn-title-update-2026-11-08-run1/`.
- Post-update status `results/native-title-status-dense-gdn-2026-11-08-run1/`
  still finds registration path absent. Do not repeatedly launch it unchanged.
- This exact current title has not run. When registration is available:

```sh
python3 ps5-native/tools/run_title.py --host <ps5-ip> \
  --title-build ps5-native/build-title-dense-gdn-v2 \
  --launcher ps5-native/build-title-dense-gdn-v2/deploy-owned/launch.elf \
  --timeout 60 --output ps5-native/results/native-dense-gdn-title-NEW
```

Do not use an older title's launcher/receipt. Callback is <pc-ip>:9024.
Native GPU/state checks, QSA, hyper connections, routing/full MoE, tokenizer,
sampling, session budgets, model transforms and the full generation loop remain.
The metadata reader's 64 retained array samples are not a full vocabulary. Then
qualify real text and use 2K–32K prompts with 1,000 generated output tokens before
optimizing or claiming speed. No 128K test prefill. Two-SSD work is deferred.

All edits are inside `ps5-native/`. Root/Linux files and models are preserved.
Nothing was committed. Latest machine record:
`validation/native-dense-gdn-2026-11-08.json`.

## 8 November 2026 — HC, complete MoE and complete GDN sublayers

This entry supersedes the preceding title identity and executor-gap list.
**Full native generation is still unfinished.** All work remained in
`ps5-native/`; root/Linux files, model files and other apps were preserved.

Implemented:

- `HcCompute`: per-stream weighted RMSNorm, down/divide-before-SiLU/up/gated
  mean, injection and residual scatter, including the final output mixer.
  GGUF norm gamma is already `(1+w)`; it is used directly. Matrix orientation
  is unchanged. GPU projections take FP32 activations; CPU normalization uses
  FP64 sum-of-squares. No claim of bit parity with GPU reduction trees.
- `MoeCompute`: full softmax, stable probability top-k with ascending-index
  ties, selected-weight normalization with the `2^-14` clamp, routed expert
  aggregation and sigmoid-gated shared expert. Tokens are grouped by selected
  expert for one SSD read per expert/window. Bounded prefetch starts before
  shared GPU projections, supports one slot, preserves contribution rank order,
  and drains admitted work on failure. It needs exclusive use of the referenced
  `ExpertCompute` during evaluation. Routing/scalar gate/aggregation run on CPU.
- `GdnLayerCompute`: all QKV/z/alpha/beta projections, recurrent GDN operations
  and the output projection. Owns one sequence, starts reset, and requires a
  reset after execution failure because state may already have advanced.
- Checked `load_hc_weights`, `load_moe_weights`, `load_gdn_layer_weights` plans
  and bounded F32/F16/BF16 constant decoding. Model-weight fixtures cover HC
  reshape rules, no double norm fold, nonfinite gates and bad projection shapes.

Source contracts were checked against saved pinned llama.cpp
`build-deps/qwen4exp-3cf03257.cpp` and the exact model revision's card in
`build-deps/iq2xs-pinned-README.md`. The card describes standard scalar GGUF
quantization/type assignment. The native metadata scan found no keys matching
rotation/hadamard/gsq/rco/scale. This does not replace a full numerical audit.
Source URLs and SHA-256 hashes are in the validation receipt.

**Measured on workstation Intel Arc MTL, synthetic inputs/weights:**

- 79 cases / **4,890,534 comparisons**, worst scaled error `1.63682463e-6`,
  tolerance `2e-5`. No PS5 GPU result is included.
- Includes 9 HC, 11 routing/full MoE, and 5 complete GDN sublayer cases, plus
  the previous 54 row/vector/dense/GDN-core cases. Tests cover stable and
  underflow ties, one/three stream slots, deduplicated reads, failures/retry,
  state/history, reset, in-place residual write, resident/tiled weights and
  batched versus individual tokens. HC/expert arithmetic has scalar FP64
  references; complete GDN composition feeds independent CPU projections to
  the recurrent component already covered by the FP64 sequence oracle.
- All **15 suites pass in Release and Clang ASan/UBSan**. All **13 suites pass
  with Vulkan disabled**. Fifteen GGUF constant/planning fixture cases pass.
  No TSan run. Detailed logs: `results/native-hc-moe-2026-11-08/`.

**Actual native PS5 model planning passed:**

- Evidence `results/native-model-plan-hc-moe-2026-11-08-run2/`.
- Build `build-model-plan-hc-moe-v2`; ELF SHA
  `d7201143b6a04622925fd56f399f1ccb5a0c397c9e60601519e00a8a3fec472c`.
- 736 dense spans / 3,684,026,880 bytes, 48 expert plans, 36 complete GDN
  projection/constant plans, 97 HC mixers, 48 MoE plans.
- 1,482,624 GDN constants retain hash `c01d7c52b60d7baa`.
- 993,280 HC gamma values and 122,880 shared gate values loaded. Combined
  FNV-1a64 `00b22d8c3966d240`; HC gamma range `[-4.9375, 13.375]`.
- This payload only plans and reads constants. No transformer forward pass,
  native GPU dispatch, token generation or throughput measurement occurred.

**Latest staged finite diagnostic title:**

- Native path `/data/homebrew/PPSA99584`.
- Local `build-title-hc-moe-v2`, build ID `d6b029f75b9ca43bdff153de`.
- eboot SHA `a9879a018005dc2589b1a6638564ab0ee688d2aa65fd30e7a61f6ec19808eb6e`.
- Matching deployer `build-title-hc-moe-v2/deploy-owned/`.
- Updater ELF: 26,743,888 bytes, SHA
  `ee14e1b9fd437c3ed3d77e68b65d4c3752a9bea014b5500a38a43d744e655958`.
- Ten previous and ten new files PS5-side verified; publication in 6.728 s.
  Backup `.strata-PPSA99584-3c3e931d4fb46e20d1be211c.backup` retained. Older
  backups also remain; ProsperoStore `PPSA99000` was untouched.
- Evidence `results/native-hc-moe-title-update-2026-11-08-run2/`. Initial local
  invocation was rejected by the default payload-size limit before sending;
  successful retry used `--max-payload-mib 64`. The local rejection is recorded
  in `results/native-hc-moe-title-update-2026-11-08-run1/failure.json`.
- Post-update `results/native-title-status-hc-moe-2026-11-08-run1/` confirms
  `/system_ex/app/PPSA99584` is still absent. This exact title has not executed.

The fresh environment check in
`results/native-environment-hc-moe-2026-11-08-run1/` found no running big app,
etaHEN or ShadowMountPlus. Payloads 92, 133 and 134 are still listed; they were
not touched. Historical ShadowMount logs still describe an older session.
Firmware remains 13.590.001. No ordinary AppInstUtil probe or unchanged launch
request was repeated. Prior launch code remains `0x80940031`; its original
evidence is preserved in the preceding entries. The compatible-launcher answer
is still pending; do not repeatedly ask the same question.

When registration/launcher readiness actually changes, run this matching title:

```sh
python3 ps5-native/tools/run_title.py --host <ps5-ip> \
  --title-build ps5-native/build-title-hc-moe-v2 \
  --launcher ps5-native/build-title-hc-moe-v2/deploy-owned/launch.elf \
  --timeout 60 --output ps5-native/results/native-hc-moe-title-NEW
```

Callback remains <pc-ip>:9024. This title runs finite synthetic component
checks, not a model server. Qualify native memory/RADV/shaders/teardown first.
Continue independent code work on QSA/cache/indexer, PLE/ngram lookup and
recurrence, embeddings/final head, the outer graph/session budgets, full
tokenizer, sampling and generation. The reader's retained 64 array samples
cannot supply a complete vocabulary. Validate a real greedy continuation
before benchmarking 2K–32K input and **1,000 actual output tokens**. No 128K
test prefill; dual-SSD work stays deferred. No native speed claim or commit.

Latest durable record: `validation/native-hc-moe-2026-11-08.json`.

## 8 November 2026 — complete text QSA component and native CPU checks

This entry supersedes the previous staged title. Full generation remains
unfinished; there is no native GPU or throughput result.

Implemented `QsaState` and `QsaLayerCompute`, plus real projection/norm loading.
One contiguous causal text sequence is supported. Contracts follow the pinned
qwen4exp source: interleaved query/gate heads; weighted Q/K norm and partial
NeoX RoPE; raw index keys pooled before normalization; completed blocks rotated
at their first absolute position; incomplete tails use their first raw key at
position zero and finite +1e9 score; ReLU per indexer head before summation;
selection width min(cells, top_k+block-1); ascending-index ties; contiguous GQA
head grouping; softmax and sigmoid output gating. Vulkan supplies six dense
projections. CPU handles QSA state, indexing and attention. FP32 storage uses
FP64 reductions. Explicit memory budget/reset/failure invalidation apply.
Images, YaRN, quantized cache, paging and eviction are absent.

Validation on workstation Intel Arc MTL: 88 cases / 4,893,702 comparisons,
worst scaled error 1.63682463e-6 at 2e-5 tolerance. Independent NumPy reference:
5 sequences / 104,178 comparisons, worst scaled error 6.01033173e-8; selected
IDs match exactly. Seventeen CTest suites pass in Release and Clang ASan/UBSan;
15 pass without Vulkan. No TSan. Host interpreter is /usr/bin/python3 with
NumPy 2.5.3. Evidence: results/native-qsa-2026-11-08/.

Actual PS5 CPU check: results/native-qsa-state-2026-11-08-run2/, build-qsa-state-v2,
ELF SHA 5451c7959f30df028a35ae24f9f8071a3421e3a87fa1dc085f0e4ff088430cfd.
Six cases / 86,950 comparisons, worst scaled error 9.34876147e-8. Allocated
real-head 32,768-token FP32 cache capacity, then executed 12 synthetic projected
real-head tokens. This is not a 32K prefill or a model forward pass.

Actual PS5 planner: results/native-model-plan-qsa-2026-11-08-run2/,
build-model-plan-qsa-v2, ELF SHA
e9858705194caa8f6f3a22fb6473c4ff740fdcd4eb6c7667ef4502c45ad1e8b5.
736 dense spans / 3,684,026,880 bytes; 48 expert/MoE plans; 97 HC plans;
36 complete GDN plans; 12 complete QSA plans / 9,216 norms. QSA norm FNV-1a64
c4c659993780dcc8. Geometry: heads24/KV2/dimension256, index heads4/dimension128,
rotated64, block4, top-k2048. Unscaled RoPE base 10,000,000; zero attention-scale
metadata selects 1/sqrt(head_dim). Existing GDN and HC/shared fingerprints hold.
This checks weights/plans, not inference.

Latest finite synthetic diagnostic title:
- Native /data/homebrew/PPSA99584; build-title-qsa-v1.
- Build ID b6d8ef6bc1574d416bcbb185.
- eboot SHA 963b2c34a0dc865b85fadeef2ade577252112e9488c89f739153c53342b0d123.
- Owned updater SHA 49ef06022d27c1031fff47a94d5dd7856e899e54e9571260ac00ceeef6286dc2,
  26,793,040 bytes. Publication phase succeeded in 5.303 s, 10 old and 10 new
  files verified, backup .strata-PPSA99584-d6b029f75b9ca43bdff153de.backup retained.
- Evidence results/native-qsa-title-update-2026-11-08-run1/.
- Post-update results/native-title-status-qsa-2026-11-08-run1/ still reports
  /system_ex/app/PPSA99584 absent. This title has not executed.
- Local verification matched all 46 recorded sources and all 10 title artifacts.

Fresh environment evidence results/native-environment-qsa-2026-11-08-run1/
found no running title, etaHEN or ShadowMountPlus. Historical launcher logs do
not prove current readiness. No launch or stalled AppInstUtil probe was repeated;
PIDs 92/133/134 were not touched. ProsperoStore PPSA99000 and model files remain
intact. Matching future launch command:

```sh
python3 ps5-native/tools/run_title.py --host <ps5-ip> \
  --title-build ps5-native/build-title-qsa-v1 \
  --launcher ps5-native/build-title-qsa-v1/deploy-owned/launch.elf \
  --timeout 60 --output ps5-native/results/native-qsa-title-NEW
```

Wait for changed registration/launcher readiness before running it. Callback is
<pc-ip>:9024. Next: PLE/ngram lookup and recurrence, embeddings/final head,
outer graph/session budgets, sampling/generation. A host tokenizer can prepare
fixed token-ID prompts and decode initial greedy IDs for full-forward checks;
the reader's 64 metadata samples do not constitute a native tokenizer.
Native standalone tokenization remains necessary. Qualify real generated text
before speed work; 2K–32K input and 1,000 actual output tokens, no 128K prefill.
Dual SSD work deferred. All edits remain within ps5-native/; no commit requested.
Machine receipt: validation/native-qsa-2026-11-08.json.

## 8 November 2026 (late) — PLE complete, PLE title prepared, launcher still absent

This entry supersedes the earlier "next: PLE/ngram lookup and recurrence" lines.
PLE is implemented and checked. Full native generation remains unfinished.

### Implemented

- `PleHash`: n-gram hash with EOS-aware history cuts, previous-token ring and
  per-head offsets/vocab sizes.
- `PleTable`: bounded sparse gather from the real IQ4_NL/F32/F16/BF16 table,
  exact row reads, per-call deduplication, no whole-table mapping.
- `PleState`: CPU projected PLE sublayer: per-stream key/query normalization,
  signed-root gate, value normalization, dilated convolution and residual.
  FP32 storage, FP64 reductions, reset and failure invalidation.
- `PleLayerCompute`: hashes tokens, gathers rows, runs the two Vulkan
  projections (`ple_key`, `ple_value`), then the CPU state. One contiguous
  sequence, synchronous, no rollback/speculation.
- `load_ple_weights`: complete real metadata, constants, table span and
  projection loading.

### Host validation

- 19/19 CTest suites pass in Release; 19/19 in Clang ASan/UBSan; 17/17 with
  Vulkan off.
- PLE layer cases live in `vulkan-operators` and cover resident/tiled
  projections, batched versus single-token calls, read failure/reset, invalid
  geometry and invalid-token state preservation.
- The PLE title component is
  `synthetic_complete_ple_sublayer_with_bounded_sparse_gather`.

### Native PS5 validation

- `results/native-model-plan-ple-2026-11-08-run2/` (build
  `build-model-plan-ple-v2`, ELF SHA
  `4c89e9511a6d8e4e96157dee9985fcbd91864b97e2026110b63a64f1cf305912`):
  1 PLE layer, layer 1, 16 heads, head dim 160, ngram 3, kernel 4, EOS 248044,
  IQ4_NL table 320,001,536 rows / 28,800,138,240 bytes, 71,680 constants
  (FNV-1a64 `749aa591506d3b6f`), 64 sampled rows (FNV-1a64
  `7908d87844d08e3c`).
- `results/native-ple-state-2026-11-08-run1/` (build `build-ple-state-v1`, ELF
  SHA `0d158a164c4dc7e9b270e7e07975331faa6cd42fdf40041b99466243b64af945`):
  12 cases / 316,144 comparisons, worst scaled error `2.87830215e-07`,
  tolerance `2e-5`, CPU, 29-token real-geometry sequence.
- `results/native-ple-state-2026-11-08-run2/` (post-fix build
  `build-ple-state-v2`, ELF SHA
  `4ec5d9eebbd06924526c19549353a594c4d8ea393e70a89256505f9def9145f8`):
  identical pass after adding the finite normalized key/query guard in
  `src/ple_state.cpp`.
- This is component correctness, not a model forward pass or a speed result.

### PLE title and current blocker

> Superseded by the later “title registration fixed” section: the current title
> is `build-title-ple-v4`, installed under PPSA99584, and the remaining blocker
> is the linked eboot/CRT/runtime, not registration.

- Local `build-title-ple-v2`, title `PPSA99584`, build ID
  `f9e3dbdf612201a01390c5e9`, built with `--gpu-check` and the PLE component.
  `title/param.json` now includes the `pubtools` block used by PS5LM and
  `PPSA99000`; eboot SHA
  `729e0e92d9519ffc6b22086f45be217d1129476c3b55b819925c5b8f18fe42b9`,
  param.json SHA `770f2ae3c330e23e1bb49c5b3cc48b81b2d6e0318db3bb607bb20daa7a6f835c`.
  This is packaging parity, not the registration solution.
- Owned updater prepared from the exact staged QSA build
  `build-title-qsa-v1` (build ID `b6d8ef6bc1574d416bcbb185`):
  `build-title-ple-v2/deploy-owned/update.elf`, 26,825,808 bytes, SHA
  `478f80939915fe6e61cf5f958bcc4a4ff721e096a35f2d469d61cddb8f9df8b6`.
  Launcher SHA `8f05cc88d8db7663784d8cacbd99f45d1c54fb47139e094397876c5140b5b57b`;
  status probe SHA
  `340e5dca77287a0ba6bc1090b854df6f0b92ab79ee304e6c3e05c63ff291dd8d`.
- The updater has **not** been sent.
- Fresh read-only checks
  `results/native-environment-ple-2026-11-08-run2/` and
  `results/native-title-status-ple-2026-11-08-run1/` show only `elfldr.elf`
  and payload processes, no etaHEN/ShadowMountPlus, no running big app, and
  `/system_ex/app/PPSA99584` absent. The updater publishes files but does not
  register the title.
- Start etaHEN or ShadowMountPlus on the console first. Then send the updater
  with `--max-payload-mib 64`, verify with the matching status probe, and run
  the exact PLE title.

```sh
# After the launcher is active; use new result directories.
python3 ps5-native/tools/console.py --host <ps5-ip> \
  --elf ps5-native/build-title-ple-v2/deploy-owned/update.elf \
  --timeout 120 --max-payload-mib 64 \
  --output ps5-native/results/native-ple-title-update-2026-11-08-run1
python3 ps5-native/tools/console.py --host <ps5-ip> \
  --elf ps5-native/build-title-ple-v2/deploy-owned/status.elf \
  --timeout 20 \
  --output ps5-native/results/native-title-status-ple-2026-11-08-run1
python3 ps5-native/tools/run_title.py --host <ps5-ip> \
  --title-build ps5-native/build-title-ple-v2 \
  --launcher ps5-native/build-title-ple-v2/deploy-owned/launch.elf \
  --timeout 60 \
  --output ps5-native/results/native-ple-title-launch-2026-11-08-run1
```

Callback remains `<pc-ip>:9024`. After PLE, the next code is token
embedding + final output head (the planner already checks `token_embd.weight`,
`output.weight` and `output_hc`), then the outer session graph, tokenizer,
sampling and generation. No native speed claim; dual-SSD work stays deferred.

## 8 November 2026 (later) — title registration fixed; PS5LM control; runtime blocker

This entry supersedes the “launcher absent” and “title not registered” lines.
etaHEN was started. FTP 1337 and elfldr 9021 work when payloads are sent one at
a time.

### Registration fix: icon0.png

ShadowMountPlus aborted every registration with:

```
[COPY] Failed to copy staged icon:
  /data/homebrew/PPSA99584/sce_sys/icon0.png -> /user/app/PPSA99584/icon0.png
[RETRY] limit reached (2/2): PPSA99584
```

The title had no icon. Added `title/icon0.png` (512x512, SHA
`c9aa5afecf23e0f1cf4c7a4b01cb8af981a86fd275e6d7f71b98191b43771ac7`);
`build_title.py` copies it to `sce_sys/icon0.png`. After the icon,
ShadowMountPlus logged `[REG] Installed NEW!` and
`/system_ex/app/PPSA99584` appeared.

### Metadata: pubtools, content id, version

`title/param.json` now carries the `pubtools` block used by PS5LM/PPSA99000, a
16-character content-id suffix (`...STRATANATIVE0001`) and `contentVersion`
`01.001.000`. Changing `param.json` requires recreating the app.db:
`/api/v1/games/uninstall {"title_id":...}` then
`/api/v1/scan {"reset_attempts":true}`. The old entry keeps the first
content_id/version and the shell fails at launch.

### Known-good control: PS5LM runs

PS5LM v0.11.0 (36 MB release, SHA verified) was deployed to
`/data/homebrew/PPSA99575` and launched with the same `sceLncUtilLaunchApp`
path: `0x0000c018`, `big_app_id 49176`, `running_title PPSA99575`, RADV NAVI21,
`/data/PS5LM/app.log` dashboard ready. Same `libc.prx` SHA
`e6ff45d16adf687855cc3b33b0c8a4132b6504360b221e0a34c7e99fb3ba0036`.
So the console, RADV, HEN and launcher are functional.

### Our title still fails before main

- PLE v4 (`build-title-ple-v4`, build `e0a99df20618b7841f6f6cd3`, eboot
  `e05ad7a2...`, 25 MB) installs 11 files, registers with
  `content_id ...STRATANATIVE0001` / `01.001.000`, and launches with
  `0x80AA001A` (CE-107750-0). The sandbox is created and released in under a
  second; no title marker and no callback.
- A 7 KB minimal title (`src/title_min.c`) fails the same way under PPSA99584,
  under PPSA99575, and under PPSA99575 with PS5LM's exact
  `PS5LMVULKAN00001`/`01.011.000` param.
- Extracted PS5LM eboot and our eboot have identical SELF loader fields:
  segments 12, authority `0x3100000000000002`, program type 1, MappedLoads 4,
  LinkingLoadIndex 9, `ORBI`, companion `0x8050001`, SDK `0x2000009`, static
  errors 0. `libc.prx` is byte-identical.
- Therefore the blocker is the linked `eboot`/CRT/runtime, not PLE code, the
  title ID, the content ID, the icon, the DDS images, or the app.db.

### Current console state and next

- PPSA99584: PLE v4 installed/registered, not launching.
- PPSA99575: the minimal test was moved to `/data/psa-min-99575-backup2`;
  PS5LM was restored to `/data/homebrew/PPSA99575` and re-registered
  (`...PS5LMVULKAN00001`, version `01.011.000`).
- Diagnostic builds: `build-title-min-v1`, `build-title-min-99575`,
  `build-title-min-99575-ps5lm`; `src/title_min.c`; `--main-source`/`--param`
  options in `build_title.py`.
- Link experiments: `app_crt.cpp` with `-fno-exceptions -fno-rtti` produced a
  byte-identical eboot; host vs runtime-shim `ps5-native-tool` are identical
  (`20e3be90...`); `ps5-pie-unwind.ld` vs `ps5-pie.ld` produced the same
  eboot; a 50,437,411-byte padded title still failed; the compat archive was
  not referenced/pulled. Adding `--wrap=sceAgcInit` fails the link with
  undefined `__wrap_sceAgcInit`, which PS5LM supplies in its app/kit.
  `_start` disassembly is instruction-identical to PS5LM.
- A minimal `sceVideoOutOpen` / register-buffers / submit-flip handshake
  (`build-title-min-display-v1`) still failed before `main`; no display log
  or marker. A headless title is not the cause.
- Next: replicate PS5LM's exact link/kit, including `__wrap_sceAgcInit`,
  `app_cpp_runtime.cpp`, `libps5app_compat.a`, and the RADV link inputs. Do
  not change PLE code for this blocker.

## 9 November 2026: the app runs on the kit

The custom title/CRT path never reached `main`; the PS5LM/`ps5-homebrew-ui`
application container does. I stopped trying to reproduce its startup by hand
and built the Strata screen as a design on the pinned kit
(`Phononenom/ps5-homebrew-ui` `bbe19054ee2e7ec069254775273aeb8846c4bd3e`).

### The design

`ps5-native/app/strata/strata.cpp`: a dark bento dashboard with six tiles -
MODEL (DeepSeek V4.1-Flash, IQ2_XS, 68.0 GB, context 32K), ENGINE (Vulkan 1.3,
RADV NAVI21, 12 GiB direct memory), API (`/v1`, OpenAI + Anthropic), STORAGE
(68.0 GB model, 143 GB free), STATUS (Serving, uptime, requests, clients) and
NETWORK (`127.0.0.1:8080`, web UI, LAN off). D-pad moves a focus ring with the
kit's spatial score, Cross opens the focused tile's facts in a panel, Circle
closes it. The footer says `demo snapshot`: the numbers are fixed, not live
telemetry. Host snapshots: `01-strata.png`, `01-strata-focus.png`,
`01-strata-detail.png`, `01-strata-status.png`; each reported GL error `0x0`.

### Build

- Kit deps: the original ps5-opengl 1.0.2 release is gone. I used PS5LM's
  republished extracted SDK 1.0.0 (`deps-ps5-opengl-1.0.0` release, archive
  SHA-256 `a3ce70a1...`); the kit's `prepare-opengl.sh` verifies its file
  manifest.
- Host Clang is 22, and its `libclang_rt.builtins` calls `__memset_chk` /
  `__memcpy_chk` / `__memmove_chk`. The console libc does not export them.
  `app/strata/runtime_chk.c` supplies forwarding definitions; `build.sh`
  appends them to the kit's `src/runtime/runtime_shims.c` when absent.
- Identity: `PPSA99584`, `Strata`, `...STRATANATIVE0001`; the kit reports
  content version `01.000.010`.
- Final eboot: 25,645,725 bytes, SHA-256
  `4a1d82acb685ea55c07cb12108ac7c3f3c33b8ed01029648a6b142679a07341b`.

### Console result

- Deployed 91 files (66,201,614 bytes) to `/data/homebrew/PPSA99584` over
  etaHEN FTP 1337, rescanned with `reset_attempts: true`.
- `games/info`: `installed: true`, content
  `UP9000-PPSA99584_00-STRATANATIVE0001`, 66,201,614 bytes. The title's
  `param.json` and app log say version `01.000.010`; the app.db still shows
  `01.001.000` from the earlier registration.
- Launch: `sceLncUtilLaunchApp` returned `0x00002018` on the final run
  (`running_app_id 8216`); the next probe reported `already_running: true`.
  The earlier run returned `0x0000c018` (`big_app_id 49176`).
- App log in the newest sandbox (`/mnt/sandbox/PPSA99584_026/...`):
  `gl 4.6 ... renderer="PS5 AGC"`, `designs=2` (Strata first, the kit
  dashboard second), `first-swap ok shapes=597 draws=3`, then
  `frames=600 mean=16.67ms max=17.80ms`, `draws=2 shapes=544`,
  `sounds files=67 rejected=0`, `errors=0`.
- Evidence: `results/kit-strata-app-2026-11-09/app.log`, `app-final.log` and
  `app-final2.log`, `results/kit-strata-launch-2026-11-09-run3/`,
  `results/kit-strata-status-2026-11-09-run5/`.
- Host tests: `make test-unit` (the kit's suite, with the Strata design in the
  registry): **416 tests / 56 suites passed** on 9 November 2026.

### Console state

- `PPSA99584`: the Strata dashboard, running.
- `PPSA99575`: PS5LM v0.11.0, still installed and registered.
- PLE v4 parked at `/data/psa-ple-v4-backup5`; diagnostics under
  `/data/psa-min-*-backup`.
- `PPSA99000` (ProsperoStore) untouched.

### Next

Wire the tiles to the real host status instead of the sample snapshot, then
return to the inference graph work. The custom title/CRT failure stays an open
diagnostic only; it is not on the app path.

Earlier diagnostic evidence: `results/native-ple-v4-install-2026-11-08-run1/`,
`results/native-ple-v4-launch-2026-11-08-run1/`,
`results/native-min-title-launch-2026-11-08-run4/`,
`results/native-min99575ps5lm-launch-2026-11-08-run1/`,
`results/native-ps5lm-control-launch-2026-11-08-run1/`,
`/data/PS5LM/app.log`.

## 9 November 2026: Qwen IQ2 serves on the console

The real **Qwen3.8-Flash-Next IQ2_XS** (68,026,093,024 bytes) now runs on our
engine in the Strata title. It generated coherent text and answered the
OpenAI-compatible API.

### How the model became visible

- `/mnt/ext1` is not mounted in a title's sandbox; `/data` is, but a nullfs
  created at title start does not include a later submount.
- A title's `download0` rejects writes after about 17 GB, and `/user` is not
  visible.
- The model was copied by a payload to `/data/strata/models/qwen38-iq2-xs`
  **before** the engine title launched. The title's `/data` view then contains
  real files. Exact sizes: 39,225,954,592 + 28,800,138,432 bytes.
- `/data` had 112 GiB free before the copy and about 44 GiB after.

### Engine link

The kit app links the engine with `PS5_Vulkan`'s `radv-link.sh` recipe:
`--whole-archive libvulkan_radeon.ps5.a`, `libps5platform.a`, the pthread/
fclose/malloc wraps, the `ps5_*` defsyms and the GL/EGL API split. The engine
logs `vulkan: PlayStation 5 GPU (RADV NAVI21)` and loads the model.

### Server results

- `model path: /data/strata/models/...` → `model loaded` →
  `serving on 0.0.0.0:8080`.
- `/health` → `{"status":"ok","model":"strata"}`.
- `/v1/models` → `{"data":[{"id":"strata",...}]}`.
- Greedy completions:
  - "hi" → `Hello` (1 token, 30.16 s)
  - "Say hello in five words." → `Hello, how are you?` (6 tokens, 55.56 s)
  - "Name one color." → `Blue` (1 token, 39.93 s)
  - "Say OK." → `OK` (1 token, 37.42 s)
  - "Count from one to ten." → 20 tokens in 83.96 s
- The dashboard UI stayed at 60 fps (`frames=600 mean=16.68 ms`, draws=2) and
  audio errors stayed 0 through all requests.

The API is single-request/synchronous and not streaming; `/health` waits while
a generation is in progress. Further work is longer-context and sustained-load
validation, live request counters, and a model manager for the `/data` copy.

### Final build and stability check

- Final engine eboot: `8ba9a235fb4f699469f0bd8f60bacfdf4de010fa1ad6679265bf3913da3c5f2d`.
- The HTTP server now sets 10 s receive/send timeouts per accepted client. A
  half-open TCP connection no longer blocks it; `/health` still answers after
  the connection is dropped.
- Dashboard text updated to the real model/API: Qwen3.8-Flash-Next, IQ2_XS,
  `/data`, `<ps5-ip>:8080`, OpenAI-compatible with no key; the request
  chart is marked `(SAMPLE)`.
- Final repeated check after the UI rebuild: `hi` → `Hello` in 30.69 s;
  `Say OK.` → `OK` (37.95 s), `Name one color.` → `Blue` (40.02 s),
  `What is 2+2?` → `2 +` at the 2-token limit (46.06 s); `/health` OK after
  each; UI 60 fps; engine log only `model loaded` / `serving`.
- 23/23 host CTest suites pass.

### Live dashboard (final)

- `strata_live.h/.cpp` is the single status shared by the engine thread and
  the design. It reports state, uptime, requests, prompt/completion tokens,
  prefill progress, rolling decode rate, direct memory, the title free space,
  LAN address and a 32-second token history. The design reads it every frame.
- Console captures: `Prefill 7/19` during a prompt, then `Decode 0.6 tok/s`
  with the `TOKENS / SEC` bars, `Requests 1`, `Tokens 7`, live uptime and
  direct memory.
- Final live UI eboot:
  `e5673709deef33b6a6335da1b157d029bc0bfd61ad854cea0a040badd543a9a9`.

## 9 November 2026: review repair (priorities 0–4)

- **Build**: `app/strata/build_engine.sh` builds from a fresh cache, without
  `/tmp/opencode`, and writes `build-manifest.json`. Fresh eboot
  `3d25c26016d2e41028cbde95d10c803dea8b903e81b65ae354f4d73bdafe42e4`,
  50,443,077 bytes; a second invocation rebuilt after an engine change.
- **Chat**: stored-template text subset in `src/chat.cpp`; thinking off/on
  token IDs match; xhigh system, `<think>`/`</think>` specials, merged
  system/developer, tool responses.
- **Tokenizer**: exact qwen35 branch order/newlines, generated Unicode L/M/N,
  U64/I64 EOS width, O(n log n) BPE. **175/175** review cases; 100k repeated
  chars in 0.21 s.
- **Sampler**: top-k then top-p uses retained mass; the review boundary picks
  token 0 in 1000/1000 seeds.
- **Server**: thread-per-connection; health 17–22 ms during real generation;
  stream/tools/stop/n/conflict 400; capacity 400 in 0.14 s; disconnect
  cancellation; 10 s socket timeouts.
- **Timing**: per-request queue/encode/prefill/TTFT/decode/total/stop, head
  eval, dispatch/read/GPU counters; UI prefill/decode rate and TTFT.
- **Engine**: `evaluate_trunk` + `evaluate_last_logits`; one head per prompt.
  Head split into two resident segments. Window 1/4/8/16/32:
  28.84/14.16/11.30/8.53/7.52 s for 13 prompt tokens on one run each (window 1
  after head skip was 26.29 s). 13+5 request: 18.1 s total, 0.43 decode t/s,
  21,430 dispatches, 11.79 GB reads, 2.83 s fence wait.
- **Tests**: 24/24 host CTest suites.
- **Not done**: expert cache/global memory plan (head residency done), GPU
  command batching, 2K/1000 qualification, independent real-model logits.
  Targets 30 decode / 350 prefill t/s are not reached.

### Sustained 1,000-token diagnostic (9 November 2026)

- Build `5851770e...`, 13 prompt tokens, `max_tokens:1000`, `ignore_eos:true`.
- 1,000 actual completion tokens, 1,412 s, prefill 2.13 t/s, isolated decode
  **0.711 t/s**, 2,811,920 dispatches, 1,366,730 submits/waits, 747.4 GB
  logical reads, 154.9 s fence wait, 0 expert-cache hits.
- EOS-suppressed diagnostic, not ordinary chat and not a 2K-prompt
  qualification. Final build `3d25c260...` measured 0.795 t/s on 100 forced
  tokens. The 30/350 t/s targets are not reached.

## 9 November 2026 (late): second completion audit repaired

Full record: [strata-missing-audit-2-fixes.md](strata-missing-audit-2-fixes.md).

- **Partial draft rejection** lost accepted tokens. The mismatch branch in
  `src/strata_engine.cpp` restored the window, replayed the accepted prefix and
  never called `record()` for it. The replayed tokens are now reported exactly
  once, and `GenerateResult` carries `evaluated_tokens`/`committed_tokens` so a
  hidden commit cannot pass an equal-ID check. `engine-accounting` covers
  forced rejection, partial and full acceptance, EOS, cancellation and the
  context boundary.
- **GPU QSA full restore** replaced the CPU cache only. `QsaLayerCompute::restore`
  now repopulates device KV and pooled caches from the authoritative CPU state;
  the probe measured `1.86e-8`, equal to the control.
- **Failed construction** left the executor's GPU/dense limits changed.
  `ExecutorLimitGuard` restores them on throw and transfers ownership on
  success.
- Batch validation and download timing were aligned with the synchronous path;
  `storage_ms`, `trunk_ms` and `head_ms` separate the phases a receipt explains.
- GPU presets (`reference`, `qsa-attention`, `qsa`, `all`), SSE streaming, exact
  prefix reuse, route capture and a layer-partitioned expert cache were added.
- Host suite: **33/33** in Release and under ASan/UBSan; the three audit probes
  report `defect_observed:false`.

## 10 November 2026: MTP, third audit, and the console plan

### MTP (multi-token prediction)

The shipped GSQ-RCO GGUF has no `mtp.*` tensors, but the Linux engine builds the
draft layer from the BF16 checkpoint. The native port now does the same:

- `tools/pack_mtp_native.py` turns a `tools/mtp_fetch.py` directory into one GGUF
  (28 tensors: the checkpoint's 31 minus the indexer's three, which dense
  attention never reads). F32 raw norms (the loader adds the GemmaRMSNorm `+1`),
  Q8_0/BF16 dense rows, Q2_0 experts, fused `gate_up_proj` addressed through
  `ExpertSpan::stride`.
- `MtpDrafter` runs the layer with the trunk's own executors: cell `p` pairs the
  trunk residual at `p` with the token at `p+1` and predicts `p+2`, chaining
  through its own residual. `sync`/`commit`/`propose`/`rollback`, confirmed
  versus speculative cells, and a bounded cell cache.
- `StrataEngine::enable_mtp`, `SpeculationOptions::UseDrafter::mtp`,
  `mtp_drafts`, `mtp_read_bytes`. **Drafts are proposals only**: the verifier
  decides every token, so a bad drafter costs work and never output.
- `mtp-drafter` asserts identical greedy IDs with a real drafter and with an
  all-zero one, plus a numeric per-stream projection check.

Real-model acceptance, the real pack and native throughput are **not measured**.

### Third audit

[The third audit](strata-missing-audit-3.md) reviewed the MTP work and reproduced
four defects. All are fixed; the record is
[strata-missing-audit-3-fixes.md](strata-missing-audit-3-fixes.md).

| Defect | Fix |
| --- | --- |
| MTP projected only residual stream 0 | `fc_hidden` projects `streams` rows; numeric check `2.98e-08` |
| `commit()` kept speculative cells after a correction | confirmed/speculative provenance; probe 3→2 cells |
| Stop withholding split UTF-8 chunks | `utf8_releasable` rounds down to a code-point boundary |
| Layer cache did not enforce quotas | exact per-layer quotas; invariants pass, no empty layer |
| Prefix cache could never admit a checkpoint | refused explicitly, with the numbers, instead of enabled |
| Settings needed a shell environment | `/data/strata/engine.conf`, published in `/health` |

### Current validation and build

- Fresh Release/Vulkan build and ASan/UBSan build: **35/35 CTest suites pass**
  in both (the new `title-config` suite is the 35th).
- Fresh PS5 cross-build of both engine libraries passes.
- Title linked from this source: eboot
  `cf23a6430f0c4508ecd0054cf1ddf0b45cfa8c254c8ba55fd00ba3d36a54f035`,
  **50,704,549 bytes**. Manifest:
  `results/audit3-fixes-2026-11-10/title-build-manifest.json`. Not deployed.
- The audit's probes recompiled against the fixed libraries:
  `results/audit3-fixes-2026-11-10/` (`mtp-commit`, `streaming-utf8`,
  `cache-partition`, `prefix-capacity`).

### Next: console validation

Nothing in [docs/CONSOLE_VALIDATION.md](docs/CONSOLE_VALIDATION.md) has been run.
The order is: create `/data/strata/engine.conf`; check `/health` fields
(`config_source`, `context_tokens`, `mtp`, `prefix_cache`); short greedy
generation; SSE with a stop string; optional MTP after building the real pack
(draft IDs must equal the off run); optional preset comparison; then the
2K-prompt / 1,000-output qualification receipt. Record the eboot hash, the
settings file, `/health`, the responses and the engine log for every step.
Do not prefill 128K. A wrong number reported honestly is more useful than a
plausible one.

## 10 November 2026 (later): fourth audit and its fixes

Full report: [strata-missing-audit-4.md](strata-missing-audit-4.md). Fix record:
[strata-missing-audit-4-fixes.md](strata-missing-audit-4-fixes.md).

The audit re-verified the third-audit fixes from source under a fresh build
(`build-completion-audit4-2026-11-10`, 35/35 suites, probes recompiled) and found
three new defects in that repair plus one deployment gap. All four are fixed:

- **One context value.** `strata_live_begin()` runs before `/data` is open, so it
  can only pass the compiled default. The engine thread now calls the new
  `strata_live_context(config.context_tokens)` once the settings file is parsed,
  from the same variable the session admits, so the dashboard and `/health` agree
  even when `engine.conf` sets another context.
- **Packer completeness.** `expected_names()` covers all 28 tensors the loader
  reads (the router was the hole); the three indexer tensors are an explicit skip
  list and every other name is rejected. Each of the 28 missing-tensor cases and
  an unknown tensor are covered by `tests/test_mtp.py`. The audit's probe now
  reports `packer_refused:true`.
- **MTP admission and publication.** `MemoryPlan::gpu_unreserved_bytes` (GPU
  limit minus the trunk's own GPU categories) is the budget a drafter is admitted
  against; `MtpDrafter::Config::resident_budget` is checked before the large
  allocations. `/health` publishes `mtp_error`, `mtp_pack_bytes`,
  `mtp_state_bytes`, `mtp_resident_bytes`, `mtp_resident_budget` and
  `mtp_source_sha256` — the packer's hash over the fetched tensors' SHA-256
  values, i.e. provenance, not a payload checksum.
- **Guide field names.** `docs/CONSOLE_VALIDATION.md` says `preset` and checks the
  new MTP fields.

Host suite: **35/35** in Release and under ASan/UBSan. A fresh title was linked:
eboot `6d2eedb8c2927539187915b6a5c5fc1242c30f48ed862bb05c6f045af7e97be6`,
**50,712,949 bytes**, not deployed. The next step is still the console checklist.

## 10 November 2026 (final): the open items

Full record: [strata-missing-open-fixes.md](strata-missing-open-fixes.md).

- **Compact prefix snapshots.** A QSA snapshot now serializes only the active
  prefix (cells, pooled rows of complete blocks, the incomplete block and its
  spare) instead of the whole configured context. At the real geometry a 2K
  prompt needs 103,840,284 bytes across twelve QSA layers where every prompt
  previously needed 1,660,975,644; 8K needs 415,267,356. The title enables the
  prefix cache with the 512 MiB cap and the engine admits each checkpoint by its
  actual size. `session-trunk` checks a 16-token blob stays under 1 MiB and that
  the estimate never under-reserves.
- **Real MTP pack.** Built from the pinned BF16 checkpoint:
  `mtp-bf16/mtp-native.gguf`, 822,153,824 bytes, sha256 `fd6fb51f...`, 28
  tensors, Q8_0 dense / BF16 router / Q2_0 experts / F32 raw norms, provenance
  `4ef37223...`. The production loader accepts it at the shipped geometry
  (512 experts, hidden 2560, fused strides 921,600 / 460,800). The packer now
  quantizes experts one at a time; a whole-tensor pass needed more memory than
  the host has.
- **Console validation in one command.** `tools/validate_native.py` covers
  health, greedy determinism, SSE UTF-8 chunks, prefix-cache hits, MTP on/off
  identity, route capture and the 2K/1,000 qualification, writing one receipt.
  `not_applicable` is distinct from `pass`. The `validate-native` suite covers
  the tool against the HTTP stub.
- **Still blocked:** MTP draft acceptance and cache-retention evidence need the
  68 GB trunk model, which lives on the console.

Host suite: **36/36** in Release and under ASan/UBSan. Fresh title: eboot
`af1f6b57a06400a4f8ba168896817b3770ae696001b75b72c60e7a2643cb876e`,
**50,712,885 bytes**, not deployed.

## 10 November 2026: first run on the console

Record: `results/console-2026-11-10/README.md`.

The current source is deployed and running on `<ps5-ip>` (firmware
13.590.001, direct pool 12,280,922,112 bytes). The console had only `elfldr`
(9021) and the title API (8080) open, so the deployment was done without console
interaction: `ftpsrv` was built from source and started through `elfldr`, the app
folder was backed up (96 files) and then uploaded over FTP (2121), and a small
payload force-killed and relaunched only `PPSA99584`. etaHEN decrypts a SELF
written under `/data/homebrew`, so the stored `eboot.bin` is the kit's
`build/eboot.elf`.

`tools/validate_native.py --skip-qualification` passes every section:

| Section | Detail |
| --- | --- |
| health | build `69d243532438b826`, kinds `off,suffix,mtp`, `config_source` `/data/strata/engine.conf` |
| greedy | identical token IDs for the same prompt |
| streaming | valid UTF-8 chunks, join equals the blocking text |
| prefix cache | hits=1, **123,871,757** bytes |
| MTP | IDs with/without the drafter equal; **48 drafts, 21 accepted, 10 rollbacks**; 4.99 GB draft reads |
| route trace | 29,916 entries |

- The real 822,153,824-byte pack loaded with provenance `4ef37223…`; the drafter's
  235,535,364-byte bound was admitted against 2,837,194,704 bytes of headroom.
- **Draft acceptance, first measurement:** 21/48 on one 48-token request. One
  request, not a rate.
- **Retention on real routes:** replaying the trace twice at equal capacity, the
  partition gives 0 empty layers where the global LRU leaves 35–41; hits are
  equal at 64/126 entries and the global LRU is 2,092 ahead at 510. The partition
  is a fairness guarantee, not a retention win on this traffic.

The 2K/1,000-output qualification is running.

## 10 November 2026 (evening): native speed work

Handover: [NATIVE_SPEED_HANDOVER.md](NATIVE_SPEED_HANDOVER.md). Measurements:
`results/perf-2026-11-10/README.md`.

- Decode 0.64 -> **4.47 t/s** (46-token prompt, 32 decode tokens, exact
  routing, answer unchanged), build `b757df10cc8f608e`, settings
  `results/perf-2026-11-10/conf/recommended-exact.conf`.
- Main changes: head/ple_key residency fix, expert tier sized from free memory
  (`expert_staging_mib`, `memory_reserve_mib`), `experts.pack` (one read per
  expert, built by a payload), one-token GPU kernels (`fast_gemv`), next-layer
  prefetch (`expert_predict`), batched submissions, layer-major prefill, CPU
  worker pool, a read broker for the M.2 copy (`expert_pack_remote`).
- Not reached: 18.2 t/s (Linux). Per token now: ~100 ms read wait, ~60 ms GPU,
  the rest CPU work and synchronisation; Linux also emits ~3 tokens per pass
  with DFlash2.
- Console went offline at the end of the session. The newest source (eboot
  `a4f29021...`, opt-in `expert_pack_build`) is built but not deployed. After a
  reboot: start `ftpsrv.elf`, `read-broker.elf`, then the title.
