# PS5 Linux + Strata: setup and driver guide

**A jailbroken PS5 running Linux, 128K–204K context LLMs, and the exact stack behind the measurements.**

Tested on **8 November 2026**: PS5 Linux **7.2.3**, gfx1013, ROCm **7.2.4**, Strata **0.1.56**.

> **Status: work in progress.** This is a lab setup, not an official PS5 product. The driver workaround is experimental. The exact tuned IQ3_S engine is a private 0.1.56 lineage; the public rebuild below is the closest reproducible baseline, not a byte-identical performance guarantee.

> **Scope:** this guide starts at a Linux shell on a jailbroken PS5. Installing the jailbreak or the Linux image is outside this document. Model redistribution is not included. The standard Strata installer does not support gfx1013; this is a custom HIP build.

**Contents**

- [Quick start](#quick-start)
- [0. What you need](#0-what-you-need)
- [1. Stack at a glance](#1-stack-at-a-glance)
- [2. Linux and driver configuration](#2-linux-and-driver-configuration)
  - [2.1 Kernel](#21-kernel)
  - [2.2 The gfx1013 runlist driver workaround](#22-the-gfx1013-runlist-driver-workaround)
  - [2.3 ROCm and the gfx1013 rocBLAS](#23-rocm-and-the-gfx1013-rocblas)
  - [2.4 Memory limits](#24-memory-limits)
- [3. Build Strata for gfx1013](#3-build-strata-for-gfx1013)
- [4. Models and expert packs](#4-models-and-expert-packs)
- [5. Start the service](#5-start-the-service)
- [6. Benchmark it](#6-benchmark-it)
- [7. What we learned](#7-what-we-learned)
- [8. Troubleshooting](#8-troubleshooting)
- [9. Rollback and recovery](#9-rollback-and-recovery)
- [10. Sharing, credits and licenses](#10-sharing-credits-and-licenses)
- [11. Read next](#11-read-next)

---

## Quick start

If the driver, ROCm, engine and IQ3_S pack are already installed:

```sh
# stop any other model server
cd /data/build/q38-iq3s-tune6-20261107
python3 q38_server.py stop

# 128K: faster daily profile
python3 config.py a128-win2048

# or 204K: largest usable context, slower
# python3 config.py a204-lean

python3 q38_server.py status
python3 q38_server.py smoke
```

The API is then at `http://127.0.0.1:8080/v1` (browser at `/`). For a first run:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions   -H 'Content-Type: application/json'   -d '{"model":"qwen3.8-flash-next-iq3_s-ps5",
       "messages":[{"role":"user","content":"Say hello in one sentence."}],
       "max_tokens":64}'
```

Stop it with `python3 q38_server.py stop`.

---

## 0. What you need

| Item | Value |
| --- | --- |
| Console | Jailbroken PS5 with Linux already booting |
| APU | AMD Zen 2, 8 cores / 16 threads, AVX2 |
| GPU | gfx1013 / Cyan Skillfish, 36 CUs, PCI `1002:13fc` |
| Visible RAM | ~14.1 GiB |
| HIP aperture | 7.049 GiB |
| Kernel | 7.2.3 (PS5 Linux patch snapshot `a3e68466…`) |
| ROCm | 7.2.4 + native gfx1013 rocBLAS/Tensile |
| Storage | Root on USB; `/data` ext4 on internal NVMe |
| Context | 128K practical; 204K largest usable |
| API | OpenAI-compatible on port 8080 |

You also need:

- A way to recover: physical power cycle, a known-good Linux image, and SSH.
- At least ~100 GB free on `/data` for the model, pack and build.
- Patience. The first model download and expert-pack preparation are large.

Run inference as the normal `ps5` user. Use `root` only for the driver install.

---

## 1. Stack at a glance

| Layer | What is configured | Why |
| --- | --- | --- |
| Kernel | Linux 7.2.3 + PS5 patch snapshot | The PS5 hardware needs the patched platform support. |
| GPU driver | `amdgpu` for `1002:13fc`, gfx1013 | Stock module lacks the PS5 device path. |
| Driver workaround | `13fc` PASID predicate + runlist flush, mask `3` | Rebuilds the compute runlist on KFD/SVM map and unmap. |
| ROCm | 7.2.4 userland + native gfx1013 rocBLAS | The public ROCm build has no native gfx1013 rocBLAS. |
| Runtime env | `HSA_ENABLE_SDMA=0`, `GPU_MAX_HW_QUEUES=1` | Avoids the SDMA/fence path that faulted on this console. |
| Engine | Strata HIP 0.1.56, custom gfx1013 port | Runs Qwen3.6 / Qwen3.8 Flash-Next. |
| KV | K8V4, 9,216 GPU-resident cells | Fits 128K context in the 7.049 GiB aperture. |
| Cache | 3 GiB demand cache + 768 MiB hot tier | Streams the 47 GB expert pack from NVMe. |
| Draft | DFlash2 or native MTP | Speculative decode; acceptance depends on the workload. |
| Models | Qwen3.6-35B-A3B, IQ2_XS, IQ3_S, Coder IQ1_M | Different speed/quality points. |

---

## 2. Linux and driver configuration

### 2.1 Kernel

The measured console runs **Linux 7.2.3** with the PS5 patch snapshot:

```text
a3e684661f534194091c85a45358e5b9540de33d
```

The driver module is built against the **installed 7.2.3 headers**. Do not copy an `amdgpu.ko` built for another kernel. Check:

```sh
uname -r
# 7.2.3
```

Boot files are:

```text
/boot/efi/bzImage
/boot/efi/initrd.img
/boot/efi/cmdline.txt
/boot/efi/vram.txt
```

The PS5 loader carves out **512 MiB** through `vram.txt`. The visible Linux RAM is about **14.1 GiB**; the HIP allocation aperture is **7.049 GiB**.

`amdgpu.gttsize=13200` was tried and did **not** raise the HIP aperture; do not chase it.

### 2.2 The gfx1013 runlist driver workaround

This is the part that is specific to the PS5.

The stock `amdgpu` module on this kernel:

- enables a gfx1013 PASID path only for devices `13fe` and `13fb`, not the PS5's `13fc`;
- records zero per-VMID internal invalidations in the allocation probe;
- can leave stale translations after a VMID is reassigned, which is a plausible route to the GPU page faults and the corrupted cleanup pointer seen on 2026-11-03.

The installed candidate adds:

1. the PS5 PCI ID `13fc` to the existing PASID predicate;
2. an **opt-in runlist rebuild** at four explicit map/unmap sites:
   - KFD map,
   - KFD unmap,
   - SVM map,
   - SVM unmap.

It is restricted to gfx10.1.3, hardware scheduling, and **no MES**.

```text
Module parameter: ps5_gfx1013_runlist_flush
Default:          0
Installed value:  3   # 1=unmap, 2=map, 3=both
```

The module and configuration:

```text
/lib/modules/7.2.3/updates/ps5-q38/amdgpu.ko
SHA-256 314817fc5549eb5d7ebe5191784aa17f3558b08286039d68237373b722cdcb0b

/etc/modprobe.d/ps5-q38-runlist.conf
options amdgpu ps5_gfx1013_runlist_flush=3

/data/build/ps5-driver-runlist/activation/state.json
/data/build/ps5-driver-runlist/activation/amdgpu.original.ko
```

The patch files and helpers live in `ps5/`:

```text
ps5/gfx1013-pasid-13fc.patch
ps5/gfx1013-runlist-flush.patch
ps5/build_ps5_driver_candidate.sh
ps5/ps5_driver_install.py
ps5/trace_gfx1013_alloc.py
```

#### Build the candidate (as `ps5`, not root)

```sh
cd /path/to/Strata
PS5_DRIVER_RUNLIST=1 PS5_DRIVER_BUILD_MODULE=1 \
  bash ps5/build_ps5_driver_candidate.sh
```

The script downloads Linux 7.2.3 and the pinned PS5 patch, builds only the AMD driver sources, and writes the candidate under `/data/build/ps5-driver-runlist`. It refuses to run on another kernel.

#### Install for the next boot

```sh
sudo python3 ps5/ps5_driver_install.py --install
```

This prepares the module and modprobe config for the **next** boot. It does **not** live-load or live-unload `amdgpu`, and it does not edit `bzImage`, `initrd.img`, `cmdline.txt` or `vram.txt`; only the module selection and `/etc/modprobe.d/ps5-q38-runlist.conf` change.

Then do a **physical restart** and relaunch Linux. Check:

```sh
python3 ps5/ps5_driver_install.py --status
python3 ps5/q38_stage_bench.py --check-driver
```

The loaded build ID must match the candidate, and the parameter must read `3`.

Optional allocation/byte check:

```sh
sudo python3 ps5/trace_gfx1013_alloc.py --runlist --verify
```

#### Roll back

```sh
sudo python3 ps5/ps5_driver_install.py --rollback
```

Then physically restart. The rollback preserves the running module until the restart and refuses to remove files edited since installation.

> **Do not** unload, reload or reset `amdgpu` on the running system. Do not copy this module to a different kernel or a non-PS5 GPU. The workaround supports the observed mechanism; it does not prove the original corrupted-pointer cause is eliminated under every workload.

### 2.3 ROCm and the gfx1013 rocBLAS

The measured stack uses:

- **ROCm 7.2.4 userland** in `/opt/rocm`;
- a **native gfx1013 rocBLAS/Tensile build** in `$HOME/opt/rocblas-gfx1013`;
- a small compatibility directory at `$HOME/compat`.

Environment for builds and direct engine runs:

```sh
export LD_LIBRARY_PATH="$HOME/compat:$HOME/opt/rocblas-gfx1013/lib:/opt/rocm/lib"
export HSA_ENABLE_SDMA=0
export GPU_MAX_HW_QUEUES=1
```

`HSA_ENABLE_SDMA=1` failed the driver check on this console. Keep `0`.

The engine needs `LD_PRELOAD=/opt/rocm/lib/librocroller.so.1` **only in its child process**. Do not export it into your shell: it breaks `timeout`, `sudo` wrappers and some test tools. The `q38_server.py` runner scopes it.

Check the GPU:

```sh
rocminfo | grep -i gfx1013
```

Expected: gfx1013, 36 CUs, 7.049 GiB HIP aperture.

### 2.4 Memory limits

The PS5 is a unified-memory APU. CPU, GPU, filesystem cache and the model share one pool.

Hard limits used by the runners:

```text
Visible RAM:            ~14.1 GiB
HIP aperture:           7.049 GiB
GTT guard:              6,606,028,800 B
Available-RAM floor:    805,306,368 B
Allocation reserve:     1,280 MiB
```

The service supervisor also stops if:

- GTT exceeds **6,300 MiB**, or
- `MemAvailable` falls below **768 MiB**.

Do not change `memlock`, clocks or storage layout while tuning. The engine uses a bounded mapped cache; raising `ulimit -l` is not the missing lever and was deliberately left unchanged.

---

## 3. Build Strata for gfx1013

The public installer and `strata launch` support the cards listed in `docs/INSTALL.md`. **gfx1013 is not one of them.** Use the source build.

### 3.1 Source

```sh
git clone https://github.com/Niko1221/Strata.git
cd Strata
git checkout v0.2.10
```

The measured engine is a 0.1.56 lineage with the PS5/gfx1013 patches. The closest public baseline is v0.2.10 plus the patches in `ps5/`:

```sh
git apply /path/to/ps5/ps5-q36-128k-on-0.2.10.patch   # Qwen3.6 path only
```

The exact IQ3_S engine is preserved on the console at:

```text
/data/build/q38-iq3s-tune5-20261106/combohc-build/strata
SHA-256 26ac3d4c57a5d877c2bd3a201c9468f9e735bb6b60e778c5f5a9739eef4ab572
```

For byte-identical results, use that engine and the preserved configs. A fresh public rebuild is a reproduction of the stack, not of every tuned measurement.

### 3.2 Build

```sh
export LD_LIBRARY_PATH="$HOME/compat:$HOME/opt/rocblas-gfx1013/lib:/opt/rocm/lib"
export HSA_ENABLE_SDMA=0 GPU_MAX_HW_QUEUES=1

cmake -S . -B build-hip-gfx1013 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1013 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++ \
  -DCMAKE_PREFIX_PATH="/opt/rocm;$HOME/opt/rocblas-gfx1013" \
  -Dhip_DIR=/opt/rocm/lib/cmake/hip \
  -Dhipblas_DIR=/opt/rocm/lib/cmake/hipblas \
  -Drocblas_DIR="$HOME/opt/rocblas-gfx1013/lib/cmake/rocblas" \
  -DSTRATA_BUILD_TESTS=OFF

cmake --build build-hip-gfx1013 --target strata -j8
./build-hip-gfx1013/strata --version
```

Expected major/minor: **0.1.56** for the measured lineage. A different engine version may need different flags.

If CMake cannot find HIP:

- use the same ROCm installation for `amdclang++` and the libraries;
- add `-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++` if your ROCm layout differs;
- keep `gfx1013` as the only target; do not add gfx1030/gfx1100.

---

## 4. Models and expert packs

Only one large model runs at a time on this box.

| Model | Quant | Context | Typical use |
| --- | --- | ---: | --- |
| Qwen3.8 Flash-Next IQ3_S | IQ3_S | 128K / 204K | Larger quant, best quality of the Flash-Next set |
| Qwen3.8 Flash-Next IQ2_XS | IQ2_XS | 128K | Faster, smaller expert bytes |
| Qwen3.8 Flash-Next Coder IQ1_M | IQ1_M | 128K | Code specialist, high prefill |
| Qwen3.6-35B-A3B | UD-IQ2_M | 128K | 3B active, top-4 routing, fastest decode |

### 4.1 Download the official weights

Use the upstream repositories; do not redistribute weights. Accept the model
license and log in with `huggingface-cli login` where required.

```sh
# Qwen3.8 Flash-Next IQ3_S (ISTA-DASLab)
huggingface-cli download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF \
  --include 'IQ3_S/*' --local-dir /data/models/qwen38-iq3-s

# Qwen3.8 Flash-Next IQ2_XS (same repository)
huggingface-cli download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF \
  --include 'IQ2_XS/*' --local-dir /data/models/qwen38-iq2-xs

# Qwen3.8 Flash-Next Coder IQ1_M
huggingface-cli download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF \
  --include 'IQ1_M/*' --local-dir /data/models/qwen38-coder-iq1-m

# Qwen3.6-35B-A3B UD-IQ2_M (Unsloth)
huggingface-cli download unsloth/Qwen3.6-35B-A3B-GGUF \
  --include '*UD-IQ2_M*' --local-dir /data/models/qwen36
```

Check the filenames and revisions against the upstream repo; the included PS5
notes record the exact sizes and hashes. The `--include` globs above are
examples; match the folder layout of the repository revision you download.

### 4.2 Prepare the dense pack

```sh
# Run inside the Strata Python environment (see docs/INSTALL.md).
python tools/iq_pack.py \
  --gguf /data/models/qwen38-iq3-s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --out /data/models/qwen38-iq3-s/pack
```

The PS5 path uses a **contiguous expert pack** for direct NVMe reads:

```sh
# Stop every engine first.
python3 ps5/q38_iq3s_prepare_model.py
```

The script has hard-coded `/data` paths at the top; edit them if your workspace
differs. It:

- requires the two IQ3_S shards and ~65 GiB free;
- byte-compares all 48 × 512 experts;
- writes `contiguous-pack/experts.bin` and `verified.json`;
- refuses to overwrite a prepared pack.

For Coder/IQ2, use `ps5/q38_coder_sidecar.py` / `ps5/q38_expert_sidecar.py`; they use the same `iq_pack` layout.

### 4.3 Draft assets

DFlash2:

```text
/data/models/q38-speed-assets/dflash2-tuned/
  qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack
SHA-256 4df2e5ab2b47c064afbe662e16e4f06569877125c2d0e2123a4ac755266c664c
```

Native MTP (Q2_0 experts + Q4 projection/head):

```sh
python tools/mtp_fetch.py fetch --out /data/models/mtp
python tools/mtp_pack.py --src /data/models/mtp --experts q2_0 \
  --out /data/models/mtp/mtp-q2_0.gguf
python tools/mtp_rt.py --gguf /data/models/mtp/mtp-q2_0.gguf \
  --out /data/models/mtp/rt
cp data/draft_vocab.bin /data/models/mtp/rt/draft_vocab.bin
```

The measured MTP runtime is:

```text
/data/models/q38-spec-assets/native-mtp/rt
```

Do not put the active pack on the 64 GB USB SSD. It measured ~38 MB/s; it is capacity, not bandwidth.

### 4.4 Qwen3.6-35B-A3B alternative

Qwen3.6 uses its own runner and a file-backed expert sidecar rather than the
IQ3_S contiguous pack:

```text
/data/models/Qwen3.6-35B-A3B-UD-IQ2_M.gguf
/data/models/Qwen3.6-35B-A3B-UD-IQ2_M.experts.bin
```

The measured config is top-4 routing, 7 CPU workers, 128K context, prefill 128,
K8V4, grouped-query attention and no GPU expert slots. Start it on the console:

```sh
cd /data/models
bash start-q36-fast.sh
# stop it before starting an IQ3_S server:
bash stop-q36-fast.sh
```

Its measured mixed decode is **56.5 t/s** (58.5 peak) at **thinking-off**; the
thinking-on game row is 40.9 thinking / 17.4 full. Do not mix those modes.
Details: [`../ps5/Q36_NEXT_EXPERIMENT.md`](../../other-models/qwen36/Q36_NEXT_EXPERIMENT.md).

---

## 5. Start the service

The measured runner lives in the preserved PS5 work directory:

```text
/data/build/q38-iq3s-tune6-20261107/
  config.py
  q38_server.py
  server_config.json
  <name>-config.json
  bench.py
  jsgame_bench.py

/data/models/q38-iq3s-tune6-server/
  logs, active config, health
```

### 5.1 Choose a context

| Config | Context | Use |
| --- | ---: | --- |
| `a128-win2048` | 131,072 | Faster 128K daily profile |
| `a204-lean` | 208,896 | Largest usable, slower; current daily |
| `p40-w66-conf05` | 131,072 | DFlash2 fallback |
| `p40-mtp-w8192` | 32,768 | Short-prompt MTP decode leader |
| `p40-mtp-mapped` | 131,072 | Mapped MTP, 128K fallback |

The **204K** config is the largest that works. **256K starts but cannot decode**: the doubled KV leaves ~549 demand-cache slots and the expert plan is rejected.

### 5.2 Start / stop / status

```sh
cd /data/build/q38-iq3s-tune6-20261107

# 128K
python3 config.py a128-win2048

# or the largest usable context
python3 config.py a204-lean

python3 q38_server.py status
python3 q38_server.py smoke
python3 q38_server.py stop
```

`config.py` stops the old engine, runs the driver preflight, writes the chosen config, and starts the server. If it refuses, read the preflight error; do not bypass the driver check.

The measured 128K config SHA is `f7adb8c5…`; the 204K config SHA is `a84937b3…`; the engine SHA is `26ac3d4c…`.

### 5.3 API

The server is OpenAI-compatible:

```text
http://127.0.0.1:8080/v1
http://<ps5-ip>:8080/
```

Model name:

```text
qwen3.8-flash-next-iq3_s-ps5
```

Example with thinking on:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-flash-next-iq3_s-ps5",
    "messages": [
      {"role": "user", "content": "Write a playable Snake game in one HTML file."}
    ],
    "max_tokens": 1000,
    "temperature": 0.6,
    "reasoning_effort": "medium"
  }'
```

Thinking is part of the workload. Do not disable it for the published numbers.

For LAN access, use the server's keyed mode or put it behind a reverse proxy. Do not expose an unauthenticated 8080 port to the internet.

---

## 6. Benchmark it

The runners use **fresh input, zero reuse, and 1,000 actual output tokens** for timing rows. Do not count SSE chunks as tokens; read the engine's generated-token counters and `/metrics`.

```sh
python3 bench.py test-prose --task prose --tokens 1000
python3 jsgame_bench.py test-game --fixture game_2k --profile app-medium --tokens 1000
```

For a full answer, allow EOS separately; a 1,000-token cap is a timing row, not a complete game.

Measure:

- prefill `prompt_n / prompt_ms`;
- decode `predicted_n / predicted_ms`;
- draft offers/accepted;
- expert bytes/token;
- GTT peak and minimum available RAM;
- kernel faults, pressure events and KV overflow.

### Measured 128K results

| Model | Best decode | Thinking | Code | Prefill 32K |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.6-35B-A3B | **56.5** (thinking off) | 40.9 | 56.5 off / 24.0 on | 88.8 |
| Qwen3.8 Flash-Next IQ2_XS | **39.7** | 28.9 | **41.7** | **266.4** |
| Qwen3.8 Flash-Next IQ3_S | **25.5** | 19.4 | 26.3 | 187.1 |

Qwen3.6's 56.5 is a **thinking-off ceiling**. With thinking on, it spends 6,016 tokens reasoning; the full 7,712-output answer is **17.4 overall / 16.1 thinking / 24.0 code**. IQ2_XS is the thinking-on end-to-end winner.

### Current limits

- **40 decode / 400 prefill at 128K:** not reached. IQ2_XS is close at 39.7 decode; prefill is 250–310.
- **256K context:** fails at decode (demand-cache slots).
- **204K context:** works, slower than 128K.
- **64 GB USB SSD:** ~38 MB/s; not a cache.

---

## 7. What we learned

- **Thinking off is a different product.** It is faster and not comparable. Publish both the ceiling and the full-answer number.
- **Context is a cache budget.** Every extra KV cell is a cache slot you do not get.
- **The bottleneck moves.** 32K prefill is compute-bound; 128K decode is expert-read/cache-bound; long context is demand-plan-bound.
- **Prefill stage-once works.** A 16K layer-major path cut the 32K read volume from ~168 GB to ~91 GB.
- **The SSD is not a shortcut.** Capacity is not bandwidth.
- **The model matters.** Qwen3.6's 3B active parameters and top-4 routing; IQ2_XS's smaller expert bytes; IQ3_S's quality/bandwidth trade.

---

## 8. Troubleshooting

| Symptom | Check | Action |
| --- | --- | --- |
| `config.py` stops at `--check-driver` | `python3 ps5/q38_stage_bench.py --check-driver` | Driver not loaded or GTT leftover; stop engines, inspect, physical restart if needed. |
| `amdgpu` page fault / oops | `dmesg -T`, journal | Stop. Physical restart. Do not live-reset or unload. |
| GTT near 6.3 GiB | `cat /sys/class/drm/card0/device/mem_info_gtt_used` | Lower context/cache/prefill; stop other GPU work. |
| Low available RAM | `free -b` | Lower cache/hot tier; keep the 768 MiB guard. |
| `demand plan rejected: … missing_aliases` | Context/cache config | Use 128K or 204K; 256K is not usable. |
| `LD_PRELOAD` poisons commands | Shell env | Remove it from the shell; let the runner scope it to the engine child. |
| Slow decode | Draft acceptance, MB/token | Check thinking length, cache hit, NVMe, and draft policy. |
| 256K refuses | Demand cache | Use 204K or 128K. |
| SSD copy is slow | `dd`/`fio` | It is a 38 MB/s USB device; use it for backups, not active experts. |

Stop after any GPU fault, reset, timeout, oops or incomplete cleanup. Use a physical restart to recover. Preserve logs.

---

## 9. Rollback and recovery

Driver:

```sh
sudo python3 ps5/ps5_driver_install.py --rollback
# physical restart
```

Service:

```sh
cd /data/build/q38-iq3s-tune6-20261107
python3 q38_server.py stop
python3 config.py a128-win2048   # faster fallback
# or
python3 config.py p40-w66-conf05 # DFlash2 128K
```

Keep the original module, configs and logs. Do not delete the preserved engine or expert pack while debugging.

---

## 10. Sharing, credits and licenses

- **No credentials** belong in this guide. Use `<ps5-ip>` placeholders and your own SSH keys.
- **No model redistribution.** Download from ISTA-DASLab and Unsloth under their upstream licenses.
- **Strata** is MIT licensed. See the repository `LICENSE`.
- **ROCm/AMD** components follow AMD's licenses.
- **PS5 Linux patches** are from the PS5 Linux community; follow their terms.
- The gfx1013 runlist workaround is informed by the BC-250 investigations by GabriWar and akandr; the PS5 port and measurements here are separate.

Credits and links:

- Strata / Niko1221: <https://github.com/Niko1221/Strata>
- ISTA-DASLab Qwen3.8 Flash-Next GSQ-RCO:
  <https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF>
- ISTA-DASLab Coder:
  <https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF>
- Unsloth Qwen3.6-35B-A3B:
  <https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF>
- AMD ROCm: <https://rocm.docs.amd.com/>
- PS5 Linux patches:
  <https://github.com/ps5-linux/ps5-linux-patches>
- BC-250 TLB/runlist notes:
  <https://github.com/GabriWar/bc250-rocm-working/blob/master/docs/24-flushing-the-tlb-by-rebuilding-the-runlist.md>
  and <https://github.com/akandr/bc250-rocm#1-kernel-module>

---

## 11. Read next

- `../ps5/QWEN38_IQ3_S_CURRENT_STATE.md`
- `../ps5/QWEN38_IQ3_S_HANDOVER.md`
- [`../ps5/QWEN38_DRIVER_RUNLIST.md`](QWEN38_DRIVER_RUNLIST.md)
- [`../ps5/QWEN38_DRIVER_CRASH.md`](QWEN38_DRIVER_CRASH.md)
- `../ps5/PS5_0210_8GB_PLAN.md`
- [`../ps5/Q36_NEXT_EXPERIMENT.md`](../../other-models/qwen36/Q36_NEXT_EXPERIMENT.md)
- `../ps5/QWEN38_IQ2_XS_HANDOVER_2026-11-07.md`
- `../ps5/QWEN38_CODER_HANDOVER.md`
- [`../ps5/PS5_64GB_SSD_ASSESSMENT_2026-11-08.md`](PS5_64GB_SSD_ASSESSMENT_2026-11-08.md)
