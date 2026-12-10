# The current setup: Qwen3.8-Flash-Next IQ3_S and IQ2_XS on the PS5 under Linux (13 Nov 2026)

Two quantizations of the same model, each with its own config file. Both run in **exact mode**: every routed expert is
computed (no tail skip, no expert cap). Thinking is on and the context is 128K in both. Measured numbers come from
`RESULTS.md` (sections 23, 25-29). The configs are copied in `configs/` (`xXm.json` for IQ3_S; `xI5s4.json`, the current
IQ2_XS config, and the earlier `xI2b.json` / `xI4sh.json`).

## 1. The two models side by side

| | IQ3_S | IQ2_XS |
| --- | --- | --- |
| Source | ISTA-DASLab `Qwen3.8-Flash-Next-GSQ-RCO-GGUF`, IQ3_S (3.50 bits per weight) | the same repository, IQ2_XS (2.50 bits per weight) |
| Shard 1 on the console | `/data/models/qwen38-iq3-s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (54,817,524,224 bytes) | `/data/models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf` (39,225,954,592 bytes, sha256 `92cee27a...`) |
| Shard 2: the PLE table (28,800,138,432 bytes, sha256 `316b46f3...`) | `.../IQ3_S/...-IQ3_S-00002-of-00002.gguf` | `.../qwen38-iq2-xs/...-IQ2_XS-00002-of-00002.gguf`, a hardlink to the same file |
| Pack (dense weights, index, tokenizer) | `/data/models/qwen38-iq3-s/pack` | `/data/models/qwen38-iq2-xs/pack` (built 13 Nov) |
| Experts, one contiguous file | `/data/models/qwen38-iq3-s/contiguous-pack/experts.bin`: 50,292,326,400 bytes, sha256 `ed9d0a872b4d9fb9...` | `/data/models/qwen38-iq2-xs/contiguous-pack/experts.bin`: 35,454,976,000 bytes, sha256 `00cfaf10284a838e...` |
| Expert formats (engine log) | gate/up IQ3_XXS, IQ2_S, IQ3_S, IQ4_XS; down Q2_0 | gate/up IQ2_S (68 tensors), IQ2_XXS (22), IQ1_M (6); down Q2_0 (48) |
| Output head | Q6_K, 521.5 MB | IQ4_XS, 337.7 MB |
| Dense weights on the GPU | 2,949 MiB | 2,405 MiB |
| Config, engine | `xXm.json`, `r39` | `xI5s4.json`, `r41` |
| Name the server reports | `qwen3.8-flash-next-iq3_s-ps5` | `qwen3.8-flash-next-iq2_xs-ps5` |
| Experts kept in RAM | ~3,560 of 24,576 (14.5%): 1,769 page-locked + ~1,790 in the hot extension (~3,490 MiB) | ~5,610 (22.8%): 2,524 page-locked + ~3,090 in the hot extension (~4,250 MiB) |
| Drafts | up to 3 tokens a window, shortlist head (Q6_K, in place) | up to 4 tokens a window, shortlist head (IQ4_XS, in place: patch `mtp-sl-iq4xs`) |
| **Decode / thinking / code** (`p8k`, 1,000 tokens, four seeds) | **19.43 / 17.28 / 19.70 t/s** (batch I2) | **34.21 / 28.13 / 35.05 t/s** (batch I6) |
| SSD bytes read per output token | 273 MB | 133 MB |
| 8K prefill (time to first token) | 381 t/s (21.5 s) | 366 t/s (22.4 s) |
| Lowest free RAM in those runs | 777-813 MiB | 776-794 MiB |
| Model card, task average (ISTA-DASLab's numbers, not measured here) | 93.26 | 89.16 |

The two give different answers: they are different quantizations. Within one model, exact-mode settings never change
the answer for a given seed (checked in every batch: `answer_sha256`).

**Served on the LAN now (13 Nov 11:37): IQ2_XS (`xI5s4`, engine `r41`)**, at `http://<ps5-ip>:8080` with the API key in
`/data/models/q38-iq3s-tune6-server/api_key` (mode 600, never copied into the repo). The web page is at the same
address. Requests that name another model are still answered.

## 2. Why these are the fastest settings today

Both configs are the fastest measured for their model in exact mode on this hardware (one M.2 drive, 14.4 GiB of RAM),
as of 13 Nov 11:40. Within each model, every setting below gives the same answers.

- **IQ3_S, `xXm`: 19.43 decode / 19.70 code.** Each output token reads ~273 MB of experts from the M.2, which gives
  ~5.3 GB/s during decode: the SSD wait is ~100 of the ~135 ms a window takes. Every change since 12 Nov is in
  `RESULTS.md` sections 6-24; the last ones gave 0.3% or less each. What helped IQ2_XS today does not help it: its RAM
  cache is limited by the RAM, not by the cap, and 4-token drafts measured −0.5% (batch R, 12 Nov, the same drafter).
- **IQ2_XS, `xI5s4`: 34.21 decode / 35.05 code.** ~133 MB per token; a window (85-97 ms) is SSD wait 47-58 ms, GPU
  ~30 ms, draft ~5 ms. Tried on 13 Nov and not kept (sections 26-29): more read-ahead (12 + 3), draft thresholds 0.5
  and 0.7, the tuned Q2_0 down kernel, 10 layer-0 reads ahead, RAM floors of 512 MiB, a smaller draft vocabulary
  without the shortlist. A better cache policy is not worth building: round 2's replay found the best online rule
  −0.2 to −1.5% bytes (`improvement-specs-round2-2026-11-11/SUMMARY-01-06-2026-11-12.md`).

What would go further (estimates, not measured):

| Step | Expected | Needs |
| --- | --- | --- |
| A copy of `experts.bin` on the owner's 1 TB USB SSD (front USB-C, 10 Gb/s), read beside the M.2 (patch `mirror-read`, in `r40`/`r41`) | IQ2_XS +8-12% (code ~38-39 t/s); IQ3_S +10-15% | the drive plugged in, and the owner's OK to write a 35.5 GB (IQ2_XS) or 50.3 GB (IQ3_S) file to it; then `batch_mu2.sh` / `batch_mu.sh` |
| A second fast USB SSD on the rear port (its own USB controller) | about as much again | a second NVMe enclosure, and `mirror-read` extended to two copies |
| A fast dense kernel for IQ3_S-format matrices (156 MB of IQ2_XS's attention weights take the generic path) | IQ2_XS ~1% | engine work |
| Faster GPU kernels on the critical path (attention and hyper-connection reads run at ~200-300 of ~410 GB/s) | 3-5% | a larger engine project |

## 3. The console

- PS5 at `<ps5-ip>`, user `ps5` (the password is not written down: ask the owner). Ubuntu 26.04 boots from a
  USB flash drive (`/dev/sda`). The 1 TB M.2 (DRAM-less Phison E27T) is ext4, label `ps5-data`, at `/data`. Never
  format or repartition it, and never accept a PS5-OS prompt to format it (`ps5/CRITICAL_M2_PS5_STORAGE.md`).
- 14.4 GiB of RAM seen by Linux, shared by the CPU and the GPU (gfx1013); zram swap 7 GiB. The GNOME desktop is
  stopped (`systemctl stop gdm`) to leave RAM to the model, until the next reboot.
- No driver, clock, memlock or sysctl changes, no reboots, sudo only when needed.
- Other agents (Codex, opencode) may share the console and the spec folders. Before a run or a build:
  `pgrep -af 'q38_arms.sh|q38_calibrate.py|q38_variant_build.py|batch_'` and `flock -n /data/bench/bench.lock true`.

## 4. The engine

- IQ3_S (`xXm`): `/data/build/q38-variants-20261110/r39/v/t5/combohc-build/strata`, sha256 `973b6378b957e354...`,
  engine 0.1.56.
- IQ2_XS (`xI5s4`): `/data/build/q38-variants-20261110/r41/v/t5/combohc-build/strata`, sha256 `55c338580b652ac5...`:
  `r39` + `mirror-read` + `mtp-sl-iq4xs` (the drafter's shortlist over an IQ4_XS head). IQ3_S on `r41` gives the same
  answer as on `r39` (checked, section 27).
- Built by `q38_variant_build.py r39 <patches>` (in `/data/build/q38-iq3s-rebuild-20261110`) with 45 opt-in patches.
  The patch code is in `ps5/q38_variant_patches.py` and `ps5/n12-exact/exact_patch.py`; the list is in
  `/data/build/q38-variants-20261110/r39/variant.json`. Each patch does nothing unless its environment variable is set.
- `r40` = `r39` + `mirror-read` (`STRATA_PS5_MIRROR`: a copy of `experts.bin` on a second drive, section 24). Built
  and checked, not served.

## 5. The configs

`xI5s4.json` is `xXm.json` with these differences only:

| Setting | `xXm` (IQ3_S) | `xI5s4` (IQ2_XS) | Why |
| --- | --- | --- | --- |
| `exe` | `r39` | `r41` | `r39` refuses `STRATA_PS5_MTP_SL` with IQ2_XS's IQ4_XS head; `r41` reads it in place (sections 26-27) |
| `--pack`, `--native`, `--ple-gguf`, `tokenizer` | the IQ3_S files | the IQ2_XS files | |
| `model_name` | `qwen3.8-flash-next-iq3_s-ps5` | `qwen3.8-flash-next-iq2_xs-ps5` | |
| `STRATA_PS5_HOT_MAX_MIB`, `STRATA_PS5_DECODE_HOT_MIB` | 4096 | 4608 | the smaller experts leave RAM over at 4,096; the adaptive sizing takes ~4,250 (batch I3: −1.7% bytes) |
| `--spec`, `--draft-cap` | 3, 3 | 4, 4 | with the shortlist drafter, 4-token drafts give +1.9% code, +1.6% decode, −1.1% thinking (four seeds, batch I6) |

The first IQ2_XS config, `xI2b` (31.68 t/s decode, section 25), ran on `r39` without `STRATA_PS5_MTP_SL` and with
`STRATA_PS5_EMBED_COMPACT_ROWS=49472`; with `STRATA_MTP_FULL_HEAD=1` its drafter read the whole 338 MB head every step
(5.1 ms of draft per window instead of 3.8).

What the main settings do (both configs):

| Group | Settings | What they do |
| --- | --- | --- |
| Exact mode | `STRATA_ROUTE_TAIL_SKIP=0`, no expert cap | every routed expert of every token is computed |
| Context and K/V | `--max-context 131072`, `--kv k8v4`, `--kv-resident 4096`, `STRATA_KV_HOST_LAZY=1` (+ `_INIT 4096`, `_STEP 2048`, `_TRIM 1`), `STRATA_PS5_KV_DIRECT=1`, `STRATA_PS5_POOLED_LAZY=1` | 128K context; K/V in 8/4 bits, 4,096 cells in GPU memory, the rest in pinned RAM that grows with the conversation in 2K-cell steps; the attention reads the host copy directly; the pooled indexer keys are a lazy host copy |
| Expert RAM cache | `--resident-budget-gib 3.4`, `--expert-profile .../expert-profile.bin`, `STRATA_PS5_HOT_ADAPT=1`, `STRATA_PS5_HOT_ADAPTIVE=1`, `STRATA_PS5_HOT_MAX_MIB=4096`, `STRATA_PS5_DECODE_HOT_MIB=4096` (IQ2_XS: 4608), `STRATA_PS5_HOT_FLOOR_MIB=640`, `STRATA_PS5_HOT_GTT_LIMIT_MIB=9000` | 3.4 GiB of experts page-locked by profile rank, plus a decode-only "hot extension" sized to what fits after the K/V, keeping at least 640 MiB (832 with the margins) free, at most 4,096 MiB (IQ2_XS: 4,608) |
| Memory guard | `STRATA_PS5_GTT_LIMIT_MIB=7150` | GPU memory plus the extension stay under the device's 7,218 MiB; **never raise 7150** (it also gates long prompts) |
| RAM savings | `STRATA_PS5_HC12=1`, `STRATA_PS5_DENSE_ARENA=1`, `STRATA_PS5_EMBED_COMPACT=1`, `STRATA_PS5_MTP_KEEP=.../mtp_keep_mix256.txt` | hyper-connection weights in a lossless 12-bit form (1,200 → 930 MiB); dense matrices in one allocation; the embedding table as rows on demand; the drafter keeps its 256 most used experts |
| SSD reads | `STRATA_PS5_DEMAND_DIRECT_IO=1` (+ other `DEMAND_*`), `--mmap-experts`, `STRATA_UNBUFFERED_LOAD=1`, `STRATA_STAGER_THREADS=16` | missing experts are read with O_DIRECT straight into cache slots |
| Read-ahead | `STRATA_PS5_PRED_AHEAD=8`, `_RULE=rank4`, `STRATA_PS5_PRED_AHEAD_LATE=2`, `STRATA_PS5_BONUS_AHEAD=6` | while the GPU works on a layer, the next layer's predicted experts (ranks 0-4, 8 reads, then 2 late ones) are read; 6 reads of the bonus token's layer-0 experts during the draft |
| Drafting | `--draft mtp`, `--mtp /data/models/q38-spec-assets/native-mtp/rt`, `--mtp-q4 all`, `--spec 3`, `--draft-cap 3` (IQ2_XS: 4, 4), `--spec-min-p 0.6`, `STRATA_SPEC_COUPLED=1`, `STRATA_PS5_MTP_SL=draft_vocab_en32.bin` | the model's own MTP layer drafts up to 3 (IQ2_XS: 4) tokens per window over a 33,088-token shortlist plus 8,192 slots for the request's own tokens, read in place from the output head; sampled requests draft with the target's random stream, so the answer does not depend on the drafts |
| Prefill | `--prefill 2048`, `STRATA_PREFILL_LAYER_MAJOR=1`, `STRATA_STAGER_RING=128`, `STRATA_PREFILL_LM_*` | 2,048-token chunks; long prompts take the layer-major path (64K and 120K prompts at ~400 t/s on IQ3_S) |
| Logging | `STRATA_DECODE_TIMING=1`, `STRATA_PREFILL_TIMING=1`, `--stats` | the `decode timing` and `prefill timing` lines in the engine log |

Names with `IQ3S` in them (`STRATA_PS5_IQ3S_PHASE`, `_STAGE2`, `_LM`, `_LARGE_HOT`) only check the model's shape (48
layers, 512 experts), so they apply to IQ2_XS too.

## 6. Starting, stopping, switching

On the console, in `/data/build/q38-iq3s-rebuild-20261110`. Only one engine fits in RAM: stop one before starting another.

```sh
# the LAN server (0.0.0.0:8080, API key from /data/models/q38-iq3s-tune6-server/api_key)
python3 q38_serve_v2.py stop
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 \
  python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/xI5s4.json --host 0.0.0.0 --warm   # xXm.json for IQ3_S

# a local test server (127.0.0.1:8080, no key), as the benchmarks use
python3 q38_serve_v2.py start --config $PWD/xI5s4.json
python3 q38_serve_v2.py status
```

Logs: `/data/models/q38-iq3s-tune6-server/engine.log` (the engine, appended) and `server.log`. A start takes 16-19 s.

## 7. Measuring

```sh
flock -w 900 /data/bench/bench.lock python3 q38_quick_check.py LABEL --fixture p8k --tokens 1000 --seed 7
```

- The `p8k` fixture is the app's request (system prompt + "write a Snake game in one HTML file") after a reference
  block, 8,192 prompt tokens; thinking on, temperature 0.6. Run it on a freshly started server (first request).
- `checks/LABEL.json` → `summary`: `decode_tps` (all output), `reasoning_tps` (the thinking part), `code_tps` (the
  answer), `decode_mb_per_tok`, `prefill_tps`, `ttft`, `min_available`, `answer_sha256`. `checks/LABEL.engine.log`
  has the `decode timing` line (ms per window: SSD wait = `plan`, `GPU-reach wait`, `draft`).
- The M.2 varies 3-7% from run to run: compare arms interleaved in one batch, and use MB per token. An exact-mode
  change must give the control's `answer_sha256` for the same seed (IQ3_S references: s7 `23312b78`, s13 `390ef457`,
  s11 `1c7ac4fd`, s19 `07dab4a4`; IQ2_XS: s7 `38645699`, s13 `820be4d6`, s11 `1052b9e3`, s19 `c37415d5`).
- Batch scripts: `n12-exact/batch_*.sh` on the console (copies here). New configs come from
  `q38_make_config.py BASE.json NEW.json --env K=V --arg=--flag=VALUE`.
- No speed runs while a download or a large write is running.

## 8. Where the rest is

- `RESULTS.md`: every measured arm (sections 1-29); `DECODE_INVESTIGATION.md`: where the decode time goes.
- `q38_iq2xs_prepare_model.py` and `../dl_qwen38_iq2xs.py`: the IQ2_XS download and pack build (every expert compared
  with the GGUF bytes).
- `configs/`: `xXm.json` (IQ3_S), `xI5s4.json` (IQ2_XS, served), `xI4sh.json`, `xI2b.json`, `xTke.json`.
- `exact_patch.py` holds the n12 patches (`mirror-read`, `mtp-sl-iq4xs`, ...); `test_mtp_sl.hip` is the shortlist
  kernels' unit test; `batch_i2.sh` ... `batch_i6.sh` are the IQ2_XS batches, `batch_mu2.sh` the USB-copy test.
