# 15-upstream: speed and robustness patches from upstream Strata and project-maya (1 Dec 2026)

**Status: written, not built, not run.** They are ported from a survey of upstream Strata (`main` at `8db8753d5`,
v0.2.23, and its 745 open pull requests) and project-maya (`3ab51d48`, v1.1.88, MIT). Nothing here was compiled with
ROCm or run on the PS5. What was checked on a PC is listed at the end.

Engine variant **`r42`** = `r41` + the 16 patches below (`../variants/r42.txt`, 63 patches). Every change of behaviour
is off unless its variable is set, so `r42` with nothing set should give `r41`'s answers. The exceptions are three
kernel changes that give the same integers by construction, and two fixes that cannot change output.

Estimated gains are from reading code and our measurements (`../n12-exact/RESULTS.md`); none was measured. Decode
is SSD-bound (IQ2_XS: 47-58 ms of an 85-97 ms window wait for the SSD), so no single patch here is large.

## The patches

| Patch | Switch (default) | What | Source | Expected | Risk |
| --- | --- | --- | --- | --- | --- |
| `iq-fast-sign` | always on in r42 | i-quant sign expansion with 3 integer ops instead of the `__vcmpne4`/`__vsub4` emulation (IQ2_XXS/XS/S, IQ3_XXS/S: vec_dot, EXPDEC `Split<>` loaders, `DotG`) | upstream `750cbf0db`, PR #7353, Maya `ik2_kernels.cu` | ~0.5% now; more once the SSD wait shrinks | low: `kernels/test_iq_sign.hip` checks every grid word x sign byte |
| `iq-mul24` | always on | sub-block scale multiplies as `__mul24` (full rate) | PR #7353 | small | low: exact for \|a\| < 2^23 (max is 253,952), tested |
| `sampler-u8` | always on | eight loads in flight in the greedy sampler | PR #5033 | small | low: `kernels/test_sampler_u8.hip` |
| `mb-argmax` | `STRATA_MULTI_BLOCK_ARGMAX=1` | upstream's multi-block greedy pick, opened to wave32 HIP | PR #7290 | <0.3 ms/window | the last-block handshake never ran on gfx10 |
| `qsa-rows8` | `STRATA_PS5_QSA_ROWS_MAX=5..8` (4) | 5-row windows (IQ2_XS `--spec 4`) take the fast QSA rows kernel | PR #3233 (a) | <0.5% | low; start with 5 |
| `gdn-lds` | `STRATA_PS5_GDN_LDS=1` | GDN step kernel with an LDS-only barrier and register prefetch | PR #3226 | <0.5 ms/window | inline-asm barrier never ran on gfx10.1: hashes decide |
| `spec-pcum` | `STRATA_SPEC_PCUM=base[,deep[,d0,d1]]`; `STRATA_PS5_DRAFT_MORE=N[,sure[,streak]]` | the window also ends where the drafts' probability product falls below a threshold; optional extra rows only after fully kept windows | PR #4856; Maya Hy4 `Extra` | +-2% | answers must stay (only the window length changes) |
| `verify-timeout` | `STRATA_VERIFY_TIMEOUT_S` (20) | the 20 s window timeout made configurable; host flags re-published once before giving up | upstream `53f59c064` (#5718) | robustness | low |
| `mtp-head-buf` | fix | draft-head buffer sized for the widest row type (the `xI4n` start failure) | upstream `0e091d4f9` (#5841) | robustness | low |
| `ple-beat` | fix | the direct PLE reader signals progress (no false 60 s watchdog) | upstream `c369e7392` (#4682) | robustness | low |
| `mmq-ids-slack` | `STRATA_PS5_MMQ_IDS_SLACK=1` | slack after the prompt MMQ row-id table | upstream `f225844d1` (#5108) | robustness (latent here) | low |
| `admit-bypass` | `STRATA_PS5_ADMIT_BYPASS=1` (+ `STRATA_PS5_SPILL_POOL` > 0, 48 suggested) | a miss scoring below its victim goes to a spill buffer, not the cache | Maya #1208 `bfd36b9c` | **~0**: our simulator on 4 IQ3_S traces: +0.00% MB/token with our score | spill buffers reused often |
| `hot-keep` | `STRATA_PS5_HOT_KEEP=1` (+ `_CHUNK_MIB` 512, `_MARGIN_MIB` 512, `_FLOOR_MIB` 1024, `_DEV_MARGIN_MIB` 256) | the hot extension is kept across requests in 512 MiB pieces, released only as far as the measured prompt needs | Maya #1432, #1311 | ~0 on p8k; faster first token and warm cache on follow-up turns | a prompt peak above what was measured |
| `blob-align` | `STRATA_PS5_BLOB_ALIGN=16384` + an aligned pack | experts start on 16 KiB boundaries; the engine refuses a pack of the wrong size | Inkling's aligned layout | <=0.33% fewer 16 KiB units on IQ3_S | needs a new 35-50 GB pack; run `cache/nvme_alignbench.c` first |
| `ra-yield` | `STRATA_PS5_RA_CHUNK_KIB=64..8192`; `_RA_YIELD=1`, `_RA_YIELD_KEEP`, `_RA_DROP` (1), `_RA_INFLIGHT` (64) | read-ahead in pieces on its own AIO context, published per expert as it lands, giving way to the layer's demand reads; stale read-ahead dropped | upstream `1f6bd2d34` (`ssd_stream_scheduler.hpp`), Maya #1019 | **-3% to +3%** (earlier read-ahead variants lost 1.6-4.5%) | mirror-read kept for every piece |
| `miss-groups` | `STRATA_PS5_MISS_GROUPS=2..4` | a layer's misses computed in up to N groups as their reads land, before the flag-B wait | upstream `proj_ready`, Maya XSTREAM | IQ2_XS -1..+1%, IQ3_S 0..+2% | every new flag rises no later than flag B; hashes check the relayout |

Config-only switches that need no patch (in the base engine): `STRATA_MTP_HIP_PRIO=1` (both models) and
`STRATA_EXP_MODE=8` (**IQ2_XS only**: with xXm's `STRATA_PS5_EXPERT_DOWN=1` it gives wrong tokens).

Diagnostic: `q38_memcheck.sh` (KFD queue-eviction time and CMA; `-- CMD` wraps a run). `batch_up1.sh` records the
eviction time of every run.

## Not done, and why

- **Lookup trust** (Maya `MAYA_DS4_LOOKUP_TRUST`): not contained (needs a draft-free round through the MTP's K/V,
  shortlist and bonus-ahead paths) and pays only with `--lookup-max-t` > 0. Try `--lookup-max-t 8` / `12` as a config.
- **Mode 8 for IQ1_M**: base mode 8 covers every other gate/up type of our packs; IQ1_M is 6 tensors; upstream's
  `3d69a1d3b` is a rewrite.
- **#7353's LDS sign-table removal**: likely slower with emulated dp4a on gfx1013, and not switchable.
- **DFlash2**: upstream itself starts MTP where experts stream (`cc3f9142e`: MTP 12-44% faster); expected negative.

## On the console

1. Copy this repository's `console/` to `/data/build/q38-iq3s-rebuild-20261110/` (it holds the new builder,
   `variants/r42.txt` and this folder).
2. `bash 15-upstream/build_r42.sh` - stops the server, runs the GPU and host unit tests (each must print PASS/ok),
   builds `/data/build/q38-variants-20261110/r42`.
3. `bash 15-upstream/batch_up1.sh iq2`, then `bash 15-upstream/batch_up1.sh iq3` - every switch alone, two seeds,
   interleaved, answer hash checked per run (MATCH/DIFF). About 50 minutes each.
4. Keep what is faster with MATCH on both seeds; then seeds 11/19 and combinations. Arms with DIFF are not exact:
   drop them.
5. Only if `cache/nvme_alignbench.c` shows a gain for 16 KiB-aligned reads: build the aligned pack with
   `cache/q38_align_pack.py` (`--dry-run` first; it never overwrites, checks free space) and A/B `blob-align`.
6. Server fixes for agent clients (#7546 `tool_choice: "none"`, #5805 tool call inside the reasoning):
   `draft/serve-fixes.patch`, for the Python server tree (`git apply --check` passes on a clean `ffa80d7`; apply it
   to `/home/ps5/Strata-0210` and to the turn overlay `/data/build/q38-turns/root`, then run
   `python3 -m unittest serve.test_tool_call_recovery_bare serve.test_ps5_tool_choice_none` there).

## Builder change

`../q38_variant_build.py` can now rebuild a patched base source whose object sits in a library the link reads
directly (`libstrata_kernels.a`, e.g. `iq_kernels.cu`, `verify_kernels.cu`, `sampler.cu`, `qsa_select.cu`,
`ple_reader.cpp`): it compiles it into `NAME/base/` and puts the object on the link line right after
`generate.cpp.o`, so the library's own member is never pulled. The old path (members of the three replaced archives)
is unchanged. `variant.json` lists these objects under `link_objects`.

## What was checked on a PC (1 Dec 2026)

- `engine/tools/check_patch_chain.py` with `variants/r42.txt`: **63 of 63 patches apply**; the agents also checked
  the four areas in different orders (all ok).
- Host compile (g++ C++20, `-Wall -Wextra`, stub HIP headers) of the merged `expert_source.cpp`, `verify.cpp`,
  `generate.cpp`, `prefill.cpp`, `ple_reader.cpp`: no errors and the same warnings as r41; `mtp.cpp` gives the same 9
  stub errors in r41 and r42 (HIP graph types missing from the stub), none new.
- Kernel files compiled for gfx1013 with the local clang and stub headers (instruction counts only).
- Unit tests that run here: `draft/test_window_rule`, `test_verify_timeout`, `test_mtp_head_row_cap`,
  `test_mmq_ids_rows` (ok); `read/test_miss_groups.py` (40,000 random layers under ASan/UBSan: PASS);
  `cache/bpt_sim_admit.py` on 4 recorded IQ3_S traces (baseline reproduces 105 MB/token).
- Not checked: any ROCm build, the GPU unit tests, any run on the console, any speed.

Each module's docstring (`up_kernels.py`, `up_draft.py`, `up_read.py`, `up_cache.py`) has the full description of
its patches, the reasoning behind the estimates and the console test steps.
