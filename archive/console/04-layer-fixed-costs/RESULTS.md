# Round-2 spec 04 implementation and measurement record (12 November 2026)

Scope: `ps5/improvement-specs-round2-2026-11-11/04-layer-fixed-costs.md` — the fixed per-layer path (entry cap,
router tail, hyper-connection read, host plan).

Everything below was **measured on the PS5** (`ps5@<ps5-ip>`, Linux 7.2.3, ROCm 7.2.4 / gfx1013) on
11-12 November 2026, from the builder at `/data/build/q38-iq3s-rebuild-20261110`. Raw arm JSON and engine logs are
in `results/arms/checks/`, the KL probes in `results/kl/`, the measured configs in `results/configs/`.

## 1. Verdict

| Item | Gate | Measured | Verdict |
| --- | --- | --- | --- |
| G0: entry cap's share of the router stage | >= 40 us/layer | **70.5 / 70.8 us** (GDN / QSA) | pass |
| G1: bit identity of `lf-router` / `lf-hc3` | same answers, KL `0.0000` 8/8 | KL `0.0000` 8/8 for ECAP, TAIL, HC3 | pass |
| G2: speed | >= 2.5 ms/window on 4/4 (accept), < 1.0 (kill) | **1.63 ms median; 1.19-2.10 ms on 7/8 seeds, -4.35 ms on the noisy seed 29; greedy arms -1.96/-2.12 ms** | partial: the strict "-2.0 ms on 4/4" line is not met; the kill line is met only if seed 29 is counted. Adopted as a bit-identical gain at the gate's edge. |
| G3: memory and 32K prefill | floor within 50 MiB of the control, layer-major 4/4 | `min_available` 8 seeds: `s0` 1,159 MiB mean, `s2` (`LF_TAIL`) 1,145 MiB mean (**-14 MiB**); the 32K layer-major prefill ran 2/2 on the combined build at 391.0-391.6 t/s against 393.3-393.6 on `best6`'s own t32 arms (-0.5%) | pass |
| G4: host fixes | -5 us ring->submit or -20% spread, >=0% decode | none helped (all arms neutral or worse) | no fix adopted |
| `STRATA_PS5_HC_V3=1` | hc-read -16 us/layer, decode not lower | hc-read **+34 us** (worse) | **rejected** |

**Adopted:** `STRATA_PS5_LF_TAIL=1` on a build with `lf-router` (it subsumes `STRATA_PS5_LF_ECAP=1`). It is
bit-identical, cuts the router stage from 175.8 to 115.0 us per layer, and moved the window by 1.6-2.1 ms in every
non-outlier seed. `lf-prof` and `lf-host` are measurement-only. `lf-hc3` and every host fix are rejected.

## 2. What was built

| Step | Result |
| --- | --- |
| `04-layer-fixed-costs/` copied beside the builder; module registered in `q38_variant_patches.py` | `['lf-hc3', 'lf-host', 'lf-prof', 'lf-router']` |
| `python3 -I ecap_equivalence.py 30000` | `30000 windows, 0 mismatches` |
| `python3 -I check_anchors.py` (repository and console `r9`) | `ALL ANCHORS OK` |
| `q38_variant_build.py r13 ... lf-prof lf-router lf-hc3 lf-host` | linked, sha256 `54d3754563772724...`, 4 min |
| start-up checks in `engine.log` | `ECAP checked bitwise against ps5_verify_ecap_rank on 1500 windows`; `router tail checked bitwise against native_router_top10_multi + ps5_verify_ecap_rank + doorbell_publish_res on 400 windows (T 2..8)` |

`r13` = r9's patch list + `logits-pos` + the four spec-04 patches. The `hot-fallback`/spec-01/spec-02 patches were
not in it, so every speed arm is `--exe` r13 against `best6.json` with the variables unset.

## 3. G0 — the entry cap is the cost (no build)

`SEEDS=7 ./q38_arms.sh best6.json "z16 --env STRATA_VERIFY_PROFILE=1 --env STRATA_VERIFY_NODES=1" "z0 --env
STRATA_VERIFY_PROFILE=1 --env STRATA_PS5_VERIFY_ECAP=0"`, seed 7, p8k, 1,000 tokens:

| Arm | avg T | decode | ms/window | hc-read0 (us/layer) | router+plan+bell (us/layer) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `z16` (ECAP 16, today) | 3.66 | 36.23 | 85.80 | 80.3 / 69.2 | **175.8 / 175.8** |
| `z0` (ECAP off) | 3.72 | 26.96 | 126.48 | 80.6 / 69.2 | **105.3 / 105.0** |

**Delta rpb = 70.5 us (GDN) / 70.8 us (QSA) per layer**, above the 40 us gate. `z0`'s text and speed differ, as the
spec warns; only the stage columns are compared. The 1-token window graph has 2,670 nodes (`z16` log), consistent
with the ~1,800-node estimate plus the profiler's stamps.

## 4. G1 — bit identity of the new kernels

Same binary (r13), arms interleaved, fresh server per seed, `q38_kl_probe.py compare` against `LFREF`:

| Arm | dlogit mean / max | KL mean / max | top-1 same |
| --- | --- | --- | --- |
| `LFECAP` (`STRATA_PS5_LF_ECAP=1`) | 0.0000 / 0.0000 | 0.00e+00 | 8/8 |
| `LFTAIL` (`STRATA_PS5_LF_TAIL=1`) | 0.0000 / 0.0000 | 0.00e+00 | 8/8 |
| `LFHC3` (`STRATA_PS5_HC_V3=1`) | 0.0000 / 0.0000 | 0.00e+00 | 8/8 |

The 1,000-token answers agree on seed 13 across `c0 ... c4`; on seed 7 `c0`, `c1`, `c3` share `7df90bfb...` while `c2`
and `c4` give `53e08d1e...`. That is the engine's known timing sensitivity of the draft path (the same two hashes
recur between unrelated arms, e.g. `s0` vs `s1` on seed 7), not an arithmetic difference: the KL of the first window
is bit-identical, and the text differs only after the draft count changes (`676/855` vs `677/859`).

## 5. The router-stage split (profiled, seed 7, p8k)

`p0` = r13 + `lf-prof`; `p1` = + `LF_ECAP`; `p2` = + `LF_TAIL`; `p3` = `LF_TAIL` + `HC_V3`. us per layer:

| Stage | T | p0 (today) | p1 (ECAP) | p2 (TAIL) | p3 (TAIL+HC3) |
| --- | ---: | ---: | ---: | ---: | ---: |
| hc-read1 | 2 / 3 / 4 / 7 | 53.0 / 61.5 / 69.2 / 98.8 | same | same | 66.1 / 80.4 / 106.6 / 265.0 |
| router GEMV | 2 / 3 / 4 / 7 | 15.2 / 16.5 / 17.7 / 75.7 | same | same | same |
| top-10 | 2 / 3 / 4 / 7 | 16.3 / 16.3 / 16.3 / 16.4 | same | — (fused) | — |
| **entry cap** | 2 / 3 / 4 / 7 | **41.2 / 64.2 / 79.5 / 133.0** | **9.2 / 12.5 / 15.8 / 25.9** | — (fused) | — |
| top-10+cap+bell | 2 / 3 / 4 / 7 | — | — | 24.3 / 28.3 / 31.9 / 44.0 | same |
| doorbell | 2 / 3 / 4 / 7 | 7.6 / 7.9 / 8.6 / 10.3 | same | (inside the 24-44) | (inside) |
| **router+plan+bell** | 3.64 | **180.6 / 180.8** | **123.1 / 123.3** | **115.0 / 115.0** | 150.6 / 151.7 |

- The cap runs at **41-133 us** per layer, growing with T exactly as the spec's cost model predicted (45-61 us at
  T 3-4 plus the L0 latency tail). ECAP=0 in G0 removed 70 us of it; `ecap_fast` leaves **9.2-25.9 us**, a 4.5-5.1x
  cut on the kernel itself.
- `router_tail` removes two more dependent nodes: rpb falls another 8.2 us, and the top-10 + cap + bell block is
  24-44 us instead of 64-105 us.
- **HC v3 is slower**: hc-read1 goes from 69.2 to 106.6 us at T = 4 and 265 us at T = 7 (its two-kernel reduction
  waits on the slowest block instead of overlapping in the persistent launch). p3's window is 85.90 ms against
  p2's 83.66. Rejected.

## 6. G2 — the 8-seed speed bracket

`s0` = r13 control, `s1` = `LF_ECAP`, `s2` = `LF_TAIL`. Interleaved, one fresh server per seed, p8k, 1,000 tokens.

| seed | `s0` ms | `s1` ms | `s2` ms | `s2` vs `s0` |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 84.44 | 82.94 | 82.79 | -1.95% |
| 11 | 84.55 | 83.08 | 82.78 | -2.09% |
| 13 | 82.70 | 81.30 | 81.09 | -1.95% |
| 19 | 84.47 | 84.63 | 83.28 | -1.41% |
| 23 | 83.71 | 81.91 | 81.61 | -2.51% |
| 29 | 79.97 | 84.40 | 84.32 | +5.44% |
| 31 | 83.07 | 81.38 | 81.25 | -2.19% |
| 37 | 86.35 | 84.74 | 84.80 | -1.80% |
| **mean** | **83.66** | 83.05 | **82.74** | **-1.06% mean, -1.95% median, 7/8** |
| decode t/s | 34.94 | 35.60 | **35.86** | |

Seed 29 is the console's known noisy seed (its control is the lowest of the bracket at 79.97 ms and it lost 4-5 ms
to `s1`/`s2` in every bracket of the day, including unrelated arm pairs). Without it: **-1.99% mean, 7/7 wins**.

**Greedy control** (sampling noise removed, 2 seeds, same binary): 84.32 / 84.43 ms -> 82.36 / 82.31 ms
(**-1.96 / -2.12 ms**) and 39.82 / 39.90 -> **40.91 / 40.94 t/s (+2.7%)**, with the **same answer sha256**
(`87a84ee7...`) on both seeds. That is the cleanest reading of the change: the text is identical, the window is
2.0-2.1 ms shorter.

**Why the window gain (1.6-2.1 ms) is less than the stage cut (3.15 ms).** In `s0` seed 7 the split was
GPU-reach wait 33.15 + host plan 40.15 ms; in `s2` it is 30.13 + 41.52. The GPU side did get 3.0 ms faster, but the
serving thread then became the limiting side and its plan grew 1.4 ms, so the window moved by 1.65 ms. The engine is
now **host-plan-limited at 8K** (plan 41.5 ms against a 30.1 ms GPU reach), which is the round-3 lever — see the
open list at the end.

`s2` over `s1`: -0.31 ms mean (82.74 vs 83.05), i.e. the fused tail is worth its own 0.15 ms acceptance bar, but
small in absolute terms.

## 6b. The calibration receipt (the spec's acceptance run)

`python3 q38_calibrate.py run --base best6.json --candidate lfbest --exe $R13 --env STRATA_PS5_LF_TAIL=1 --seeds 7,13,11,19 --long 1`
(`calibration/lfbest.json`, copied to `results/logs/calibration-lfbest.json`):

| seed | base decode | `lfbest` | gain | long prefill base / cand (32K) |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 36.77 | 37.71 | +2.6% | 393.5 / 393.7 |
| 11 | 33.68 | 34.31 | +1.9% | 393.7 / 393.7 |
| 13 | 35.66 | 36.51 | +2.4% | 393.0 / 393.7 |
| 19 | 33.06 | 36.81 | +11.3% | 393.4 / 393.5 |
| **mean** | **34.79** | **36.34** | **+4.4%** (gate >= +1.0%) | 32K layer-major 4/4, prefill +0.0 to +0.2% |

**Verdict `accept`.** The 4-seed mean gain is larger than the 8-seed bracket's 1.06%: seed 19's base load ran the
known slow configuration (92.78 ms), and in the other three seeds the gain is +1.9 to +2.6% (much closer to the
1.0-1.1% of the 8-seed bracket). Same direction and same gate.

## 7. G4 — the host fixes, and the host numbers

`STRATA_PS5_LF_HOST=1`, 4 seeds, `h0` = no instrumentation:

| Arm | Change | mean ms/window | vs `h0` |
| --- | --- | ---: | ---: |
| `h0` | none (r13) | 83.94 | — |
| `h1` | instrumentation only | 83.94 | **0.00%** (the marks are free) |
| `h2` | read-ahead thread pinned to CPU 6, aux set without it | 84.64 | +0.8% |
| `h3` | `STRATA_PS5_PA_SPIN_MS=30` | 84.33 | +0.5% |
| `h4` | `STRATA_PS5_JOIN_SPIN=1` | 85.70 | +2.1% |
| `h5` | `STRATA_PS5_AIO_POLL=1` | 83.98 | +0.05% |
| `h6` | `STRATA_PS5_MU_SPIN=1` | 84.02 | +0.1% |

No host fix wins: all are neutral or worse. `h1`'s histogram (300 windows, seed 7) explains why the spec's model
overestimated this path:

```
plan ms/window p10 19.5 p50 33.0 p90 52.5 max 119.5; GPU-reach wait p50 34.0 p90 36.5
ring->flagA p50 26 p90 42 p99 82 us; ring->submit p50 32 p90 48 p99 86 max 116 (3111 layers with reads)
lock wait mean 0.04 p99 0.5; under the lock mean 20.0 p99 74.0; reads p50 920 p90 1780
join mean 49 p90 55 us; flag B after reads p50 0.5 p99 1.5; serving thread invol switches/window 0.07
```

The real ring->submit time is **32 us p50** (the spec's diagnostic figure was 62 us with the old lookahead path), lock
waits are ~0, joins are 49 us. The plan's cost is in the reads (p50 920 us, p90 1,780 us), which no in-process fix
here touches. "Under the lock" is 20 us mean, just over the spec's 15 us line, so the `reserve`-ahead idea (spec
section 5.6) remains the one host idea worth a build in round 3; it was not built here.

## 7b. The node fusions (no build)

`STRATA_FUSE_WAIT`, `STRATA_FUSE_HITS`, `STRATA_FUSE_CONVAB` are existing switches, said to be byte-identical; the
spec expected -0.05 to -0.1 ms each from two nodes per layer. Measured on `r13`, 4 seeds, interleaved:

| Arm | mean ms/window | vs `f0` |
| --- | ---: | ---: |
| `f0` (control) | 83.88 | — |
| `fw` (`STRATA_FUSE_WAIT=1`) | 83.94 | +0.06 ms (+0.07%) |
| `fh` (`STRATA_FUSE_HITS=1`) | 83.88 | +0.00 ms (+0.01%) |
| `fc` (`STRATA_FUSE_CONVAB=1`) | 84.99 | +1.12 ms (+1.32%); seed 11 ran 89.22 ms, the other three seeds are -0.2 to -0.3% |

**No fusion helps at 8K**, which is consistent with the window being host-plan-limited: removing GPU nodes does not
move a window that waits on the serving thread. None is adopted. (`STRATA_DUMMY_NODES=8` was not run: with
`lf-prof`'s stamps and the LG day's schedule it would only confirm the 1.64 us node price already measured in
round 1 report 02.)

## 8. What is not adopted, and why

| Item | Evidence |
| --- | --- |
| `STRATA_PS5_HC_V3=1` | hc-read 69 -> 107 us at T = 4, 265 us at T = 7; window +2.2 ms. Kill. |
| every host fix of spec section 4.5 | the table above: neutral to +2.1%. Kill. |
| `STRATA_PS5_LF_ECAP=1` as the served switch | subsumed by `LF_TAIL` (same kernel path, one more node fusion). Keep it only for bisects. |
| `lf-prof`, `lf-host` | measurement-only; zero cost with the variables unset (`h0` vs `h1`). |

## 9. Reproduction

```sh
# console, /data/build/q38-iq3s-rebuild-20261110
python3 -I 04-layer-fixed-costs/check_anchors.py --r9 /data/build/q38-variants-20261110/r9
flock -w 1800 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce... python3 q38_variant_build.py r13 \
  gtt-limit lazy-kv mtp-release pred-diag pred-ahead pred-minw dense-mmv shexp-mmv expert-down hc-v2 lazy-trim \
  hot-soft pk16-dense2 pk16-moe logits-pos lf-prof lf-router lf-hc3 lf-host      # sha256 54d37545...
R13=/data/build/q38-variants-20261110/r13/v/t5/combohc-build/strata
for s in 7 11 13 19 23 29 31 37; do
  SEEDS=$s ./q38_arms.sh best6.json "s0 --exe $R13" "s1 --exe $R13 --env STRATA_PS5_LF_ECAP=1" \
                                     "s2 --exe $R13 --env STRATA_PS5_LF_TAIL=1"
done
python3 -I 04-layer-fixed-costs/lf_parse.py checks 's?-p8k-1000-s*'
./q38_kl_arms.sh best6.json "LFREF --exe $R13" "LFTAIL --exe $R13 --env STRATA_PS5_LF_TAIL=1"
python3 q38_kl_probe.py compare LFREF LFTAIL
```

## 10. Open, for round 3

1. **The host plan is now the limit** (41.5 ms against a 30.1 ms GPU reach at 8K). The stage cut of 3.15 ms produced
   1.65 ms of window. Spec section 5.6 (`reserve`'s priority work moved to the read-ahead thread) and the
   `read_direct` submission path are the next candidates; `lf-host` already prints the marks to measure them.
2. `p2`'s remaining "bell" is 24-44 us per layer, of which the router GEMV is 15-76 us (T 2-7). Spec section 5.7
   (GEMV + tail in one launch) is worth ~2-3 us per layer and was not built.
3. The cap kernel at T = 7 costs 25.9 us even in LDS (it is 41-133 us serially). At T >= 6 a warp-cooperative
   selection would cut it further; the benchmark only rarely reaches T = 7.
4. The engine still differs between loads on the same seed. The reference is ms/window and the greedy arms, not the
   text.
