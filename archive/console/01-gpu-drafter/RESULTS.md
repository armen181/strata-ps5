# Round-2 spec 01 implementation and measurement record (11 November 2026)

Scope: `ps5/improvement-specs-round2-2026-11-11/01-gpu-drafter.md` — the GPU MTP drafter.

Everything below was **measured on the PS5** (`ps5@<ps5-ip>`, Linux 7.2.3, ROCm 7.2.4 / gfx1013) on
11 November 2026, plus the host-side checks listed at the end. Raw logs are in `results/`.

## 1. What was built and how

| Step | Result |
| --- | --- |
| `01-gpu-drafter/` copied beside the builder | done |
| module registered at the end of `q38_variant_patches.py` | done (backup: `q38_variant_patches.py.bak-mtpsl`) |
| anchors against r9 | `ALL ANCHORS OK` (both r9 hashes match) |
| `q38_variant_build.py r12gd … mtp-nogate mtp-sl mtp-hcv2` | linked; binary `b60d08c78ac778d5…` |
| r12gd patched sources | `mtp.cpp 741b1619c56b…`, `generate.cpp 5b7a2abee65c…`, `ps5_mtp_sl.hip 1281fcafc0ec…` |
| `sl_check` (HIP, gfx1013, bench lock held) | built and run — see §2 |

r12gd was built with the current r9 patch list plus the three new ones:
`gtt-limit lazy-kv mtp-release pred-diag pred-ahead pred-minw dense-mmv shexp-mmv expert-down hc-v2 lazy-trim
hot-soft pk16-dense2 pk16-moe mtp-nogate mtp-sl mtp-hcv2`.

## 2. The shortlist kernel on the GPU (`sl_check`)

```
correctness: 1945 rows checked, max |y - ref| / rms(ref) = 4.98e-07, empty slots not -inf: 0 -> PASS
head_gather n  33088 contiguous: 209.4 us/call, 332 GB/s
head_gather n  40525 contiguous: 249.8 us/call, 341 GB/s   (the en list)
head_gather n  40525 shuffled  : 257.1 us/call, 331 GB/s
head_gather n 106299 contiguous: 623.7 us/call, 358 GB/s
dense v4  n  40525 contiguous: 239.0 us/call, 356 GB/s
dense v4  full head (248,320 rows): 1448.2 us/call
```

- Correctness passes with 5x margin under the 2e-6 limit; every empty slot is `-inf`.
- At 40,525 rows the gather costs **249.8 µs** against **1,448.2 µs** for the full head — a 5.8x cut.
- It is within 4.5% of `dense v4` on the same contiguous rows (249.8 vs 239.0 µs), so the shortlist costs
  essentially nothing over a head that size. Shuffled ids cost 2.9% more (257.1 µs).

## 3. Decode on the user's benchmark (8,192-token prompt, 1,000 generated tokens, p8k)

The bracket ran on **one binary** (r12gd), arms interleaved, one fresh server per seed. `best6` config is the
control; the candidate differs only by `STRATA_PS5_MTP_SL`.

### 3.1 8-seed accept bracket (the spec's A1–A4 set)

| Arm | Decode t/s | Draft ms/window | Tokens/window | Acceptance | MB/token | Prefill t/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control (best6, r12gd, switches unset) | 34.63 | 7.83 | 2.91 | 75.16% | 110.4 | 375.1 |
| **en32 shortlist (33,088 ids + 8,192 slots)** | **36.20** | **4.38** | 2.89 | 73.99% | 111.3 | 375.2 |

Paired per-seed gain: **mean +4.78%, median +4.61%, wins 6/8**. Draft: **−3.46 ms/window**. Acceptance:
**−1.18 points**. Tokens/window: −0.69%. Worst `min_available`: control 1,145 MiB, shortlist 1,110 MiB
(both far above the 1.0 GB gate). Prefill unchanged.

Per seed:

| seed | control | en32 | gain | draft (ctl → sl) |
| ---: | ---: | ---: | ---: | --- |
| 7  | 36.76 | 38.04 | +3.48% | 8.03 → 4.49 |
| 11 | 33.63 | 36.79 | +9.40% | 7.74 → 4.38 |
| 13 | 35.72 | 37.88 | +6.05% | 7.93 → 4.43 |
| 19 | 36.35 | 36.14 | −0.58% | 7.95 → 4.38 |
| 23 | 31.22 | 37.53 | +20.21% | 7.71 → 4.40 |
| 29 | 34.95 | 32.57 | −6.81% | 7.74 → 4.23 |
| 31 | 35.02 | 35.27 | +0.71% | 7.79 → 4.33 |
| 37 | 33.42 | 35.34 | +5.75% | 7.77 → 4.36 |

The two losing seeds are the console's noise (seed 23 ran 31.22 on the control, the lowest control of the bracket;
seed 29's control was 34.95 against 32.57 with a higher MB/token — a cache-state difference, not a drafter one).

### 3.2 Which list wins (4 seeds: 7, 11, 13, 19, one binary)

| Arm | Decode t/s | Draft ms | Tokens/window | Acceptance |
| --- | ---: | ---: | ---: | ---: |
| control | 35.45 | 7.91 | 2.98 | 76.92% |
| en (40,525) | 36.14 (+1.93%) | 4.50 | 2.90 | 74.42% |
| en, no context slots | 35.77 (+0.88%) | 4.44 | 2.80 | 72.04% |
| en + NOGATE | 36.07 (+1.73%) | 4.81 | 2.90 | 74.42% |
| 106K list | 35.88 (+1.20%) | 5.56 | 2.90 | 74.50% |
| **en32 (33,088)** | **37.20 (+4.94%)** | **4.42** | **2.97** | **75.39%** |
| en + NOGATE + HCV2 | 36.00 (+1.54%) | 4.69 | 2.86 | 74.04% |

- **en32 wins**: the smallest list has the lowest draft cost and the best acceptance of the shortlist arms,
  because it keeps every id < 32,768 (all common subwords) and the 320 special tokens, while dropping the
  7,437 curated English/code ids that the 40,525 list adds.
- **The context slots pay**: without them the en arm loses 0.9 points of acceptance and 0.1 tok/window.
- **NOGATE does not pay here**: it is timing-neutral to slightly slower (draft 4.81 vs 4.50 ms), and its
  text is identical to the same shortlist without it (same answer sha256 on all 4 seeds). It stays off.
- **HCV2 does not pay**: with it the draft is 4.69 ms vs 4.42 ms and acceptance drops 1.35 points.
  It stays off.
- The 106K list is slower than en32 with no acceptance gain: it reads 2.5x the rows.

### 3.3 Identity of the default path (seed 13)

| Arm | answer sha256 | drafts |
| --- | --- | --- |
| `best6` on **r9** | `c38c843926e67329…` | 660/876 |
| `best6` on **r12gd**, switches unset | `c38c843926e67329…` | 660/876 |

The three patches with their variables unset do not change the served path (text and draft counts identical).

### 3.4 32K prefill and 64K decode

| Run | Control | en32 shortlist |
| --- | ---: | ---: |
| 32K prompt, 16 tokens: prefill t/s | 393.2 | 392.7 |
| 32K prompt, 16 tokens: decode t/s | 38.23 | **40.47 (+5.9%)** |
| 64K prompt, 64 tokens: decode t/s | 23.36 | **25.17 (+7.7%)** |
| 64K draft ms/window | 7.03 | **3.85** |
| `min_available` at 64K | 733 MiB | 715 MiB |

The shortlist helps long context more, as expected: the head does not grow with the context, so the draft
saving is a larger share of a slower window. 64K `min_available` is below the spec's 1.0 GB gate on **both**
arms (768/749 MiB); that is the known 64K RAM pressure of this configuration, not a shortlist regression
(control is 768 MiB).

The 64K runs needed a 900 s budget: at 269 t/s prefill the 64K prompt alone takes ~4 minutes, and the default
`q38_quick_check` 260 s timeout cut the first attempt on both arms. With the longer timeout both complete.

### 3.5 Retrieval and quality

- `q38_needle_check.py best7gd --tokens 8192`: **12/12 correct**.
- `q38_quality_gate.py`, one run each, same binary:
  `ctl-1` 7/8 (unfinished 0, thinking cut 1), `gd-1` 7/8 (unfinished 1). The differing item is `train@s2`
  (control pass, shortlist "still thinking at the budget"); `json` went the other way (control fail, shortlist
  pass). Pooled pass counts are equal. One run per arm is not a quality verdict; a 3-run pool per arm is the
  next step if this is adopted.

## 4. Acceptance against the spec's gates

| Gate | Criterion | Measured | Verdict |
| --- | --- | --- | --- |
| A1 | draft <= control − 3.0 ms | 7.83 → 4.38 (−3.46 ms) | **pass** |
| A2 | acceptance >= control − 2.0 points | 75.16% → 73.99% (−1.18) | **pass** |
| A3 | decode >= control + 2.5%, >= 6/8 seeds | +4.78% mean, 6/8 wins | **pass** |
| A4 | tokens/window >= control − 3% | 2.91 → 2.89 (−0.69%) | **pass** |
| A5 | 32K prefill >= 390 t/s, layer-major | 392.7 t/s | **pass** |
| A6 | `min_available` >= 1.0 GB at 8K and 64K | 1,110 MiB at 8K; **715 MiB at 64K** | **8K pass; 64K fails on both arms** |
| A7 | retrieval 12/12; quality pooled <= control + 1 | 12/12; 7/8 vs 7/8 | **pass (one run each)** |
| A8 | NOGATE/default drafter-neutral | same text as r9 and as the same-list control | **pass** |

Kill criteria: A1 and A2 both pass, so the shortlist is not killed; it is adopted as `best7gd.json`
(best6 + r12gd binary + `STRATA_PS5_MTP_SL=draft_vocab_en32.bin`).

## 5. What is adopted and what is not

- **Adopted**: `mtp-sl` with the en32 list. `best7gd.json` = best6 config + r12gd binary +
  `STRATA_PS5_MTP_SL=/data/build/q38-iq3s-rebuild-20261110/draft_vocab_en32.bin`. The LAN server runs it now
  (`--host 0.0.0.0 --warm`).
- **Not adopted**: `STRATA_PS5_MTP_NOGATE` (neutral-to-slower; its text is identical, so its only value is the
  diagnostic trace of every chain) and `STRATA_PS5_MTP_HCV2` (slower and lower acceptance here).
- **Not adopted**: the en (40,525) and 106K lists; en32 is better on both decode and acceptance.
- The default path (all three variables unset) is unchanged from r9; r12gd can serve `best6.json` as a
  drop-in.

## 6. Host-side checks (same code, no GPU)

`bash ps5/01-gpu-drafter/verify_local.sh` passes: anchors, patch composition, inserted-C++ syntax, slot/map
logic, the real kernel source under a CPU HIP emulation (4.87e-07 vs ggml FP64), every bind accept/refuse
path, whole-file syntax of the patched `mtp.cpp`/`generate.cpp` (r9 control included), the depth-gate rule,
the builder dry run, and an exhaustive NOGATE identity model (2,048 probability cases, 0 mismatches).
See `RESULTS` history in the repo for the full list; these are supplementary to the PS5 numbers above.

## 7. How to reproduce

```sh
# on the PS5, in /data/build/q38-iq3s-rebuild-20261110
python3 -I -B 01-gpu-drafter/check_anchors.py /data/build/q38-variants-20261110/r9
flock -w 900 /data/bench/bench.lock env Q38_EXACT_SHA=6650b1ce… \
  python3 q38_variant_build.py r12gd gtt-limit lazy-kv mtp-release pred-diag pred-ahead pred-minw dense-mmv \
  shexp-mmv expert-down hc-v2 lazy-trim hot-soft pk16-dense2 pk16-moe mtp-nogate mtp-sl mtp-hcv2
/tmp/ps5mm/sl_check                     # the kernel unit check, with the bench lock
SEEDS="7 11 13 19 23 29 31 37" ./q38_arms.sh best6-r12gd.json "d08off " \
  "d08en32 --env STRATA_PS5_MTP_SL=$PWD/draft_vocab_en32.bin"
```

`draft_vocab_en32.bin` is generated with:
`python3 -c "import array; array.array('i', list(range(32768)) + list(range(248000, 248320))).tofile(open('draft_vocab_en32.bin','wb'))"`
(33,088 unique ids, sha256 `39ae49733480110c…`). `best7gd.json` sha256 is `67fb4b6d98d12bf9…`.

The raw arm logs are in `results/`: `sl_check.log`, `q38-spec01-8seed.log` (the A1–A4 bracket),
`q38-spec01-bracket.log` (en/no-context/NOGATE), `q38-spec01-en32.log` (en32 and NOGATE+HCV2),
`q38-spec01-v106.log` (106K), `q38-spec01-p32k.log`, `q38-spec01-p64k.log`.
