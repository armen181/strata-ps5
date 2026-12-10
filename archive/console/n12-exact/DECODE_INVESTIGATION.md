# Faster decode without skipping experts (12 November 2026)

The user's question after prefill reached ~400 t/s: what can make **decode** faster with no loss of quality (every
routed expert computed, no tail skip, no expert cap). Console `ps5@<ps5-ip>` (PS5 Linux, gfx1013, one DRAM-less
1 TB M.2), Qwen3.8-Flash-Next IQ3_S, 128K context, `p8k` (8,192-token prompt, 1,000 new tokens, thinking on), seeds
7 and 13. **M** = measured, **E** = estimate. Raw numbers: `RESULTS.md` sections 6-14. Patches: `exact_patch.py`.

## 1. Where the time goes (M)

- A decode window verifies ~2.9 tokens and keeps 2.70. It needs ~22 distinct experts per layer; ~66% are in RAM, so
  it reads **~800-830 MB from the SSD** (290-300 MB per token).
- The drive can stream **6.6 GB/s** of random 2 MB reads over the whole 50 GB expert file, once 4 or more reads are
  in flight (`ssdbench`, today). Decode got **4.7-4.8 GB/s** out of it.
- Why, measured with an in-flight probe (every ~2 µs, 20 s of the thinking phase):
  - the drive was **idle 18% of the time**: one ~0.6 ms gap per layer, while the GPU finishes a layer and routes the
    next one, before that layer's misses are known;
  - while busy it averaged 5.7-5.8 GB/s: each layer's reads are issued together and waited for together, and the
    queue drains at the end of each batch (8 reads as one batch: 5.5 GB/s).
- The GPU's next-layer prediction (read-ahead) covered only ~17% of the misses. Its candidates (each row's top 3)
  are 87-98% right but mostly already in RAM. The misses sit at ranks 4-10.

## 2. What was changed (M, exact: identical answers in every arm)

| Change | Effect |
| --- | --- |
| Read-ahead of rank 0-4 predictions, 8 reads per layer (`STRATA_PS5_PRED_AHEAD=8`, `_RULE=rank4`) | decode +3.5%, thinking +5.6% (two-seed means); SSD busy 82% → 89%; +5.5% bytes |
| **+ 2 late reads per layer** (patch `pred-late`, `STRATA_PS5_PRED_AHEAD_LATE=2`: when the layer's own reads land, the next most-voted predicted experts fill the drive's idle gap) | **decode +4.7% (16.87 vs 16.11 t/s), thinking +10.3% (15.35 vs 13.92)** against the control in the same interleaved batch; SSD busy 95%; +8.8% bytes |
| Prefill ring 128 instead of 256 (`STRATA_STAGER_RING=128`) | 64K prompts keep the layer-major path (406 t/s instead of 217); 8K prefill unchanged (395) |
| **Dense matrices in one allocation** (patch `dense-arena`) + **hot-extension cap lifted** (patch `hot-cap`) + RAM floor 768 MiB | the decode-only cache grows from ~2,030 to ~2,270 MiB; SSD reads 323 → 313 MB/token; +4.6% decode against floor 1024 |

More reads per layer with the same rule change little (12 reads, patch `pred-limit16`: 17.05 vs 17.10 t/s, seed 7):
the rank 0-4 list rarely holds more than 8 uncached experts.

**Best now (`xP768`, engine `r30`, batch P):** decode **17.60 t/s** (17.68 / 17.51), thinking **15.61** (15.27 / 15.94),
code 17.97 / 17.67, prefill 8K **396 t/s** (TTFT 20.9 s), 64K **406 t/s** (layer-major, lowest free RAM 735 MiB). This
morning's exact config (`xG`): 15.57 / 15.32 decode, 13.29 / 13.75 thinking.

**RAM against SSD reads (batch P):** keeping 1,216 → 960 MiB free in decode gives the cache ~240 MiB more, −3% SSD
bytes and +4.6% decode. Below 960 MiB nothing more is gained: the adaptive sizing keeps device memory plus the
extension under `STRATA_PS5_GTT_LIMIT_MIB` (7,150), which caps the extension at 2,298 MiB; lower floors only give up
safety margin. No swapping and < 40 ms of memory stalls per run at any point.

Tried and rejected (exact, measured): reading every predicted expert (68% of those reads used, +25% bytes: −5 to −9%),
the same issued after the layer's own reads (−9%), weight ≥ 0.10 rule (+1%), cost-aware draft window up to 4
(`STRATA_SPEC_COST=1`: −3% decode, −5% thinking). Earlier today: deeper read-ahead with the old rule, cache policies,
request history, more GPU queues, the internal SSD, compression, USB storage.

**Rule of thumb from these runs** (fits all four seed-7 arms within 0.7 ms): a read-ahead read that is used saves
0.29 ms of a window, one that is not used costs 0.54 ms. A candidate is worth reading only above ~65% precision.

## 2b. Toward 20 t/s (batches Q-T, user request 21:15)

| Change (all opt-in, exact answers) | Measured |
| --- | --- |
| Late reads triggered by the drive's queue depth (`pred-late-qd`) | −2.2% to −2.6% (competes with the layer's own reads): rejected |
| Late reads from a second thread (`pred-late-thread`) | −1.6% (2 reads) / −9.1% (4): timely late reads are only ~55-60% right: rejected |
| Windows of up to 4 drafts (`--spec 4`) | −0.5% decode / +0.6% thinking: rejected |
| Layer-0 cache boost (`early-boost`) | −1.5%: rejected |
| Hot extension's own GTT line (`hot-gtt`) + RAM floor 640 | +113-230 MiB of cache within the RAM floor; the prompt guard keeps 7,150 |
| **Drafter keeps its 320 most-used experts** (`mtp-keep`, profile from `STRATA_PS5_MTP_HIST=1`) | **+4.5%: 18.10 t/s** (control 17.32 in the same batch); 253 MiB to the cache; acceptance unchanged |
| Compact embedding table (`embed-compact`: shortlist + rows on demand) | v1 lowered draft acceptance (missing drafter hooks); fixed: acceptance normal, 171 MiB to the cache |
| **Both RAM savings (`xTke`)** | **18.33 t/s decode** (control 17.84 in the same batch), 295 MB/token (−4.1%), hot extension 2,847 MiB |
| … and the long prompts | 64K prefill 406.6 t/s; **120K prefill 400.9 t/s** (was ~210: the freed RAM lets it use the layer-major path); lowest free RAM 651 MiB at 120K |
| **13 Nov, batch U:** pooled indexer keys as a lazy host copy (`pooled-lazy`, 192 MiB sized for 128K) + `--kv-resident 4096` (attention reads the host K/V) + 16K dynamic embedding rows + drafter keeps 256 | **18.90 t/s decode** (control 18.40 in the same batch), thinking 16.59 (15.77), 286 MB/token (−3.2%), hot extension ~3,210 MiB (+360) |
| **13 Nov, batch V:** the 192 hyper-connection projections in a lossless 12-bit form (`hc12`: 1,200 → 930 MiB, 0.96% of blocks verbatim; decode checked bit for bit at load and the 12-bit read against the bf16 read at start) | **19.16 t/s decode** (control 18.76 in the same batch), thinking 16.70 (16.44), 279 MB/token (−2.2%); 64K / 120K prefill 400 / 397 t/s, layer-major |
| 13 Nov, batch W-Z: the 12-bit read's decode in pairs (`r38`), K/V and pooled keys in 2K-cell steps, `--spec-min-p 0.6` | **19.35 t/s** (`xZh`; the 12-bit read now ~0.6 ms a window slower than bf16 instead of ~1.85); 0.4 / 0.7 / 0.8 and 3 late reads not better |
| 13 Nov, batch AA: the bonus token's layer-0 experts read during the draft (`bonus-ahead`, 6 reads) | **19.40 t/s** (control 19.22), ~2.5 more read-ahead reads per window at the same precision |
| 13 Nov, batch X: the drafter keep set from four prompts (code and prose) | same acceptance on code, more on prose (531 vs 523 drafts on `reason` s29): adopted (`xXm`) |

## 3. The ceiling

At 6.6 GB/s with every read overlapped, ~820 MB per window takes ~125 ms: about **21-22 t/s** for exact decode with
today's RAM cache, less in the thinking phase (fewer tokens per window). **35 t/s in thinking mode needs about half
the bytes per token**, i.e. roughly twice the RAM for experts or a second fast drive. Without either it is not
reachable while every expert is computed.

## 4. What was done, and what is left (software only, exact)

| # | Option | Expected (E) | Measured (M) |
| --- | --- | --- | --- |
| 1 | Dense matrices in one allocation (`dense-arena`) | +2% | 214 MiB freed; part of batch P's +4.6% |
| 2 | Late read-ahead (`pred-late`) | 0 to +3% | +4.7% decode, +10.3% thinking |
| 3 | Embedding table: shortlist + rows on demand (`embed-compact`, 16K dynamic rows) | +2.5% | 171 + 64 MiB to the cache |
| 4 | Lossless 12-bit hyper-connection weights (`hc12`) | +2.8% | 270 MiB to the cache, +2.1% (batch V); the pair decode (`r38`) +1.7% more |
| 5 | Drafter's experts: the 256 most used kept (`mtp-keep`, mixed profile) | ~+5% | 338 MiB to the cache; acceptance unchanged on code |
| 6 | The next window's first layer during the draft (`bonus-ahead`) | +2-3% | +0.9% (only the bonus token's experts can be predicted that early) |
| 7 | Pooled indexer keys sized to the context (`pooled-lazy`), `--kv-resident 4096`, 2K-cell K/V steps | +2% | ~220 MiB to the cache at an 8K prompt |
| 8 | Draft threshold `--spec-min-p 0.6` | — | +0.7% (fewer rejected drafts) |
| 9 | A copy of `experts.bin` on a USB drive (`mirror-read`, engine `r40`) | +10-15% with a ~0.9 GB/s drive | correct (identical answers with forced USB reads); the 64 GB drive reads 0.09 GB/s: no gain; the 1 TB drive not yet measured (RESULTS.md section 24) |

Left, each small: the drafter's Q8_0 originals beside its Q4_0 copies (~50 MiB; the prompt path still reads four of
them), the routers in the 12-bit form (~27 MiB; their kernels would need the decode), the verifier sized for 4-token
windows instead of 8 (~25 MiB). The read-ahead's waste (~40 unused reads, ~80 MB per window) is the largest
remaining lever, but every rule tried that reads less also reads too late (sections 2, 2b).

## 5. A smaller quantization instead: IQ2_XS (13 Nov, user request)

Same exact-mode engine and benchmark, the model's IQ2_XS file (2.50 bits per weight; 70.5% of IQ3_S's expert bytes,
so 1.55x as many experts fit in the same RAM): decode **31.68 t/s**, thinking **26.79**, code 32.35, 138 MB per token
(four seeds; `xXm` on IQ3_S in the same batch: 19.43 / 17.28 / 19.70, 273 MB per token). Every routed expert is still
computed, but it is a lower-precision model: its answers differ from IQ3_S's, and the model card scores it 89.16
against 93.26 (task average). The SSD wait fell from 103 to 45 ms per window, so the GPU (27 ms) and the draft (5 ms) are
now ~40% of it. Served on the LAN since 13 Nov 10:20. RESULTS.md section 25.

Then (RESULTS.md sections 26-29): the drafter's shortlist over IQ2_XS's IQ4_XS head (patch `mtp-sl-iq4xs`, engine
`r41`: the drafter had been reading the whole 338 MB head every step), a 4,608 MiB hot-extension cap and 4-token
drafts: **34.21 decode / 28.13 thinking / 35.05 code** (`xI5s4`, four seeds, same answers), served since 11:37. The
fastest settings for both models, and what would go further: `SETUP.md` section 2.
