# What else can make it faster (12 November 2026)

Investigation for the user's question after exact mode was adopted. Console `ps5@<ps5-ip>`, engine `r24`, served
config `xG.json` (exact: every routed expert computed; ring 256; header fold; `--spec 3`). Benchmark `p8k`, 1,000
tokens, thinking on, seeds 7 and 13. **M** = measured here, **E** = estimate.

## 1. Where an exact decode window goes (M, profile `n12ep`)

| Part | ms per window |
| --- | ---: |
| GPU waits for SSD reads (waitB, 36 GDN + 12 QSA layers) | **122.6** |
| GPU work (mixer, router, cached experts, just-read experts, head) | ~47 |
| draft | 3.7 |
| **window** | **174.6** (2.70 tokens) |

Each window reads 832 MB (308 MB per token). At the SSD's 6.6 GB/s that alone is 126 ms. **So even perfect overlap
caps exact decode at about 21 t/s with today's RAM cache.** 35 t/s exact would need ~150 MB per token: a cache about
3x larger than this machine's RAM allows.

## 2. Measured and ruled out

| Idea | Result |
| --- | --- |
| Internal PS5 SSD | Visible on PCI (`40:00.0` Sony CXD90062GG, class 0180, not NVMe) but **no Linux driver**; it holds the encrypted PS5 system software; and it shares one PCIe 4.0 x4 link (~7.2 GB/s) with the M.2, which already reads 6.6 GB/s. At most +5-10% even with a driver. Not touched. |
| Lossless compression of expert blobs | xz 0.993, zlib 0.990, byte entropy 0.992 of raw: **<1%** (M, 24 blobs, 47.7 MB) |
| Deeper GPU read-ahead (`STRATA_PS5_PRED_AHEAD=8`) | no gain (15.38/14.57 vs 15.32/14.86) |
| Keep cache history across requests (`STRATA_PS5_REQUEST_FREQ_RESET=0`) | no change (15.58/15.33, same MB/token) |
| Lower RAM floor for the hot extension (`STRATA_PS5_HOT_FLOOR_MIB=640`) | no change: `STRATA_PS5_HOT_ADAPT` caps the extension at 1,632 MiB anyway |
| More GPU hardware queues for prefill | no change |
| Wider or narrower verify windows | `--spec 3` best by ~2% (exact text identical for every width) |
| HIP use of the 512 MiB graphics carve-out (only 28 MB used) | HIP never allocates there on this kernel (round 1); only Vulkan can, and the SSD cannot read straight into it |

## 3. Lossless options left (exact mode), by expected gain

| # | Option | Expected (E) | Work | Risk |
| --- | --- | --- | --- | --- |
| 1 | **More SSD bandwidth over USB**: the APU's own USB 3.1 Gen2 controllers (`20:00.4` 2x Type-A, `20:00.5` Type-C) are on the APU's internal bus, not the M.2's x4 link. A fast USB NVMe drive gives ~1 GB/s per port | +2 GB/s (two drives) → **+25-30%** | engine: experts spread over several files/drives, reads issued per drive; console: fast drives | the user's Ugreen drive reads only 57-64 MB/s here and O_DIRECT fails ("Invalid input") on it: either the drive or this kernel's USB path; check the drive on a PC first |
| 2 | **Keep the SSD busy**: today it idles while the GPU computes (SSD busy ~72% of the window). Prefetch more of the next layer's misses earlier; reads for the next window's first layers during the draft | up to +37%; **+10-20%** realistic | engine (read-ahead) | none for quality |
| 3 | **More cache from the same RAM**: raise the hot-extension cap (~+400 MB at 8K-32K), embedding table read on demand (+322 MB), lossless 12-bit hyper-connection weights (+291 MB) | ~−1.1% bytes per 100 MiB → **+10-15%** | config + 2 engine patches | RAM floor at 128K must stay safe (it is sized per request) |
| 4 | **Warm cache for the thinking phase**: the 1.6 GiB hot extension is created empty after every prompt; fill it with the experts the prompt itself used most (known from the layer-major routing) | unknown; thinking phase only | engine patch | none for quality |

Combined, realistically **~20-24 t/s exact** (E). Not 35.

## 4. The near-exact frontier (M, batch F): what a measured loss would buy

No entry cap. `STRATA_ROUTE_TAIL_SKIP=R` skips an expert that every row of a window ranks R+1-th or lower (0-based rank
≥ R) unless it is in the 2-slot GPU tier. Quality = teacher-forced comparison against exact (`tfs`, 6 items, 4,659
positions).

| Setting | KL nats/token | top-1 same | Δ log-prob | decode s7 / s13 | thinking s7 / s13 | MB/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| exact (served) | 0 | 100% | 0 | 15.57 / 15.32 | 13.29 / 13.75 | 309-316 |
| skip the 10th (R=9) | 0.028 | 93.9% | −0.001 | 16.80 / 16.63 | 15.73 / 16.00 | 270 |
| skip 9th-10th (R=8) | 0.042 | 92.7% | −0.000 | 20.97 / 20.38 | 16.99 / 18.31 | 220-227 |
| skip 8th-10th (R=7) | 0.058 | 91.3% | −0.012 | 24.01 / 23.01 | 19.98 / 21.07 | 190-199 |
| old served config (cap 16 + skip 6) | 0.355 | 78% | −0.243 | 39.64 / 39.63 | 31.56 / 31.00 | 100-102 |

- Upstream Strata's own default (rank 7, but skipping only experts that are **not cached**) measured KL 0.003-0.006
  on CUDA. This engine's skip ignores the RAM cache, so it drops cached experts too. A cache-aware skip would save the
  same SSD reads (only uncached experts cost reads) at roughly a third of the KL (E: ~65% of expert uses are cache
  hits). It needs spec 07's `tail-cold-ahead` patch (the existing `STRATA_PS5_TAIL_COLD_ONLY=1` turns the read-ahead off).
- Even the heavily degraded old config reached only ~31 t/s while thinking.

## 5. Outside the constraints

- A smaller model (the repo's Qwen3.6-35B-A3B family): experts ~1/3 the size, so far more of them fit in RAM; much
  faster on this console, but a different and smaller model.

## 6. Prefill (450 target, exact arithmetic)

Done: 369 → **399 t/s** (ring 256 + header fold). Left (E): the gather copy before the expert GEMMs (−0.3-0.5 s),
the rocBLAS calls for the narrow shapes (router, shared expert, k/v: −0.4 s), the packed-FP16 expert kernel tuning
(−0.5 s), the attention kernel (−0.5 s): together about 450. A faster alternative, packed-FP16 sums in the dense
projections (relative error 8.4e-4 vs 1e-6 today), would give ~−3 s but changes the arithmetic slightly; it needs the
user's agreement after a teacher-forced measurement.
