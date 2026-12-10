# 8. Measure it

## 8.1 The standard check

Start a fresh local server (7.2), then:

```sh
cd /data/build/q38-iq3s-rebuild-20261110
mkdir -p /data/bench && touch /data/bench/bench.lock
flock -w 900 /data/bench/bench.lock \
  python3 q38_quick_check.py mytest --fixture p8k --tokens 1000 --seed 7
```

- `p8k`: the app's request ("write a Snake game in one HTML file") after a reference block, 8,192 prompt tokens,
  thinking on (medium effort), temperature 0.6.
- Run it as the **first request** of a freshly started server.
- Results: `checks/mytest.json`, key `summary`: `decode_tps` (all output), `reasoning_tps` (the thinking part),
  `code_tps` (the answer), `prefill_tps`, `ttft`, `decode_mb_per_tok` (SSD bytes per token), `min_available`,
  `answer_sha256`. `checks/mytest.engine.log` has the `decode timing` line: per window, SSD wait (`plan`), GPU wait and
  draft time.
- Other fixtures: `short`, `reason`, `p2k` … `p120k`.

## 8.2 Is the engine right? Compare the answer hash

Exact mode gives the same 1,000-token answer for a given seed, whatever the speed settings. A newly built engine must
reproduce these `answer_sha256` prefixes (`p8k`, 1,000 tokens):

| Model | seed 7 | seed 13 | seed 11 | seed 19 |
| --- | --- | --- | --- | --- |
| IQ3_S (`xXm`) | `23312b78` | `390ef457` | `1c7ac4fd` | `07dab4a4` |
| IQ2_XS (`xI5s4`) | `38645699` | `820be4d6` | `1052b9e3` | `c37415d5` |

If the hash differs, the build differs. Find out why before you compare speeds.

## 8.3 Expected numbers

Four seeds (7, 13, 11, 19) on fresh servers, 13 Nov 2026:

| | IQ2_XS `xI5s4` | IQ3_S `xXm` |
| --- | ---: | ---: |
| Decode, all output | 34.21 t/s | 19.43 t/s |
| Thinking part | 28.13 t/s | 17.28 t/s |
| Code answer | 35.05 t/s | 19.70 t/s |
| SSD bytes per output token | 133 MB | 273 MB |
| 8K prefill (time to first token) | 366 t/s (22.4 s) | 381 t/s (21.5 s) |

The M.2 varies 3-7% from run to run. To compare two settings, interleave them in one batch and look at MB per token as
well as t/s. The batch scripts that produced every number are in `console/n12-exact/batch_*.sh`; the results are in
`console/n12-exact/RESULTS.md`.

## 8.4 The drive alone

```sh
gcc -O2 -o nvme_readbench console/tools_rebuild/nvme_readbench.c -lpthread
./nvme_readbench /data/models/qwen38-iq3-s/contiguous-pack/experts.bin 50000000000 2097152 4 16
```

Random 2 MiB direct reads across the whole 50 GB file. The 1 TB DRAM-less drive here: 4.64 GB/s with 4 threads, 4.63
with 16.
