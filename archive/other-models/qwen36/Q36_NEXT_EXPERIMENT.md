# Qwen3.6-35B-A3B: next experiment

2026-11-05. This is the continuation point for the downloaded
`Qwen3.6-35B-A3B-UD-IQ2_M` model on the PS5 (gfx1013, 14.1 GiB visible RAM,
7.049 GiB HIP aperture). It is separate from the Qwen3.8 work.

## 2026-11-05 measured continuation

The safe winner is **top-4, 7 CPU workers, 128K context, prefill 128, no GPU
expert slots**. Steady state on the rebuilt engine:

| Measurement | Result |
| --- | ---: |
| Mixed prompts, median | **56.7 tok/s** |
| Mixed prompts, peak | **58.7 tok/s** |
| 104-token code prompt, median | **56.4 tok/s** |
| Quality gate | **10/10 reference, 6/6 hard probes** |

Worker sweep at top-4/128K: 12 workers `53.95`, 10 `48.95`, 8 `51.7`, 7
**`56.25`**, 6 `53.1` mixed. The old 12-worker default is no longer the best.

Other measured outcomes:

| Experiment | Result | Decision |
| --- | ---: | --- |
| Prefill 64 / 128 / 256, 7 workers | 56.0 / 56.25 / 50.05 mixed | keep 128 |
| 64K context, 7 workers | 56.45 mixed | tied; keep 128K |
| CPU pinning, primary / sibling threads | 54.7 / 49.05 mixed | rejected |
| 0.5 GiB GPU expert slots | 40.55 mixed, code collapsed | rejected |
| Top-3 routing | **63.15 mixed**, but 6/8 arithmetic probes | experimental only |

The scheduler pass added `STRATA_Q36_PREFILL_TASKS=48`: prompt chunks use 48
row tasks, decode keeps the automatic 24-task layout. Direct engine prefill was
**132.4 tok/s at 2K** and **130.5 tok/s at 8K**, against **120.7 / 125.6** for
the control. Live-server decode stayed at **56.5 mixed / 56.2 code**, with
10/10 reference and 6/6 hard probes. This is in the production config; 96
tasks was worse on decode, and host-sibling/core pinning was neutral or worse.

Top-3 is saved as `q36-iq2m-server.128k-TOPK3-7w.json`. It is fast, but it
answered `34*19` as `686` and `123+456` as `600`. Do not make it the default.
The top-4 7-worker config is the production candidate. The top-3 engine source
is opt-in; the top-4 path on the same binary was rechecked at 10/10 and 56.7
mixed.

Console artifacts: `ab-results/q36-next-sweep-20261105-165317.*`,
`ab-results/quality-topk4-newbinary.json`,
`ab-results/top3-arithmetic-20261105.json`,
`ab-results/top3-mixed-20261105.json`, and
`q36-iq2m-server.128k-TOPK4-7w.json`. The final config is
`q36-iq2m-server.128k-TOPK4-7w-pre48.json`.

## 2026-11-05 chunking pass: keep 128

The follow-up tried to raise prompt throughput by keeping a 256-token chunk on
the CPU pool (`--prefill 256 --hybrid-rows 256`). It reached **144.6-148.5
tok/s at 2K** against 135.8-137.0 for the 128-token control, but decode after
an 8K prompt collapsed to **8.4-44.0 tok/s**. A 192-token chunk reached 139.8
pp at 8K but also collapsed decode (21.4-51.2). GTT rose only 46 MiB at 256,
so this is a page-cache margin cliff. **Keep 128.**

The same run rejected:

- 12 workers for prefill: 7 `136.0`, 8 `133.0`, 10 `133.4`, 12 `121.9` 2K pp.
- Prompt tasks above 48 at chunk 128: 80 `128.6`, 128 `133.4`, 192 `130.3`.
- Forcing `STRATA_IQ256_GATHER=0/1` or `STRATA_IQ_MT_MIN=1`: neutral or worse.
- The fused top-4 router/shared-gate path: bitwise correct, no repeatable gain;
  source reverted.

The stable live result is **56.2 tok/s code, 56.4 mixed median, 58.5 peak**,
10/10 reference and 6/6 hard probes. The `59` lines in older logs were prompt
reads, not sustained decode. The optional 256 config is kept only for short
prompts and must not be used as the long-context default. Evidence:
`results/q36-next-20261105/chunking-20261105/README.md`.

## Where the model stopped

The last measured configuration used the 11.88 GB GGUF, the 9.27 GiB expert
sidecar, 128K context, `k8v4` KV, grouped-query attention, file-backed experts,
prefill 128 and the file-readahead fix.

The important result was top-4 routing:

| Configuration | Mixed-prompt median | Range |
| --- | ---: | ---: |
| top-8, readahead | 31.25 tok/s | 6.6–34.2 |
| top-4, readahead | **48.95–54.30 tok/s** | 45.5–55.1 |

Top-4 halves the expert traffic. It is still an engine test switch, not a
supported default. The original evidence was 16 probes; the continuation above
added the 10 + 6 gate, which top-4 passed.

The old 12-worker result was measured before top-4. The continuation tested
12, 10, 8, 7 and 6 workers; 7 won.

## Rule for this phase

Top-4 passed the available 10 + 6 gate. The 61-task suite is still missing, so
keep the top-8 fallback and do not describe top-4 as fully qualified.

The 61-task suite mentioned in `TOPK4_FINDING.md` is not present in this
checkout. The available gate is:

- `quality_test.py`: 10 reference tasks with exact or code-shape scoring.
- `hard_probes.py`: 6 harder probes for traps, arithmetic and constraint following.
- `tools/dgx_quality24.py`: 24 open-ended prompts for a byte-for-byte identity
  comparison between two configs.
- `strata bench run --url http://127.0.0.1:8081 --suite standard-v1`: the frozen
  12 sanity checks plus the standard speed protocol. It uses the protocol's
  thinking settings, so record it separately from the speed screens.

Use the 10 + 6 gate for the first decision. Locate or build the 61-task harness
before calling top-4 production-ready.

## Phase 0: restore Qwen3.6

Only one model may use the GPU. Stop whichever server is live first; wait
15–20 seconds before starting another.

```sh
# If the Qwen3.8 Coder server is live on 8080:
python3 /data/build/q38-coder-20261105/q38_server.py stop

# Or the original Qwen3.8 server, if that is the live one:
python3 /data/build/q38-cycle-20261104/q38_server.py stop

sleep 15
cd /data/models
cp q36-iq2m-server.FAST.json q36-iq2m-server.json
nohup ./start-q36-iq2m-server.sh > q36-server-stdout.log 2>&1 &
```

Wait for `status: ok` on `http://127.0.0.1:8081/health`, then warm it:

```sh
python3 warmup-q36.py
python3 mixed_bench.py "q36-current-top4" 3
```

The first request after a start is cold and can be 5–10x slower. Never compare a
cold request with a warm one.

## Phase 1: quality gate, top-8 vs top-4

`quality_ab.sh` now runs both the 10 reference tasks and the 6 hard probes for
each arm, then restores top-8:

```sh
cd /data/models
bash quality_ab.sh
```

It reads `q36-iq2m-server.128k-BEST.json` as the source config. If your saved
base is named differently, edit `SRC=` at the top of the script first.

Decision:

- **Keep top-4 only if** the 10 reference tasks still pass 10/10, the 6 hard
  probes do not become visibly worse, and the code answers still run.
- **Try top-6** if top-4 loses any reference task. Top-6 previously measured
  about 34 tok/s on one screen, between top-4 and top-8.
- **Use top-8** if both top-4 and top-6 fail. The default 31 tok/s path is the
  model's trained routing.

## Phase 2: worker and prefill sweep

Copy the harness to the console, then inspect it without starting anything:

```sh
scp ps5/q36_next_sweep.py ps5/ab_harness.py ps5/quality_test.py ps5/hard_probes.py \
  ps5@<ps5-ip>:/data/models/
ssh ps5@<ps5-ip> 'cd /data/models && python3 q36_next_sweep.py --plan'
```

`warmup-q36.py` and `mixed_bench.py` are already part of the working setup. If
they are missing, copy them too. The sweep imports `ab_harness.py` from the same
folder.

The default arms are top-8 and top-4 at 12, 10 and 8 workers, 128K context and
prefill 128. That is six server starts and roughly 20–35 minutes on a warm box.
Run the quality gate too:

```sh
ssh ps5@<ps5-ip> 'cd /data/models && python3 q36_next_sweep.py --quality'
```

If the quality gate fails, use top-6 for the same worker sweep:

```sh
python3 q36_next_sweep.py --topk 6 --workers 12,10,8 --quality
```

The script writes `q36-next-sweep-*.json` and `.md` under
`/data/models/ab-results/`. It restores the original `q36-iq2m-server.json` on
exit unless `--keep-last` is given.

A candidate wins only if:

1. It is faster in at least two of the three code runs and the mixed median is
   above the same-run control.
2. The answer remains valid Python and the quality gate does not regress.
3. GTT stays at or below 6,300 MiB and available RAM stays at or above 768 MiB.

## What to test next

The chunk, worker, task and CPU-kernel sweeps are done. Do not repeat them:
keep prefill 128, 7 workers, prompt tasks 48, and the existing CPU kernels.
192/256-token chunks are rejected for long prompts. The remaining useful work:

1. **Long context:** run a real needle or 32K/128K prompt on the `pre48`
   config. Short-prompt sweeps do not prove long-context decode.
2. **Quality:** locate or build the 61-task suite before calling top-4
   fully qualified; the 10 + 6 gate is only a screen.
3. **Different expert pack / kernels:** the remaining speed ceiling is the
   IQ2/IQ3 CPU codebook path. A Q2_K/Q4_K pack or new CPU kernels is a new
   experiment, not a flag. Run a full quality gate if the weights change.

## If more speed is still needed

The measured ceiling is not a flag. The IQ2/IQ3 CPU expert kernels are
codebook-bound at about 5.2 GB/s, while Q4_K/Q2_K nibble kernels run at about
21.7 GB/s. The remaining routes are:

- a smaller context (64K or 8K) or a smaller model;
- a different expert pack with Q2_K/Q4_K data and matching GPU kernels;
- 32 GB of host RAM, where the larger expert arena fits;
- new kernel work. A flag sweep alone is unlikely to move the ceiling much.

MTP on the CPU was measured at 8.6 tok/s and is rejected. Do not repeat it.

## Safety

- Keep the unchanged 6,300 MiB GTT and 768 MiB available-RAM guards.
- Serialize GPU work. Do not run the Qwen3.6 and Qwen3.8 servers together.
- Stop cleanly and wait 15–20 seconds before the next start.
- Do not reset, unload or change `amdgpu`; do not reboot or repartition.
- Preserve the original GGUF, sidecar, configs and raw JSON.

The next reliable claim should be a repeated, same-day, same-prompt comparison
with the quality gate attached, not the best single run.
