# Native engine: what exists and what is still missing

9 November 2026. This is the gap list for running the downloaded
`qwen38-iq2-xs` model (68,026,093,024 bytes, two shards) with **our** engine,
not PS5LM.

## Current after the review repair (9 November 2026)

- **Reproducible build**: `app/strata/build_engine.sh` builds from a fresh
  cache; pins and hashes are in `app/strata/build-manifest.json`. Final
  installed eboot `3d25c260...`, 50,443,077 bytes.
- **Correct prompts/tokenizer/sampler**: the stored chat template's supported
  text subset renders exactly (thinking on/off IDs match), tokenizer parity
  is **175/175**, U64 EOS metadata is read correctly, BPE is O(n log n), and
  top-k/top-p uses the retained mass.
- **Server**: thread-per-connection, health responsive during generation
  (17–22 ms on console, <250 ms host test), 400 for stream/tools/stop/conflict,
  capacity checked before prefill, disconnect cancellation.
- **Timing**: per-request queue/encode/prefill/TTFT/decode/total/stop,
  head evaluations, dispatches, read bytes and GPU submit/wait; the UI shows
  prefill/decode rate and TTFT.
- **Prefill**: output head skipped for intermediate prompt tokens (one head
  evaluation), actual 32-token windows, layer-major; tiny-fixture windows
  1/4/8/16/32 match within 1e-3.
- **Head residency**: the 337.7 MB IQ4_XS head is two bounded resident
  segments.
- **Measured short diagnostic**: 13 prompt tokens, window 32, prefill
  7.5–8.4 s (1.5–1.7 t/s) versus 28.8 s before; 5 decode tokens at 0.43 t/s;
  21,430 dispatches, 11.79 GB model reads and 2.83 s fence wait for 18 tokens.
- **Tests**: 24/24 host CTest suites.

Not done: expert cache/global memory plan (head residency is done), GPU
command batching, the 2K/1,000-token qualification, and an independent
real-model logits comparison (local reference unavailable). Streaming and
authentication remain intentionally out of scope. The 30 decode / 350 prefill
t/s targets are not reached.

## Historical notes (pre-repair, kept for the record)

## Implemented and host-tested

| Piece | Where | State |
| --- | --- | --- |
| Bounded split-GGUF reader | `include/strata/artifact/gguf_reader.hpp`, `tools/snapshot_gguf.py` | metadata from a 16 MiB view, tensor payloads with bounded `pread` |
| Dense/expert streaming | `src/dense_compute.cpp`, `src/expert_compute.cpp`, `src/expert_stream.cpp` | all observed quant types, bounded tile/row reads |
| GDN sublayer | `src/gdn_layer_compute.cpp` | complete QKV/z/alpha/beta, recurrence, output |
| QSA sublayer | `src/qsa_layer_compute.cpp` | complete projections, RoPE, indexer, sparse attention |
| HC mixers | `src/hc_compute.cpp` | per-stream norm, low-rank gate, injection/scatter |
| MoE sublayer | `src/moe_compute.cpp` | routed + shared expert, stable top-k, grouped reads |
| PLE | `src/ple_layer_compute.cpp`, `src/ple_state.cpp` | hash n-grams, IQ4_NL gather, conv/gate recurrence |
| **Trunk orchestration** | `src/qwen4exp_session.cpp` | **new**: embedding -> 48-layer order -> final HC -> head |
| **Sampler** | `src/sampler.cpp` | **new**: greedy, temperature, top-k, top-p, deterministic |
| **Tokenizer** | `src/tokenizer.cpp` | **new**: full token/merge tables, `qwen35` split, byte BPE, specials, decode |
| **Engine glue** | `src/strata_engine.cpp` | **new**: ChatML, prompt encode, decode loop |
| **HTTP/OpenAI API** | `src/http_server.cpp` | **new**: `/health`, `/v1/models`, `/v1/chat/completions` |
| **Model mount helper** | `src/strata_mount.c` | **new**: nullfs `/mnt/ext1/...` -> `/data/strata/models` |
| **Title engine thread** | `app/strata/../strata_engine_thread.cpp` (build copy) | **new**: opens `/data`, starts RADV, loads, serves |

Host evidence:

- `ctest`: **22/22 suites pass** (session, sampler, tokenizer, HTTP, existing
  operator/storage/title suites).
- `tests/test_session.py`: a complete tiny qwen4exp fixture runs the whole
  trunk (4 layers, 3 GDN + 1 QSA, PLE, HC, MoE, final HC, head).
- `tests/test_http_server.py`: `/health`, `/v1/models` and a chat completion
  with a stub generator.
- Real tokenizer parity: **55/55 strings, 0 differences** against
  `tools/strata_tokenizer.py` on the real GGUF header, including English,
  contractions, whitespace runs, code, JSON, URLs, emoji, combining marks,
  CJK, Hangul, Arabic, Cyrillic and `<|im_start|>` / `<tool_call>`.
- `strata_mount.elf` was run on the console; `/data/strata/models` lists the
  two shards.

## Where it stops today

The engine cross-compiles for PS5 (`build-title-ple-v4/compute`), and the
Strata kit app links the engine libraries and builds a 46 MB eboot. The
UI-only variant runs at 60 fps. When the engine thread starts, it logs

```
engine thread start
data still closed; run strata_mount.elf and check etaHEN
before sceNetInit
after sceNetInit
```

and then the process exits at `VulkanCompute gpu(vk_icdGetInstanceProcAddr)`.
The UI-only app is restored on the console; the engine thread is not shipped
in the running build.

Two concrete blockers:

1. **RADV link recipe.** The kit link uses its own `ps5-pie.ld` and plain
   archives. RADV needs `PS5_Vulkan`'s `tools/radv-link.sh` recipe:
   `--whole-archive libvulkan_radeon.ps5.a`, the platform library
   (`ps5platform`, direct-memory heap, memstream), `--wrap=pthread_create/
   join/detach`, `--wrap=fclose/fflush`, and the `--defsym=name=ps5_name`
   bindings. Without that platform layer, the direct ICD entry faults before
   returning. The UI needs the `gl_api.o` split (already built as
   `libstrata_gl.a`) so its bundled RADV/PSBC does not collide with the
   engine's RADV.
2. **Title `/data` access.** The global nullfs mount exists, but the title
   sandbox still reports `/data` closed. EtaHEN did not open it for this
   title. Either add `PPSA99584` to the HEN's jailbreak allowlist, or mount the
   model at a title-visible path (`/app0/models` or the sandbox
   `download0`) instead.

## Remaining after the link

1. Load the real model once, run one fixed token, print logits.
2. Prefill the real prompt and sample the first token.
3. Point the dashboard at the engine counters (model, tokens, requests,
   tok/s) instead of the `demo snapshot`.
4. Measure the 68 GB SSD streaming path: expect seconds per token until an
   expert cache exists.

The session test is synthetic; it does not establish numerical parity or a
real-model token.

## 9 November, later: RADV now starts; console offline

The engine link now uses `PS5_Vulkan`'s `tools/radv-link.sh` recipe instead of
the plain kit link:

- `--whole-archive libvulkan_radeon.ps5.a`
- `libps5platform.a` (heap, pthread/fclose/memstream wraps, `ps5_*` libc)
- the recipe's `--wrap` and `--defsym` set, plus the app symbol map
- the GL/EGL API split in `libstrata_gl.a`

That fixed the fault. The engine thread now logs:

```
data open
before sceNetInit
after sceNetInit
vulkan: PlayStation 5 GPU (RADV NAVI21)
before engine construction
```

The remaining title-side blocker is model visibility. In the running title:

- `/data` is open.
- `/data/strata/models` (a global nullfs submount) is **not** visible.
- `/mnt/ext1`, `/app0/models`, `/mnt/ext0/strata-models`,
  `/mnt/usb0/strata-models` and `/download0/strata-models` all return
  `ENOENT`. The title's nullfs/bind mounts do not expose later submounts.

A copy to `/user/strata-models` is prepared (`src/strata_copy_model.c`), and
the engine now also checks `/user/strata-models/...`. `/user` has 115.5 GiB
free; the model needs 68.0 GB.

The console went offline during a subsequent 46 MB eboot upload and did not
come back after several minutes (ping/ARP incomplete, FTP/API/elfldr closed).
It needs a physical power-on. The last uploaded eboot may be the engine build;
the clean UI eboot is `4a1d82ac...` (25,645,725 bytes), ready to restore.

Once the console is back:

1. Power on, start etaHEN/FTP 1337.
2. Re-upload the clean UI or the engine eboot with the app closed.
3. Run `build-strata-mount/strata_copy_model.elf` (68 GB to `/user`).
4. Launch the engine build; it should pick `/user/strata-models/...`.
5. Run one fixed-token prompt, then `/health` and `/v1/chat/completions`.

## 9 November, final: the real model serves

The model now lives at `/data/strata/models/qwen38-iq2-xs/`, copied by a
payload **before** the engine title launched. A copy made after launch is not
visible because the title's `/data` view is a nullfs created at launch; a real
directory/file present before that view is visible. The `/user` mount and the
sandbox `download0` copy both failed: the title cannot see `/user`, and the
title's `download0` rejects writes after ~17 GB.

Engine thread:

```
vulkan: PlayStation 5 GPU (RADV NAVI21)
model path: /data/strata/models/qwen38-iq2-xs/...-00001-of-00002.gguf
model loaded
serving on 0.0.0.0:8080
```

First real completion (greedy, one token):

```
POST /v1/chat/completions
{"content":"Hello","finish_reason":"length",
 "usage":{"prompt_tokens":14,"completion_tokens":1,"total_tokens":15}}
HTTP 200 in 30.16 s
```

The UI remained at 60 fps (`frames=600 mean=16.68ms draws=2 shapes=544`) and
`/health` stayed `{"status":"ok","model":"strata"}`.

Remaining work:

1. Longer generations and throughput (the first token took 30 s including a
   14-token prefill; per-token cost after prefill is still to measure).
2. Sustained-load stability (several requests, memory/heap, thermal).
3. Live dashboard values instead of the `demo snapshot`.
4. The current `/data` copy leaves ~44 GiB free; a model manager should keep
   the choice explicit and reversible.
