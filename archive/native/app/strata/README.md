# Strata native dashboard and engine (PS5)

The native Strata title that runs on the console: the dashboard on screen and
**our** inference engine serving the downloaded **Qwen3.8-Flash-Next IQ2_XS**
model behind an OpenAI-compatible API.

The title container is the pinned
[ps5-homebrew-ui](https://github.com/Phononenom/ps5-homebrew-ui) kit
(`bbe19054ee2e7ec069254775273aeb8846c4bd3e`); our hand-rolled title container
never started. The engine is `ps5-native`'s `Qwen4ExpSession`, tokenizer,
sampler and HTTP server, linked with the `PS5_Vulkan` RADV recipe.

The design is `strata.cpp`: six tiles for the model, engine, API, storage,
serving state and address. D-pad moves the focus ring, Cross opens a tile's
facts, Circle closes it.

![Strata dashboard](screenshots/dashboard.jpg)

The dashboard is live: the engine tile shows the measured decode rate, the
status tile shows uptime, requests, generated tokens and a `TOKENS / SEC`
chart, and storage shows the space the title can actually use.

![Prefill from the console](screenshots/prefill.jpg)

Captured on the console while a request was running: `Prefill 7/19` before the
first output token.

![Status tile focused](screenshots/focus.jpg)

![Detail panel](screenshots/detail.jpg)

## What runs on the console

9 November 2026, console `<ps5-ip>`:

- Model: **Qwen3.8-Flash-Next IQ2_XS**, 68,026,093,024 bytes, two shards, at
  `/data/strata/models/qwen38-iq2-xs/`.
- Engine load: `vulkan: PlayStation 5 GPU (RADV NAVI21)` → `model loaded` →
  `serving on 0.0.0.0:8080`.
- API: `/health`, `/v1/models`, `/v1/chat/completions`; greedy, temperature,
  top-k and top-p sampling. No API key. Not streaming.
- Real completions:
  - `hi` → `Hello` (13 prompt + 1 completion, 6.3–7.4 s; window 32)
  - `hi` with 5 completions → `Hello! How can I` (prefill 6.2–6.5 s, decode 0.65–0.72 t/s, 12.1–14.0 s)
  - 1,000 forced output tokens: 1,412 s, prefill 2.13 t/s, decode 0.711 t/s (EOS-suppressed diagnostic)
  - Pre-fix historical runs were 30–84 s; they used one token at a time and
    a per-token output head.
- The UI stayed at 60 fps (`frames=600 mean=16.68 ms`, draws=2) with audio
  errors 0 through every request.
- Final eboot SHA-256:
  `3d25c26016d2e41028cbde95d10c803dea8b903e81b65ae354f4d73bdafe42e4`
  (50,443,077 bytes). Build manifest: `build-manifest.json`.
- Evidence: `../results/native-server-2026-11-09/`.

Every tile is fed by the engine's live status (`strata_live.h`): state,
uptime, requests, prompt/completion tokens, prefill progress, rolling decode
rate, direct memory, the title's free space, the LAN address and the
per-second token chart. The screenshots above are from the console, not the
host renderer.

## Model staging

A title cannot see `/mnt/ext1`; its `/data` view is created at launch and does
not include later submounts. Copy the model to `/data/strata/models` **before**
launching the engine title. `src/strata_copy_model.c` does this with a payload,
writing to `/data` (not the title's `download0`, which rejects large writes).
`/data` needs 68 GB. The title's own storage tile showed **12.0 GB free for the app** at the last capture (the title sees its own quota, not the whole `/data` filesystem).

```sh
# payload, while the title is closed
build-strata-mount/strata_copy_data.elf   # /mnt/ext1/... -> /data/strata/models
```

## Build

`build_engine.sh` is the reproducible engine build command:

```sh
ps5-native/app/strata/build_engine.sh
# or a disposable cache:
STRATA_ENGINE_CACHE=/tmp/strata-engine-build ps5-native/app/strata/build_engine.sh
```

It fetches the pinned kit, builds the engine libraries for PS5, applies the
app/runtime changes, links with the RADV recipe and writes
`build-manifest.json`. `build.sh` remains the UI-only preview.

The working engine title is the same kit plus:

- `engine_thread.cpp` — opens `/data`, starts RADV, loads the model, serves
  HTTP on 8080 and feeds the live status.
- `strata_live.h` / `strata_live.cpp` — the shared status: request phase,
  prefill progress and rate, TTFT, isolated decode rate, request/token totals,
  direct memory estimate, free space, LAN address and the 32-second token
  history. The design reads it every frame; the host-only UI build stays
  `Idle`.
- `engine_shims.c` — the engine-mode runtime shims (log, splash, AGC gate,
  heap stats) used with `PS5_Vulkan`'s `radv-link.sh` recipe.
- `kit_build_engine.sh` — the engine variant of the kit's build script:
  `--whole-archive libvulkan_radeon.ps5.a`, `libps5platform.a`, pthread/
  fclose/malloc wraps, `ps5_*` defsyms, the app symbol map, and the GL/EGL-only
  `libstrata_gl.a` split.
- `../src/qwen4exp_session.cpp`, `../src/strata_engine.cpp`,
  `../src/http_server.cpp`, `../src/tokenizer.cpp`, `../src/sampler.cpp`,
  built for PS5 via `../cmake/ps5-toolchain.cmake`.

`build_engine.sh` contains the exact cross-build and link steps; the generated
`build-manifest.json` records the pins, source/archive hashes, compiler and
final eboot. The current profile and the remaining expert-cache/GPU-batching
work are in [`../CURRENT_STATE.md`](../../CURRENT_STATE.md) and
[`../docs/ENGINE_GAPS.md`](../../docs/ENGINE_GAPS.md).

## Host tests

`ctest --test-dir ps5-native/build-operators` passes **24/24** suites,
including the complete-trunk session fixture, sampler, tokenizer, chat
template, HTTP health-under-generation and the existing operator/storage/title
tests. The tokenizer matches the Python reference on **175/175** review cases
from the real GGUF header.
