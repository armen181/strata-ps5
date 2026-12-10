# Native PS5 Strata review and repair instructions

Review date: **9 November 2026**. Workspace: `<original-checkout>`.
This file is the handoff for the coding agent continuing the native PS5 port.
Paths below are relative to this workspace unless they start with `/`.

## Assessment

The port has made real progress: the native title launches, opens the actual
two-shard model, executes the custom Vulkan engine, and has returned short
completions. Keep that working container and model staging arrangement.

It is **not yet a validated or optimized inference implementation**. This review
reproduced chat-template, tokenizer and sampling errors that the existing tests
miss. It also found avoidable prompt-processing work, repeated weight reads,
and one GPU submission/fence wait per operator. These explain why optimization
is needed, but their individual runtime costs have not been profiled on PS5.
Do not claim a particular speedup before measuring it.

Repair correctness and add honest timing first. Then remove unnecessary output
heads, implement real chunked prefill, plan memory globally, and reduce GPU
submission overhead. Do not start with a full rewrite, MTP or two-SSD striping.

## Scope and console precautions

- Keep implementation changes inside `ps5-native/`. The root/Linux engine has
  another agent's work and unrelated modified files. Do not reset or overwrite it.
- Coordinate ownership of the running title before deploying or running an
  inference benchmark. This review did not restart, upload to, or change the PS5.
- Preserve model files, installed applications, storage, firmware and boot
  configuration. **`PPSA99000` is ProsperoStore; never overwrite it.**
- Continue with the user's chosen **ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO
  IQ2_XS** pack. Do not silently substitute IQ3_S, Coder, a small dense model,
  different precision, fewer layers or fewer routed experts.
- Continue serving without an API token, as requested. No authentication changes
  or security investigation are part of this task.
- Do not prefill 128K for testing. Use small correctness probes first; later
  performance qualification uses 2K–32K prompt tokens and **1,000 actual generated
  tokens**. A `max_tokens: 1000` request that stops early is not that benchmark.

## Observed starting state

| Item | State/evidence |
| --- | --- |
| Console | `<ps5-ip>`; anonymous FTP 1337, API 8080, ELF loader 9021 |
| Native title | `PPSA99584`, `/data/homebrew/PPSA99584` |
| Installed eboot | **50,323,125 bytes**; SHA-256 `e5673709deef33b6a6335da1b157d029bc0bfd61ad854cea0a040badd543a9a9` |
| Matching local build | `/tmp/opencode/ps5hui-engine/dist/PPSA99584/eboot.bin` |
| Model used by title | `/data/strata/models/qwen38-iq2-xs/` |
| Model size | **68,026,093,024 bytes**: shards 39,225,954,592 and 28,800,138,432 |
| Original downloaded copy | `/mnt/ext1/strata-native/models/qwen38-iq2-xs/`; do not download again |
| Architecture | `qwen4exp`, 48 layers, 36 GDN / 12 QSA, vocabulary 248,320 |
| Runtime log | `PlayStation 5 GPU (RADV NAVI21)` → `model loaded` → `serving on 0.0.0.0:8080` |
| API | Minimal chat completions, health and model listing; generation is synchronous |

The directory's historical receipts include `Hello`, `Blue`, `OK`, a six-token
sentence and a 20-token completion. Historical request times were about 30 s
for 14 prompt + 1 completion token, 55.56 s for six completions, and roughly
84 s for 20 completions. Those are **total request times**, including prefill;
they do not isolate decode throughput. They were produced by the previous
agent, not rerun by this review.

The IQ2_XS filename does not mean every tensor uses GGML type 17. The earlier
native pack audit found gate/up experts in IQ2_XXS (11 layers), IQ2_S (34) and
IQ1_M (3), with all 48 down-expert matrices in Q2_0. Tune and compare the
actual mixed encodings; an IQ2_XS-only kernel experiment would miss this pack's
routed work. The output head is IQ4_XS.

During this review `/health` and `/v1/models` each timed out after five seconds.
FTP and the installed files were readable. The synchronous HTTP architecture
can explain the API timeouts during a generation; these timeouts do not prove
that the engine crashed. No generation request was sent to the console.

Review evidence is in `results/review-2026-11-09/`:
`installed-build.json`, `ftp-observation.json`, `remote-engine.log`, and
`remote-param.json`. The eboot was hashed through FTP. The model was not
downloaded or fully rehashed during this review.

## What was verified locally

- A separate Release/Vulkan build in `build-review-2026-11-09` passed **23/23
  CTest suites in 12.31 s**. See `configure.log`, `build.log`, `ctest.log` in
  the review evidence directory. This is host validation, not PS5 qualification.
- The actual model's metadata/header was used for prompt and token comparisons:
  `/tmp/opencode/qwen-header32.bin`. The stored template is preserved as
  `model-chat-template.jinja` in the evidence directory.
- Tokenizer comparison: **165 matches / 175 cases; 10 mismatches**.
- Sampler: top-k/top-p bug reproduced over 1,000 deterministic seed trials.
- HTTP: a host stub reproduced blocked health, ignored thinking, and a normal
  JSON response to `stream:true`. No model or console was used for that probe.
- No new native benchmark, full-model numerical comparison or ASan run was
  performed by this review. Existing layer/operator checks remain useful.

`source-hashes-start.json`, `source-hashes-current.json` and
`source-changes-during-review.json` anchor the code examined. The app sources
changed during the review: the live UI and status files were copied back into
the workspace. At the last comparison, `app/strata/{strata.cpp,engine_thread.cpp,
strata_live.cpp,strata_live.h}` matched their installed-build source copies in
`/tmp/opencode/ps5hui-engine/src/`. Do not report those files as still missing.
The engine source hashes did not change in that comparison.

## Priority 0 — make the working engine build reproducible

Inspect `app/strata/build.sh:49`, `app/strata/kit_build_engine.sh:18` and
`app/strata/README.md`. The live sources are now present, but the documented
`build.sh` still builds the UI path. It does not assemble the engine archives,
copy the engine thread, or install the complete RADV integration. The engine
variant assumes it lives in the kit's `tools/` directory and receives manually
prepared headers, archives and environment settings. A clean checkout cannot
yet reconstruct the installed engine through one documented command.

1. Add a workspace-owned `app/strata/build_engine.sh` or equivalent explicit
   entry point. Keep a clearly named UI preview command if useful.
2. Pin and verify the kit, payload SDK, Vulkan headers, PS5_Vulkan, Mesa/RADV
   revisions and runtime dependencies. Record the existing working kit pin
   `bbe19054ee2e7ec069254775273aeb8846c4bd3e`.
3. Assemble all app/runtime changes, the call to `strata_start_engine`, engine
   archives and generated reader/shader headers from workspace inputs. Preserve
   the native bounded-reader ABI and consistent override headers across objects.
4. Capture compiler versions, flags, exception/RTTI requirements, RADV link
   recipe, source hashes, dependency hashes, title metadata and final eboot hash
   in a build manifest. Preserve third-party licenses and notices.
5. Fail clearly when an engine input is missing. Do not silently produce a
   dashboard-only title with the same expected engine artifact identity.
6. Verify the pin of an existing kit cache; its `Makefile` being present alone
   is insufficient to establish which source revision was built.

**Acceptance:** build the engine title from a fresh disposable local build/cache
directory without relying on `/tmp/opencode`. A second invocation must rebuild
after an engine source change. Inspect the result locally; deploy only during
the coordinated console test phase. Preserve the known working eboot and its
matching runtime modules as a rollback set.

## Priority 1 — correct prompts, tokenizer and sampler

### 1A. Use the model's chat-template semantics

**Reproduced failure:** `src/strata_engine.cpp:41` emits literal ` thinking`
instead of the `<think>` special token. `Tokenizer::chat_template()` loads the
template but `format_chat()` does not use it.

For messages `[{'role':'user','content':'hi'}]` with thinking disabled, the
stored template renders:

```text
<|im_start|>user
hi<|im_end|>
<|im_start|>assistant
<think>

</think>

```

The exact assistant suffix is `assistant\n<think>\n\n</think>\n\n`.
The current suffix is `assistant\n thinking\n\n</think>\n\n`.
With thinking enabled, the actual template also inserts its default `xhigh`
reasoning system instruction and opens `<think>\n`. Merely replacing one
literal does not implement all the stored template's behavior.

Implement the supported text-chat template faithfully, including initial
system/developer merging, whitespace, assistant history, reasoning controls and
tool-message grouping where supported. A tested specialized renderer is fine;
embedding a Jinja runtime on PS5 is not required. Explicitly reject unsupported
message/tool features until implemented rather than silently rendering a
different conversation. Expose and parse the chosen thinking/reasoning options.

**Acceptance:** exact rendered UTF-8 strings and token IDs against the actual
stored Jinja template for thinking on/off, multiple turns, initial system and
developer messages, empty content and supported tool cases. Saved example:
`chat-template-parity.json`. Keep malformed-prompt measurements as historical
evidence; establish a corrected baseline before comparing later performance.

### 1B. Fix pre-tokenization, especially newlines followed by whitespace

**Reproduced failure:** `src/tokenizer.cpp:392` absorbs a newline and following
spaces into one whitespace run. The `qwen35` regex splits differently, allowing
the following space to join the next word. This changes token IDs on common
indented prose/code even though decode(encode(text)) still round-trips.

| Input | Current native IDs | Reference IDs |
| --- | --- | --- |
| `\n thinking` | `[198,220,79420]` | `[198,7047]` |
| `\n hello` | `[198,220,14556]` | `[198,23066]` |
| `\n  thinking` | `[198,256,79420]` | `[198,220,7047]` |
| `\n\tthinking` | `[198,197,79420]` | `[198,68098,15275]` |

See all 175 cases and 10 mismatches in `tokenizer-parity.json`. The earlier
55/55 result covered too few boundaries. All 107 initial single-line cases in
this review matched, so do not claim that the tested underscore/Unicode cases
failed when they did not.

Port the exact `qwen35` pattern from `tools/strata_tokenizer.py` and its pinned
oracle. Respect regex branch order, contractions, single numeric codepoints,
combining marks, newline boundaries, trailing whitespace, and special-token
boundaries. `src/tokenizer.cpp:127` also uses approximate Unicode classes
(`_` is marked a letter; broad blocks mix letters/punctuation/numbers). Replace
these with generated Unicode property tables or an equivalent exact mechanism.
That class issue is a static finding; this review did not isolate a token-ID
mismatch caused specifically by a Unicode class.

Fix the metadata-width issue at `src/tokenizer.cpp:281`: it accepts 64-bit EOS
metadata types but consumes only four bytes. Add a small U64/I64 metadata
fixture with another field after it. This is a static portability finding;
the actual pack did load.

**Acceptance:** the saved cases all match, plus a broader deterministic corpus
with multiline code, whitespace, Unicode, contractions and special parsing on
and off. Check exact IDs and round-trips. Do not treat round-trips alone as
proof of tokenization parity.

### 1C. Correct top-k followed by top-p

**Reproduced failure:** `src/sampler.cpp:46` computes total probability mass
over the full vocabulary. After top-k truncation, `:72` still divides by that
old total when selecting the nucleus.

With probabilities `[.4,.3,.2,.1]`, temperature 1, top-k 2 and top-p .55,
the retained top-k mass is .7; `.4/.7 > .55`, so only token 0 should remain.
The current sampler selected tokens `[564,436,0,0]` across 1,000 seed trials;
the expected counts under top-k-then-top-p semantics are `[1000,0,0,0]`.
Evidence: `sampler-parity.json` and `sampler_probe.cpp`.

Recompute the retained mass before top-p, preserve the documented filter order,
and add boundary/tie tests. Preserve greedy behavior. Use a deterministic
distribution/reference assertion, not only a statistical range check.

### 1D. Establish numerical evidence for the complete graph

`tests/test_session.cpp:19` currently checks finite logits and emits a checksum.
The Python wrapper checks basic successful execution; it has no independent
expected full-model logits. Static inspection found the outer ordering
consistent with the pinned qwen4exp graph, but plausible short text and finite
numbers do not prove numerical correctness.

Add an independent small-geometry reference for the complete graph and a
fixed-token-ID real-model comparison against a known compatible implementation.
Compare selected logits/top-k, intermediate layer outputs, GDN state, QSA cache
and PLE history. Record tolerances and the first divergence. If the independent
real-model run is unavailable locally, state that limitation and validate a
bounded subset before making a full parity claim.

Keep generation EOS **248046** distinct from PLE-history EOS **248044**.
Do not modify the latter to match the former. Test reset/retry behavior and
invalidate the outer session if a failure leaves only some layers advanced.

## Priority 2 — reliable timing and a responsive server

### 2A. Replace the dashboard's approximate decode figure

`app/strata/strata_live.cpp:170` divides the last five token-count bins by a
fixed 5.0. The polling loop sleeps approximately a second, includes first-token
sampling, and has no explicit request-finish/error event. This is a rough
activity graph, not a per-request decode benchmark. `clients` at `:140` means
"progress within five seconds", not a connection count. Request errors can
leave stale progress on screen.

Add monotonic timestamps and per-request events for accepted/queued, prompt
encoding, prefill start/end, first sampled token, each subsequent token, request
completion, error and cancellation. Report:

- Prompt encoding time, prefill time and prompt token count.
- Prefill throughput = prompt tokens / measured prefill seconds.
- TTFT with its start point stated; separately show queue and preprocessing time.
- For N emitted non-EOS tokens, isolated decode throughput =
  `(N - 1) / (time_of_token_N - time_of_token_1)`, when N > 1.
- Actual output count, stop reason, end-to-end latency and token-interval tails.

Use real elapsed time for any rolling chart and label it separately. Display
idle/finished/error honestly. Track actual clients or rename the field.
`direct_used` at `:149` is total direct memory minus the reported free range;
one largest free range is not total free memory under fragmentation. Use
allocator accounting or label the value as an estimate. Keep in-process shared
status; there is no need to add a status-file protocol merely for the UI.

### 2B. Keep health/status available while one sequence generates

`src/http_server.cpp:352` calls `handle(client)` synchronously from the accept
loop. The handler runs inference before returning. Thus a long generation
blocks health and all subsequent connections. Ten-second socket I/O timeouts
do not bound compute or cancel a disconnected client's generation.

The review's 450 ms host handler caused a health request to hit its 150 ms
timeout. A request containing both thinking-option forms reached the handler
with `enable_thinking=false`. `stream:true` received HTTP 200
`application/json` with a complete `chat.completion`, not SSE.
Evidence: `http-parity.json`, `http_probe.cpp`, `reproduce_http.py`.

Use a bounded single-generation worker/queue while lightweight HTTP health and
status stay responsive. Keep engine and Vulkan ownership serialized; do not
start simultaneous forwards on the current stateful session. Implement SSE
correctly or reject `stream:true` explicitly until supported. Parse supported
thinking/stop controls and reject unsupported options when silently ignoring
them changes the requested behavior. Add disconnect cancellation between safe
token/chunk boundaries and explicit request completion/error callbacks.

Validate prompt and requested output against the actual QSA/context capacity
before evaluating anything. The current QSA default is 32,768 tokens; failure
after thousands of prompt evaluations wastes substantial time. Account for
the final sampled token not requiring another evaluation; test the boundary.
Return clear client errors for capacity/option failures. Health under a long
host-stub request must respond within a stated small bound, such as 250 ms.

## Priority 3 — remove the output head from intermediate prefill tokens

**Static finding:** `src/strata_engine.cpp:52` evaluates every prompt token
individually. `src/qwen4exp_session.cpp:244` always performs final HC and
`output.weight`, although only the final prompt token's logits are consumed.

The actual output head is `[2560,248320]`, IQ4_XS,
**337,715,200 bytes**. With the current 8 MiB per-matrix budget it needs
**41 tiled reads and dispatch/waits for each evaluation**. Intermediate prompt
heads provide no input to GDN/QSA/PLE state.

Add an explicit trunk-only/output-selection API. Advance the entire required
trunk for every prompt token, compute final HC/head only for the last prompt
position, and preserve normal head evaluation during decode. Do not skip MoE,
attention, PLE or recurrence to make prefill look faster.

For a P-token prompt this should reduce head evaluations from P to 1 and
avoid `(P-1) * 337715200` logical head-read bytes under the current streaming
policy. For P=2048 that is **691,303,014,400 logical bytes avoided**. This is
not measured physical SSD traffic and not a forecast of elapsed speedup.

**Acceptance:** final logits and states match the corrected sequential baseline
within declared tolerances. Read/head counters establish P→1 head evaluations.
Keep output/head selection explicit so later chunking cannot reintroduce one
head per chunk unnecessarily.

## Priority 4 — implement actual chunked prefill

`src/qwen4exp_session.cpp:151` and the following constructors pass literal `1`
to every executor. Its `evaluate()` at `:221` processes tokens in an outer
loop, running the entire model for token 0 before token 1. `Config.max_tokens`
is validated/stored but does not enable batching. Setting it to 32 alone has
no useful effect.

Implement a layer-major window of tokens:

1. Propagate the configured window size through all layer/expert constructors
   and activation/residual storage. Start with 4; then test 8, 16 and 32.
2. Gather embeddings and initialize residual streams for the window.
3. Process each layer across the window while preserving chronological
   recurrence, causal QSA attention, position handling, PLE token hash/history,
   and the specified expert accumulation order.
4. Use the existing MoE grouping in `src/moe_compute.cpp:74`: group all window
   members by expert, read that expert once for the window and scatter results
   back to their token/routing-rank positions.
5. Keep only the needed final prompt position for output projection. Handle a
   short final window and reset/error/cancellation without partial-state reuse.

Existing sublayer APIs support bounded windows up to 32, but they still need
integration and verification at session level. Add split-vs-whole tests at
GDN convolution, QSA block/top-k, and PLE history/reset boundaries. Compare
window sizes 1/4/8/16/32 on identical token IDs; record state and logit error.

The current `shaders/quant_rows.comp:113` launches a row reduction for each
token. Chunking can amortize file reads and scheduling, but this shader is not
yet a weight-reusing tiled GEMM. Profile before choosing a batched matrix
kernel. Do not promise 350 prefill t/s from changing the window alone.

## Priority 5 — plan residency and cache experts within one memory budget

`src/dense_compute.cpp:24` keeps a matrix resident only when the whole matrix
fits its local budget. Otherwise `:38` rereads every tile every evaluation.
`src/expert_stream.cpp:130` reads all three expert roles for each admitted
job; released staging slots are reusable buffers, **not a persistent cache**.
Some read/compute overlap already exists. Do not describe it as zero overlap.

Header/source analysis for the current one-token path gives:

| Logical work per model token | Bytes |
| --- | ---: |
| 56 streamed dense matrices, including head | 1,163,796,480 |
| Same dense work excluding head | 826,081,280 |
| Routed experts, 10/layer × 48 layers, without persistent cache | 692,480,000 |
| Dense + routed reads without cache | 1,856,276,480 |

These are static **logical read volumes**. OS caching can satisfy reads without
physical SSD I/O. They exclude small embedding/PLE row gathers and do not
describe measured disk bandwidth. At 20 decode t/s the same logical work would
be 37,125,529,600 bytes/s; this shows why reread policy matters. Evidence:
`matrix-analysis.json`; use its `actual_*` dense fields, not the earlier broad
matrix count that includes the full embedding table. The embedding is gathered
by row and must not be counted as a full-table read per token.

Build a **global** memory plan using the title's measured usable allocation
budget. Reserve UI/RADV/runtime memory, GDN state, context-dependent QSA state,
PLE cache, activations, file metadata and I/O staging before spending on weights.
PS5 shared RAM is one pool; do not count it as separate RAM and VRAM.

Then compare:

- Keep repeatedly used dense weights resident, prioritizing measured cost and
  reuse, and share immutable quantization grids/scratch where lifetimes permit.
- Make the output head resident as several bounded immutable segments if it
  fits the global plan. The current per-matrix guard caps at 256 MiB, below
  this 337.7 MB head, and device storage-buffer limits still apply. Simply
  raising `matrix_budget` cannot make it one resident buffer safely.
- Add a bounded persistent cache keyed by `(layer,expert)` and the active model
  identity. Cache all gate/up/down role bytes together. Track hits, misses,
  admitted/evicted bytes, in-flight pins and read time. Preserve valid GPU/CPU
  buffer lifetimes and deterministic routing/combination.
- Compare explicit expert caching with filesystem cache behavior rather than
  assuming every logical read reaches the SSD. Measure 2/4/8 I/O workers and
  staging depth only after memory/counters are available.

Do not allocate a large independent budget for every matrix, mmap the entire
68 GB model, or copy weights repeatedly just to create a nominal cache. Adding
CPU workers is useful for parallel I/O or measured CPU work; an arbitrary
thread-count increase cannot fix serialized GPU submissions.

**Acceptance:** memory high-water accounting fits the actual title at 2K and
32K capacity; cache off/on preserves logits and states; deterministic replay
validates hit/eviction/pin behavior; native counters show whether reads and
elapsed time improve. Keep the no-cache path available for comparison.

## Priority 6 — batch GPU commands and keep activations on the GPU

`src/vulkan_compute.cpp:346` submits and waits for a fence on **every dispatch**.
It also rebuilds descriptors/command recording and flushes mapped inputs.
`src/expert_compute.cpp:59` uses separate gate, up, activation and down
dispatches for every selected expert. At 48 layers × 10 routed experts × 4
dispatches, routed experts alone cause **1,920 submit/wait pairs per token**
in this path, before dense projections, GDN and the output head.

Instrument first: read bytes/time by tensor, expert queue wait, dispatch count,
submission CPU time, fence-wait time, GPU time where supported, mapped-buffer
copy/flush/invalidate time, and CPU HC/QSA/router/sampler time. Separate prefill
and decode. Overlapping worker durations must not be summed as wall time.

Add command recording/batching with explicit resource dependencies. A useful
first unit is gate+up → activation → down for one expert, then the selected
expert group. Keep intermediate activations on GPU and wait at actual host
consumption boundaries. Use correct compute/host barriers, noncoherent memory
handling, immutable/in-flight descriptor ownership, and staging leases that
last until GPU completion. Double-buffer reused streamed tiles when needed.
Preserve timeout/device-failure invalidation. **Do not just delete the fences.**

Next, use measured profiles to move CPU HC/QSA operations onto GPU. The current
`src/qsa_state.cpp:111` scans history and does sparse attention in CPU loops
using double accumulators. Longer context will increase that work. Keep it as
a numerical reference while developing GPU selection/attention; verify sparse
selection, ties, RoPE, causal history, softmax stability and state updates.
Do not lower precision or change attention semantics without evidence.

Only then tune RDNA2 quant kernels, subgroup sizes, workgroup layouts and true
batched matrix multiplication on this PS5. Preserve a validated generic path.
Do not equate the driver's `NAVI21` label with a desktop RX 6800 benchmark.

## Alternative implementation worth evaluating in a small experiment

PS5LM already uses llama.cpp's **ggml-vulkan** on native PS5 and the same
general UI/RADV platform. Local source snapshot:
`/tmp/opencode/ps5lm-main`; upstream: <https://github.com/cobanov/PS5LM>.
It may supply useful scheduling, batching, kernel and introspection work.
Its `patches/0009-introspection-logits-and-activations.patch` may help build an
independent numerical comparison. Check its license and pinned dependency
revisions before importing anything.

Do not assume it is a drop-in engine for this model. Verify **qwen4exp** graph
support, HC/GDN/QSA/PLE semantics, the actual pack's mixed quant types, bounded
PLE row access and expert streaming under the native memory limit. A 68 GB
pack cannot be treated as a fully resident small model. PS5LM's advertised
27B dense-model speeds do not establish this model's performance.

If the current profile points at scheduling/kernel overhead, compare a narrow
ggml-vulkan backend/operator prototype using the working title container. Keep
the same model and token IDs; measure correctness, memory and speed before
choosing a broader migration. Do not spend another cycle on title registration.

PS5LM also carries optional Mesa submit-thread and fence-wait patches. Its
`patches/mesa/README.md` explicitly reports no generation speed improvement
from those options in its own 2026-10-16 Qwen3.5 tests. That is an upstream
statement, not our measurement. Confirm whether our pinned RADV includes the
patches before trying their environment switches. Leave driver tuning until
the application's thousands of synchronous submits have been addressed.

## Benchmark and delivery requirements

1. Begin with host parity tests and very short native correctness/profiling
   probes, after coordinating the console. Avoid a long baseline benchmark
   while one token still takes seconds. Mark these probes as short diagnostics.
2. Once the implementation is ready to qualify, run a same-day baseline and
   candidate with identical model files, rendered prompt/token IDs, context
   allocation, sampling, UI state and storage placement. Record build manifests.
3. Use **2,048 prompt tokens and 1,000 actual generated tokens** first. Then
   qualify 8K and up to 32K contexts when speed is practical. For a 32,768-token
   total context, leave room for output: do not submit a 32,768-token prompt
   plus 1,000 outputs to a 32,768-capacity session.
4. Prefer a deterministic fixed-ID evaluator for exact-length timing. If EOS
   is suppressed/ignored in a benchmark mode, disclose it and keep it out of
   ordinary API behavior. Also run a normal chat check with real stop rules.
5. Report prefill throughput, isolated decode throughput, TTFT, end-to-end
   time, actual counts, stop reason, interval percentiles and per-window rates
   across the run. Keep cold/warm/cache-reset definitions explicit. Replaying
   the same prompt must not silently reuse hidden prompt state in one arm.
6. For final qualification, repeat enough runs to show stability (at least
   three at the primary workload) and retain raw timings/output IDs, peak
   allocations, read/cache counters, errors and native logs. Record UI load;
   60 fps UI rendering alone says nothing about inference throughput.
7. The user's latest sustained targets are **30 decode t/s and 350 prefill
   t/s**; 20 decode / 250 prefill are intermediate milestones. These remain
   targets, not established capability or guaranteed results. If constrained,
   quantify the bottleneck and the next experiment rather than changing model
   quality, timing definitions or output count to claim success.

After the fixes, update `CURRENT_STATE.md`, `track.md`, `docs/ENGINE_GAPS.md`
and `app/strata/README.md`. Preserve dated history, but put a clear current
summary first: full generation now exists in short runs; the native title
works; current build identity; validated limitations; and measured speed.
Resolve contradictory "full generation unfinished", "zero generated tokens",
old UI-only descriptions, duplicate headings and obsolete eboot identities.
Distinguish previous-agent receipts from new measurements and host tests from
native tests.

Deliver a reproducible build command, corrected parity tests, a profile with
the top costs, same-workload baseline/candidate data, and a current handover.
Do not make a performance claim solely from a dashboard screenshot.

## Reproducing this review's focused checks

These commands run on the host. They do not start native inference. Dependencies
and header snapshots listed here already existed during this review; a durable
test harness should make them explicit rather than depending on `/tmp` forever.

```sh
ctest --test-dir ps5-native/build-review-2026-11-09 --output-on-failure

c++ -std=c++17 -O2 -Ips5-native/include \
  ps5-native/results/review-2026-11-09/tokenizer_probe.cpp \
  ps5-native/build-review-2026-11-09/libps5_native_storage.a -pthread \
  -o ps5-native/results/review-2026-11-09/tokenizer-probe
/tmp/opencode/tokvenv/bin/python \
  ps5-native/results/review-2026-11-09/reproduce_tokenizer.py

c++ -std=c++17 -O2 -Ips5-native/include \
  ps5-native/results/review-2026-11-09/sampler_probe.cpp \
  ps5-native/build-review-2026-11-09/libps5_native_storage.a -pthread \
  -o ps5-native/results/review-2026-11-09/sampler-probe
ps5-native/results/review-2026-11-09/sampler-probe

c++ -std=c++17 -O2 -Ips5-native/include -Iinclude \
  -Ips5-native/build-deps/Vulkan-Headers/include \
  ps5-native/results/review-2026-11-09/http_probe.cpp \
  ps5-native/build-review-2026-11-09/libps5_native_vulkan.a -pthread \
  -o ps5-native/results/review-2026-11-09/http-probe
/usr/bin/python3 ps5-native/results/review-2026-11-09/reproduce_http.py
```

Review probes intentionally expose current failures; they are evidence tools,
not replacements for regression assertions in the maintained test suite.
