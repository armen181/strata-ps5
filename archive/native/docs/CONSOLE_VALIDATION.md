# Console validation

This is the checklist for validating the current native port on a PS5. It exists
because everything in this tree is host evidence: the third audit's fixes were
verified on the host, and the title linked from this source has never been
deployed or run. Follow it in order and keep one JSON receipt per step.

**Nothing in this file has been performed yet.** The "expected" values are what
the code publishes; they are not measured console numbers. If a step differs,
record what happened and stop rather than adjusting a check.

## The one command

`tools/validate_native.py` runs sections 2–7 below and writes one receipt
directory with a `summary.json`:

```sh
python3 tools/validate_native.py --base-url http://<console>:8080 \
    --out results/console-validation-<date>
```

It exits non-zero if any section fails and reports `not_applicable` (never
`pass`) for a feature the title did not load. Use `--skip-qualification` for a
quick pass, and read the section detail below when a check fails. The manual
`curl` steps are kept because they show exactly what the tool sends.

## 0. What you are deploying

From `ps5-native/`:

```sh
bash app/strata/build_engine.sh
```

- Title: `PPSA99584`, built at
  `.cache/engine-build/kit/dist/PPSA99584/`.
- The current source links eboot sha256
  `af1f6b57a06400a4f8ba168896817b3770ae696001b75b72c60e7a2643cb876e`,
  50,712,885 bytes. Verify yours against
  `.cache/engine-build/kit/dist/PPSA99584/build-manifest.json`; a different hash
  means a different source, so keep the manifest with your receipts.
- Do not overwrite `ProsperoStore` or the user's other applications. The
  installer path the project uses creates `/data/homebrew/<title>` only.

The model is the existing IQ2_XS pack; the engine finds it in the candidate list
in `app/strata/engine_thread.cpp` (`/data/strata/models/...`,
`/mnt/ext1/...`, `/download0/...`). No model change is needed for this checklist.

## 1. Settings file

A console title has no shell environment, so settings come from a file. Create
`/data/strata/engine.conf` (this is the default configuration; keep it for the
first run):

```ini
# /data/strata/engine.conf
gpu_preset = reference
prefix_cache = 0
context_tokens = 32768
# mtp_pack = /data/strata/mtp-native.gguf
```

- `gpu_preset` is one of `reference`, `qsa-attention`, `qsa`, `all`.
- `mtp_pack` stays commented out until step 5 has built a real pack.
- `context_tokens` is bounded to 4096..32768 on purpose.
- A bad line is logged and the default kept; the title still starts.

Start the title and read `/data/strata/engine.log`. Expect a line like:

```
engine.conf: /data/strata/engine.conf preset=reference mtp=off prefix_cache=off context=32768
```

## 2. Health and identity

```sh
curl -s http://<console>:8080/health | python3 -m json.tool
```

Check, and record the whole document:

| Field | Expected |
| --- | --- |
| `status` | `ok` |
| `build` | the build id from the manifest |
| `context_tokens` | `32768` |
| `config_source` | `/data/strata/engine.conf` |
| `mtp_pack` | `""` |
| `mtp` | `false` |
| `prefix_cache` | `false` |
| `prefix_cache_note` | `off` (it is only enabled when a checkpoint fits the cap) |
| `speculation.kinds` | `["off", "suffix"]` |
| `memory_plan` | present, and the numbers match the log's `memory plan:` line |
| `model_sha256`, `model_bytes` | the manifest identity the title was built for |

If the title logs `prefix cache disabled: a full checkpoint needs … above the
536870912-byte cap`, that is expected at 32K and is the documented behaviour, not
a failure.

## 3. Short generation

```sh
curl -s http://<console>:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in one short sentence."}],
       "max_tokens":32,"temperature":0}' | python3 -m json.tool
```

Check: `choices[0].message.content` is non-empty, `strata.prompt_tokens` and
`completion_tokens` are plausible, `strata.stop_reason` is `eos` or `length`, and
`strata` carries `dispatches`, `waits`, `model_read_bytes`, `trunk_ms`,
`head_ms`, `storage_ms`, `gpu_allocated_bytes`.

This is the first real check that the new engine links and serves. It does not
measure speed.

## 4. Streaming and stop strings

A stop string exercises the UTF-8 release path fixed in this round.

```sh
curl -sN http://<console>:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Count from one to twenty."}],
       "max_tokens":80,"temperature":0,"stream":true,"stop":["seven"]}'
```

Check:

- Each `data:` line is a complete chunk and the stream ends with `data: [DONE]`.
- Concatenating the `delta.content` fields equals the blocking response's
  `message.content` for the same request and parameters.
- No chunk starts or ends with half a character. For a real tokenizer this is
  guaranteed by `utf8_releasable`; a chunk that looks broken is a finding.

## 5. MTP (optional; needs the draft pack)

The shipped GSQ-RCO GGUF has no `mtp.*` tensors. The pack is built from the BF16
checkpoint, which is a large one-off download:

```sh
python3 tools/mtp_fetch.py fetch --out mtp-bf16        # ~5.2 GB of tensor ranges
python3 ps5-native/tools/pack_mtp_native.py --src mtp-bf16 --out mtp-native.gguf
```

Copy `mtp-native.gguf` to `/data/strata/`, set `mtp_pack = /data/strata/mtp-native.gguf`
in `engine.conf`, restart, and check `/health`:

| Field | Expected |
| --- | --- |
| `mtp_pack` | `/data/strata/mtp-native.gguf` |
| `mtp` | `true` |
| `mtp_error` | `""` (a non-empty value says why the drafter was refused) |
| `mtp_pack_bytes` | the pack's size on disk, non-zero |
| `mtp_source_sha256` | 64 hex characters naming the fetched checkpoint tensors (a provenance hash, not a file checksum) |
| `mtp_resident_bytes` | the drafter's upper bound, at most `mtp_resident_budget` |
| `mtp_resident_budget` | the GPU headroom the plan left for it |
| `speculation.kinds` | `["off", "suffix", "mtp"]` |

If `mtp` is `false`, read `mtp_error` and the engine log: the drafter is refused
when its bound exceeds `mtp_resident_budget`, which is the honest admission
result, not a crash.

Then run the same prompt twice, once with speculation off and once with MTP:

```sh
# off: omit the speculation object
# on:
"speculation": {"kind": "mtp", "max_draft_tokens": 4}
```

Check, and this is the whole safety property:

- `strata.speculation.kind` is `mtp` and `strata.speculation.mtp_drafts` is
  non-zero.
- `strata.token_ids` are **identical** to the off run with the same prompt,
  `temperature: 0`, `max_tokens`, and no stop strings.
- `strata.mtp_read_bytes` is non-zero, so draft I/O is accounted separately from
  `model_read_bytes`.

If the draft pack fails to load, the title logs `mtp disabled: …` and keeps
serving without it; that is a failure of this step, not a crash.

Draft acceptance and net throughput are unmeasured. Record `accepted_drafts`,
`rejected_drafts`, `draft_ms`, `verify_ms` and `decode_tps` for both runs; do not
claim a speedup without the pair.

## 6. GPU preset comparison (optional)

With the same model, prompt, sampling and `max_tokens`, repeat step 3 for
`gpu_preset = reference`, `qsa-attention`, `qsa`, `all`, restarting between runs
and confirming the `preset` field in `/health`. Record every document. A preset is a
candidate until it is faster on the same workload with identical output ids.

## 7. Qualification receipt

```sh
python3 tools/qualify_native.py --base-url http://<console>:8080 \
    --prompt-file <2048-token prompt> --label native-reference \
    --runs 3 --output results/qualification-native-reference.json
```

This is the 2K-prompt / 1,000-output run the audits ask for. Keep all three runs,
the `/health` document from before and after, and the engine log. Do not prefill
128K; the configured maximum is 32K.

## What to record for every step

- The eboot sha256 and `build-manifest.json`.
- `/data/strata/engine.conf` and the `engine.conf:` log line.
- The `/health` document.
- The full JSON response (or SSE body) and the engine log slice.
- Anything that differed, stated plainly.

## Pass criteria

A step passes only when the checks above hold with the recorded documents. The
overall validation passes only when steps 2–4 pass. Step 5 is the MTP check and
needs the pack; steps 6–7 are measurements, and their outcome is a number, not a
pass/fail.

If something fails, stop and keep the receipt. A wrong number reported honestly
is more useful than a plausible one.
