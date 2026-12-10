# Remaining open items: status after the fourth audit

10 November 2026. This closes out the list left at the end of
[the fourth-audit fixes](strata-missing-audit-4-fixes.md): console validation, a
real BF16-checkpoint MTP pack with measured acceptance, compact prefix
snapshots, cache-retention evidence, and the 2K/1,000 qualification.

| Item | Status | Where |
| --- | --- | --- |
| Compact prefix snapshots | **Done** | `QsaState::snapshot_bytes()`, active-prefix serialization; `session-trunk` |
| Real MTP pack from the BF16 checkpoint | **Done** | `mtp-bf16/mtp-native.gguf`, accepted by the production loader at the shipped geometry |
| Console validation | **Tool done; run needs the console** | `tools/validate_native.py`, `validate-native` suite |
| 2K / 1,000-output qualification | **Wired into the same tool; run needs the console** | `section_qualification` → `tools/qualify_native.py` |
| MTP draft acceptance | **Blocked** | needs the 68 GB trunk model; not on this host |
| Cache-retention evidence | **Blocked** | needs real decode routes from the trunk |

Nothing in this file is a console measurement. The three blocked items need
hardware or the trunk model and cannot be produced on the host without
inventing them.

## 1. Compact prefix snapshots

Source: `src/qsa_state.cpp`, `include/ps5_native/qsa_state.hpp`,
`src/qwen4exp_session.cpp`.

Before: `QsaState::snapshot()` serialized `keys_`, `values_` and `pooled_` at
full configured capacity, and `Qwen4ExpSession::checkpoint_bytes()` summed
`buffer_bytes()`. At a 32K context the twelve QSA layers alone were
**1,668,354,096 bytes**, above the title's 512 MiB cap, so no prompt could ever
populate the prefix cache.

Change:

- The snapshot format is version 2 and carries only the active prefix: `cells`
  K/V rows, the pooled row of every completed block, the incomplete raw block and
  its spare. Scratch (query row, scores, selection) was never serialized and is
  still not.
- `QsaState::snapshot_bytes()` reports the exact size for the cells held now;
  `restore()` checks the size against the cell count, so a truncated or padded
  blob is refused rather than misread. Version 1 blobs are refused by name.
- `Qwen4ExpSession::checkpoint_bytes()` now reports the snapshot of *this*
  sequence instead of the full-context footprint. `MemoryPlan::checkpoint_bytes`
  remains the full-context upper bound for admission and is unchanged.

Evidence, host, real QSA geometry (24 heads, 2 KV heads of 256, 4 index heads,
block 4, 32,768 context, 12 QSA layers)
(receipt (`results/open-items-2026-11-10/compact-checkpoint.json`)):

| Cells | Snapshot per QSA layer | Twelve layers |
| ---: | ---: | ---: |
| 2,048 | 8,653,357 | **103,840,284** |
| 8,192 | 34,605,613 | 415,267,356 |
| 32,768 (full) | 138,414,637 | 1,660,975,644 |

Before the change every row was the last one. A 2K prompt now needs about
104 MB, so it fits the 512 MiB cap comfortably; 8K just fits; a full 32K prompt
still does not and is simply not cached.

The title's guard follows: it no longer disables the feature at startup. It sets
the 512 MiB cap, logs the full-context figure for context, and the engine admits
or skips each request's checkpoint by its actual size.

`session-trunk` asserts that a 16-token checkpoint's QSA blob is under 1 MiB
while the full-capacity footprint at that context is 128 MiB per layer, and keeps
the existing "the estimate never under-reserves the blob" check.

## 2. A real MTP pack from the BF16 checkpoint

The shipped GSQ-RCO GGUF still carries no `mtp.*` tensors. The pack was built
here from the pinned BF16 checkpoint
(`de4b8e4d43b917e7706784d8bb445c9af86a3540`):

```sh
python3 tools/mtp_fetch.py fetch --out ps5-native/mtp-bf16     # 5.21 GB, 31 tensors
python3 tools/mtp_fetch.py verify --out ps5-native/mtp-bf16    # all hashes match
python3 ps5-native/tools/pack_mtp_native.py --src ps5-native/mtp-bf16 \
        --out ps5-native/mtp-bf16/mtp-native.gguf              # 28 tensors
```

| Property | Value |
| --- | --- |
| Pack bytes | **822,153,824** |
| Pack sha256 | `fd6fb51ffa2f236fde688b6d52ce3331e4ee3ad7916426ad4a75d271ccdbbbe2` |
| Tensors | 28 (the checkpoint's 31 minus the three indexer tensors) |
| Storage | Q8_0 dense, BF16 router and hyper-connections, Q2_0 experts, F32 raw norms |
| Provenance (`strata.mtp.source_sha256`) | `4ef372235caf4a756be32c0c62856c251d24df3d785a0c7a9e8c7181e27a6e8c` |

The fetch directory (`mtp-bf16/tensors`, 4.9 GB of BF16 source) can be deleted
once the pack exists; the title only needs `mtp-native.gguf`.

The production loader accepts it at the shipped geometry
(receipt (`results/open-items-2026-11-10/real-pack.json`)): hidden 2560, 4
streams, rank 320, 512 experts, top_k 10, intermediate 640; fused expert strides
921,600 (gate/up pair) and 460,800 (down) match the Q2_0 row layout. That checks
every tensor name, shape, storage type and span the drafter reads. It does not
run the layer.

The packer also gained per-expert quantization. Quantizing a whole 3.35 GB BF16
tensor as one float32 array needed more memory than the host has; one expert at a
time produces the same bytes (a block never crosses a row) with a bounded working
set, and the real pack above was built that way.

## 3. Console validation and the 2K/1,000 qualification

`tools/validate_native.py` is the executable form of
[docs/CONSOLE_VALIDATION.md](docs/CONSOLE_VALIDATION.md). One command writes one
receipt directory:

```sh
python3 tools/validate_native.py --base-url http://<console>:8080 \
    --out results/console-validation-<date>
```

Sections: `health` (identity, settings, plan, build), `greedy` (the same prompt
twice returns the same token IDs), `streaming` (SSE with a two-byte stop: join
equals the blocking text and every chunk is valid UTF-8 on its own),
`prefix_cache` (a repeated prompt reports a hit), `mtp` (draft-on IDs equal
draft-off, and drafts were proposed), `route_trace` (decode routes captured), and
`qualification` (2K prompt, 1,000 forced outputs, three repeats through
`tools/qualify_native.py`).

A section whose feature the title did not load reports `not_applicable`, never
`pass`. The run ends with `summary.json` and exits non-zero if any section fails.

The tool is covered on the host against the HTTP stub: `validate-native` checks
that the pass/not-applicable split is honest and that the MTP section runs when a
pack is advertised.

**Still not run on a console.** That is the only remaining step for this item.

## 4. Measured on the console (superseded by the run record)

Both items that needed the trunk model were measured on the PS5 on 10 November;
the full record is `results/console-2026-11-10/README.md`.

- **MTP draft acceptance:** 21 of 48 drafts on one 48-token request (43.8 %), 10
  rollbacks, token IDs identical with and without the drafter. One request.
- **Cache retention on real routes:** replaying that request's 29,916 admissions
  twice at equal capacity, the partition leaves 0 empty layers where the global
  LRU leaves 35–41; hits are equal at 64 and 126 entries (22,812) and the global
  LRU is 2,092 ahead at 510. The partition is a fairness guarantee, not a
  retention win on this traffic.

The 2K/1,000-output qualification was started on the console; its receipt lands
in `results/console-2026-11-10/qualification/`.

## 5. Validation

- **36/36 CTest suites pass** in Release and under ASan/UBSan (the 36th is
  `validate-native`).
- Fresh title linked from this source: eboot sha256
  `af1f6b57a06400a4f8ba168896817b3770ae696001b75b72c60e7a2643cb876e`,
  **50,712,885 bytes**. Not deployed.

The running console title was not rebuilt, deployed or restarted for any of this
work. One new eboot was linked and is described above.
