# Native PS5 Strata: fourth completion audit

10 November 2026. Target: ISTA-DASLab Qwen3.8 Flash Next GSQ-RCO **IQ2_XS** on
native PS5 OS. This reviews the implementation following
[the third audit](strata-missing-audit-3.md) and
[its fix record](strata-missing-audit-3-fixes.md).

**The four defects the third audit reproduced are fixed, and this review
re-verified them from source under a fresh build. The new defects are all in the
code and documentation that was written to fix that audit: the dashboard reports
the default context when the settings file overrides it, the MTP packer accepts
an incomplete fetch and writes a pack that only fails at load, and the console
checklist names a `/health` field that does not exist. MTP memory is neither
admitted by the plan nor published. Native performance qualification and console
validation are still missing.**

The fixes are recorded in
[strata-missing-audit-4-fixes.md](strata-missing-audit-4-fixes.md); this report
itself is unchanged.

This was a host-only review. No console was contacted, restarted, uploaded to or
benchmarked. The Linux engine was not changed. Production source was not edited;
the one exception is a documentation correction described in section 5, recorded
so it is not mistaken for an engine change. Evidence is under
`results/audit4-2026-11-10/`.

## 1. Independent verification

- Captured **219** native source, header, shader, test, tool, app and document
  files with SHA-256 before the review and again at the end
  (start (`results/audit4-2026-11-10/source-state-start.json`),
  end (`results/audit4-2026-11-10/source-state-end.json`)). One file changed:
  `docs/CONSOLE_VALIDATION.md`, the correction in section 5. No engine, header,
  shader, test or tool file changed during verification
  (diff (`results/audit4-2026-11-10/source-diff.json`)).
- Fresh Release/Vulkan build in `build-completion-audit4-2026-11-10`, created for
  this review; no other build directory was reused.
- **35/35 maintained CTest suites passed in 110.18 seconds.**
- Fresh PS5 cross-build of both engine static libraries in
  `build-completion-audit4-native-2026-11-10`
  (`libps5_native_storage.a`, `libps5_native_vulkan.a`).
- The third audit's probes were recompiled **from their sources** against these
  fresh libraries, not reused as binaries:

  | Probe | Result in this source |
  | --- | --- |
  | MTP commit after a corrected token | 3 cells → **2**, `defect_observed:false` |
  | Streaming stop window | chunks `e282ac41…`, `4c`; invalid indices **`[]`** |
  | Layer cache partition | invariants pass in all four cases; partitioned 48-layer replay has **0** empty layers |
  | Native prefix-cache cap | still **1,668,354,096 > 536,870,912**; it cannot admit a checkpoint |

- The projection probe cannot verify the production fix: it contains a private
  copy of the drafter. The maintained `mtp-drafter` suite is the evidence there —
  it compares the drafter's own `fc_hidden` output against an FP64 scalar
  reference over the pack's weights (`2.98e-08`) and fails at `0.319603` when the
  one-row call is reinstated.
- Host device for the operator suite remains the host GPU used by earlier
  audits; this review did not rerun the operator comparison and claims no new
  operator figure.

## 2. What the third audit's repair now looks like

| Area | This review's evidence | Remaining limit |
| --- | --- | --- |
| MTP per-stream projection | One row per stream; numeric reference `2.98e-08`; regression probe `0.319603` | Real-model parity is still unmeasured |
| MTP corrected token | Speculative cells carry provenance; probe 3 → 2 cells | Chain cells from a window are re-based one window late by design (draft quality only) |
| Layer-cache quotas | Exact per-layer quotas summing to the budget; 4-layer `[1,1,1,1]`, 48-layer no empty layer, all invariants pass | Both policies show **0 hits** in that cyclic replay; the fix is fairness, not retention |
| UTF-8 streaming | `utf8_releasable` rounds down to a code-point boundary; probe invalid indices `[]` | None found |
| Prefix cache | Refused with the two numbers when a checkpoint cannot fit | A usable cache needs compact active-prefix snapshots |
| Native settings | `engine.conf` parsed, logged and published; `title-config` suite | See sections 3 and 5 |
| MTP I/O | `mtp_read_bytes` per request; maintained test asserts non-zero | Drafter memory is not admitted (section 6) |

## 3. Medium: the dashboard reports the context from before the settings file is read

Source: `app/strata/engine_thread.cpp`. `g_context` is a file-scope variable
initialised to the compiled `kContext` (32768). The settings file is read inside
`run()` — `g_context = title.context_tokens;` — but `strata_start_engine()`
calls

```cpp
strata_live_begin(kModelName, kQuant, kModelBytes, g_context);
```

**before** it creates the thread that runs `run()`. `strata_live_begin` copies
the argument into the dashboard status (`app/strata/strata_live.cpp:72–78`), and
the design renders that value.

Consequence: with `context_tokens = 8192` in `/data/strata/engine.conf`, the
engine admits 8192 and `/health` reports 8192, while the dashboard shows **32768**.
A receipt that reads the dashboard records the wrong configuration. The default
configuration is unaffected, so the defect is invisible unless the file changes
the context.

This is a source finding; it was not executed because the title-only path cannot
be built on the host. The ordering is visible in the two functions and in
`strata_live.cpp`.

Repair:

1. Read the settings before `strata_live_begin`, or move the call into `run()`
   after the file is parsed, so one value feeds the engine, `/health` and the
   dashboard.
2. Assert in a test that the published context equals the admitted one. The
   parser itself is already covered by `title-config`; the gap is the plumbing.
3. Publish `config_source` next to the context in the dashboard or remove the
   context from the dashboard so it cannot disagree.

## 4. Medium: the MTP packer accepts an incomplete fetch

Source: `ps5-native/tools/pack_mtp_native.py`, `pack()`.

The completeness check is

```python
missing = [name for name in (list(Q8) + list(F32) + list(EXPERTS)) if name not in by_name]
```

The router (`mtp.layers.0.mlp.gate.weight`) is in `ROUTER`, not in those three
sets, so it is never checked. The main loop then iterates `sorted(by_name)`, so a
tensor absent from the manifest is never visited, and every unknown name falls
through to `continue`.

Reproduced on the host
(receipt (`results/audit4-2026-11-10/packer-completeness.json`)): a fetch with
`mtp.layers.0.mlp.gate.weight` removed still packs successfully.

| Observation | Result |
| --- | --- |
| Packer refused? | **No** |
| Tensors written | **27** (28 expected) |
| Router present? | **No** |
| Loader outcome | `{"status":"error","error":"dense plan: missing mtp.layers.0.mlp.gate.weight"}` (receipt (`results/audit4-2026-11-10/packer-completeness-loader.json`)) |

Consequence: an incomplete fetch is discovered when the title starts and MTP is
disabled, not when the pack is made. The same `continue` would silently drop a
tensor renamed by a future checkpoint revision.

Repair:

1. Build the expected-name set from what the loader reads (including the
   router), and require every name to be present.
2. Replace the silent `continue` with an explicit skip list — exactly the three
   indexer tensors — and reject any other `mtp.*` name.
3. Add a packer test that removes each required tensor in turn and asserts a
   refusal with the name in the message.

## 5. Low: the console checklist named a field that does not exist

`/health` publishes the preset as `"preset"` (`src/gpu_preset.cpp:39–42`).
`docs/CONSOLE_VALIDATION.md` step 6 told the operator to confirm `gpu_preset`,
so that step would fail on a correct title. Corrected to `preset` while writing
this report; no engine change. The other field names the guide uses
(`config_source`, `context_tokens`, `mtp`, `mtp_pack`, `prefix_cache`,
`prefix_cache_note`, `speculation.kinds`) were checked against the emitters and
are correct.

This is a documentation defect, but it is the kind that makes a console session
end in a false negative, so it is recorded rather than silently fixed.

## 6. Medium for deployment: MTP memory is neither admitted nor published

Source: `src/strata_engine.cpp` (`enable_mtp`), `app/strata/engine_thread.cpp`.

`enable_mtp` constructs `MtpDrafter` directly. The drafter allocates a dense tile
budget, an expert stage pool, expert slots and its own QSA cell state, all
through `VulkanCompute`, so the GPU hard cap still bounds them — but
`MemoryPlan` never reserved them, and nothing publishes them:

- `MtpDrafter::weight_bytes()` and `state_bytes()` exist and are not used
  anywhere outside the class.
- `/health` has `mtp` (a boolean) and `mtp_pack` (the requested path), but no MTP
  byte figure.
- When the pack fails to load, the reason is only in the engine log; `/health`
  does not carry it, so a receipt that only reads `/health` cannot say whether MTP
  was requested-and-failed or never requested.

On the console this matters: the memory plan is the admission contract, and the
first place an MTP-enabled title would exceed it is at drafter construction,
after the model has already loaded. The failure is caught (`mtp disabled: …`) and
the title keeps serving without MTP, so the current behaviour is safe but
invisible.

Repair:

1. Add the drafter's weight/state bytes to the plan, or to an explicit second
   budget checked before construction, and publish both.
2. Publish the pack identity (size and a hash) and the last load error in
   `/health`.
3. Test that enabling MTP either fits the reported budget or is refused with a
   reason.

## 7. Remaining gaps

1. **Prefix cache.** The cap still cannot admit a checkpoint at 32K
   (1,668,354,096 bytes against 536,870,912). It is now refused explicitly
   instead of enabled ineffectively; a compact active-prefix snapshot is the real
   fix and is not implemented.
2. **Real MTP pack and acceptance.** Only the tiny synthetic pack is exercised.
   A pack from the BF16 checkpoint, native memory admission, draft acceptance and
   net throughput are unmeasured. DFlash2 remains absent.
3. **Console validation.** Nothing in `docs/CONSOLE_VALIDATION.md` has been run.
   The linked title (eboot `cf23a643…`, 50,704,549 bytes) has not been deployed
   or started.
4. **Cache policy evidence.** Quotas are correct, but the cyclic replays show
   zero hits for both policies. Which policy retains more on real decode routes
   is still a measurement.
5. **Execution overhead and timing.** General device views, shared scratch,
   cross-stage chaining, per-operator timestamps and physical I/O are unchanged.
   `storage_s` is reader time, not a disjoint blocked-I/O share.
6. **Qualification.** No latest-source 2,048-prompt / 1,000-output run with three
   comparable repeats exists. The saved 1,000-token diagnostic belongs to an
   earlier build.
7. **Route capture window.** Route capture still starts before prefill, so its
   bounded trace can fill before the decode interval of interest.

## 8. Repair order

1. Fix section 3 (one context value for the engine, `/health` and the dashboard).
2. Fix section 4 (packer completeness, explicit indexer skip list, per-tensor
   refusal test).
3. Fix section 6 (MTP admission bytes, pack identity, load-error reason in
   `/health`).
4. Then deploy and run `docs/CONSOLE_VALIDATION.md`, and only after that the
   2K/1,000 qualification with three repeats.
5. Treat the prefix cache and the cache-policy comparison as measurement work,
   not as fixes: neither can be validated on the host.

The PS5 was left untouched for this review.
