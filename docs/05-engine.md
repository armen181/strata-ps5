# 5. Build the engine and the picture reader

On the PS5, as `ps5`, with ROCm and `~/compat` from step 4. Stop the server first if one runs
(`sudo systemctl stop qwen4`): the build needs the RAM.

## 5.1 The engine

```sh
~/strata-ps5/qwen4/scripts/build-engine.sh        # ~25 minutes
```

| What | Where |
| --- | --- |
| Source: [Strata](https://github.com/Niko1221/Strata) tag `v0.2.29` (commit `3f72fa282604`) + [`ps5-qwen4-strata-v0229.patch`](../qwen4/ps5-qwen4-strata-v0229.patch) | `/data/build/q4/Strata-v0229` |
| The engine binary | `/data/build/q4/build-engine-gfx1013/strata` |
| The server (Python, run from the same tree by `q4serve.sh`) | `/data/build/q4/Strata-v0229/terminal` |

The script clones Strata, checks out v0.2.29, applies the patch (44 files) and builds with ROCm's clang for `gfx1013`
(`STRATA_GEOMETRY=q4_lite`, `STRATA_NATIVE_EXPERTS=ON`, everything else at Strata's defaults). By hand:

```sh
git clone https://github.com/Niko1221/Strata.git /data/build/q4/Strata-v0229
cd /data/build/q4/Strata-v0229 && git checkout 3f72fa282604d2405e00a73c928c5076bc0c0df0
git apply ~/strata-ps5/qwen4/ps5-qwen4-strata-v0229.patch
```

The engine of this setup was built from exactly this source (checked file by file on 10 Dec 2026). Most of what the
patch adds is **opt-in**: each change has an environment switch, and the config of step 7 turns on the ones this setup
uses. Without the switches the engine behaves like upstream Strata. [09](09-how-it-works.md) lists them.

## 5.2 The picture reader

```sh
~/strata-ps5/qwen4/scripts/build-vision.sh        # a few minutes
```

It builds Strata's own reader (`terminal/tools/vision`, upstream code, not patched) for gfx1013 into
`/data/build/q4/build-vision-hip-gfx1013/bin/strata-vision-hip`, and installs the wrapper
[`strata-vision-hip-ps5`](../qwen4/scripts/strata-vision-hip-ps5) as `/data/build/q4/build-vision-hip-gfx1013/strata-vision-hip-ps5`
(the path the config uses). The server starts the reader through the
wrapper, which

- sets `LD_PRELOAD=/opt/rocm/lib/librocroller.so.1` for the reader alone (without it the reader crashes at start; with
  it in the server's own environment, other programs crash), and
- sets the reader's `oom_score_adj` to 1000, so if RAM ever ran out, Linux would stop the reader, never the engine.

The reader starts with the first picture and stops after 120 s without one ([07](07-service.md)).

## 5.3 Check

```sh
ls -la /data/build/q4/build-engine-gfx1013/strata /data/build/q4/build-vision-hip-gfx1013/bin/strata-vision-hip
/data/build/q4/build-engine-gfx1013/strata --help 2>&1 | head -3
```

The real check needs the model (step 6): [08](08-tests.md) runs the engine on three prompts and compares the output with
the reference hashes of this setup.

## 5.4 Update an older build

First see which version you have. On the console:

```sh
cd /data/build/q4/Strata-v0229
grep -c STRATA_PLE_FENCE engine/src/core/verify.cpp        # A
grep -c stop_above_tokens terminal/serve/server.py         # B
```

| A | B | Your version | What to do |
| --- | --- | --- | --- |
| 0 | 0 | from before 17 Dec 2026 | [rebuild](#rebuild-from-a-version-before-17-dec-2026), about 25 minutes. **Please do: that engine can stop in normal chats.** |
| 1 or more | 0 | the first update of 17 Dec 2026 | [update the server](#update-the-server-from-the-first-update), about 2 minutes, nothing to compile |
| 1 or more | 1 or more | the current one | nothing |

The SSD system, the kernel, ROCm and the model files stay as they are in both cases.

### Update the server (from the first update)

Only the server (Python) and the configuration changed:

```sh
cd ~/strata-ps5 && git pull
sudo systemctl stop qwen4
cd /data/build/q4/Strata-v0229
git -C ~/strata-ps5 show df1e948:qwen4/ps5-qwen4-strata-v0229.patch | git apply -R     # the first update's patch off
git apply ~/strata-ps5/qwen4/ps5-qwen4-strata-v0229.patch                              # the current one on
cp /data/build/q4/ps5/q4-default.json /data/build/q4/ps5/q4-default.before.json         # to go back
cp ~/strata-ps5/qwen4/config/q4-default.json /data/build/q4/ps5/      # keep your own changes, if any
sudo systemctl start qwen4
```

### Rebuild (from a version before 17 Dec 2026)

The rebuild brings the fixes ([Problems found and fixed](09-how-it-works.md#problems-found-and-fixed)) and faster prompt
reading. `build-engine.sh` does not touch a source tree that is already there, so move the old one aside first:

```sh
cd ~/strata-ps5 && git pull
sudo systemctl stop qwen4
mv /data/build/q4/Strata-v0229 /data/build/q4/Strata-v0229.old                          # these three: to go back
cp /data/build/q4/build-engine-gfx1013/strata /data/build/q4/strata.old
cp /data/build/q4/ps5/q4-default.json /data/build/q4/ps5/q4-default.before.json
~/strata-ps5/qwen4/scripts/build-engine.sh        # ~25 minutes
cp ~/strata-ps5/qwen4/config/q4-default.json /data/build/q4/ps5/      # the new switches; keep your own changes, if any
sudo systemctl start qwen4
```

If your config's `exe` points at a copy of the binary, copy the new one there too. The old config still works with the new engine, only without the faster prompts and the picture protection.

Rebuild rather than work around it. For the freeze alone, removing `STRATA_PS5_STAGE_GROW` from the config's `env` helps
until then (answers get a little slower; restart the server). An earlier version of this page also said to set
`STRATA_VERIFY_DEVICE_PLAN` to `0`: **do not do that with the old engine**. Two of our three test runs with it ended in
a GPU page fault (each also had one other non-default switch, so the exact cause is not proven). The new engine runs
with `1`.

### After either update

1. Check: `curl -s http://127.0.0.1:8095/health` says `"status": "ok"`. `exact/exact-check.sh` ([08](08-tests.md#85-exact-output))
   proves that your build gives this setup's exact output; copy the new test scripts first
   (`cd ~/strata-ps5/qwen4 && cp tests/*.sh tests/*.py /data/build/q4/ps5/ && cp -r tests/exact tests/quality /data/build/q4/ps5/`).
2. Optional: the new configuration works with the n-gram table you have. For the larger one run `get-model.sh` again; for
   another model size see [06](06-model.md#another-model-size).
3. To go back after a rebuild: stop the service, put `Strata-v0229.old`, `strata.old` (as
   `build-engine-gfx1013/strata`) and `q4-default.before.json` back in their places, start it. After the server update: the same
   two `git apply` lines with the patches swapped, and the old config.

## Later: rebuild after a change

`build-engine.sh` builds the tree as it is when `/data/build/q4/Strata-v0229` exists. A running server keeps using
its binary until it is restarted. Keep a known-good binary: copy it, make it read-only and point the config's `exe` at
the copy (this setup's console does that), so an experiment in the source tree never changes what boots.
