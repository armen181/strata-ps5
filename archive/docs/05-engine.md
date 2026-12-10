# 5. Build the engine (`r39` for IQ3_S, `r41` for IQ2_XS)

The served engines are Strata engine 0.1.56 (git `ffa80d7` of 2 Nov 2026, part of release v0.2.10) plus PS5 work,
built in three layers:

| Layer | What it is | Built by | Result |
| --- | --- | --- | --- |
| 1. Serve tree | Strata `ffa80d7` + `serve-base/mmq-candidate-full.patch` + 6 extra files | `git` | `/data/build/Strata-q38-serve-20261104` |
| 2. Exact engine ("combohc") | 10 modified sources compiled with their own include folders, replayed from the recorded commands | `console/q38_rebuild_combohc.sh` | `.../combohc-build/strata`, SHA-256 `6650b1ce…` |
| 3. Variants | the exact engine + opt-in patches (each does nothing unless its environment variable is set) | `console/q38_variant_build.py` | `/data/build/q38-variants-20261110/r39` and `/r41` |

Why so complicated: the tuned binary of 6 Nov was never built from one source tree. `engine/reconstruct-base/MANIFEST.md`
traces every object of it back to a source in this repository, and `rebuild.md` replays it. Keep the absolute paths:
they are inside the recorded commands.

## 5.1 Copy the folders into place

```sh
cp -a ~/strata-ps5/engine/reconstruct-base /data/build/engine-reconstruct
mkdir -p /data/build/q38-iq3s-rebuild-20261110
cp -a ~/strata-ps5/console/. /data/build/q38-iq3s-rebuild-20261110/
```

## 5.2 Sources from upstream

```sh
# ggml, at the commit Strata ffa80d7 pins, unmodified
git clone https://github.com/ggml-org/llama.cpp.git /data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d
git -C /data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d checkout 3cf03257f219afbe7334045ff7c6a06ac68c627d

# Strata: one clone, the serve tree as a worktree at ffa80d7
git clone https://github.com/Niko1221/Strata.git /data/build/Strata-src
R=/data/build/engine-reconstruct
git -C /data/build/Strata-src worktree add --detach /data/build/Strata-q38-serve-20261104 ffa80d73133ea5c548aefe57889a16e8085a938f
cd /data/build/Strata-q38-serve-20261104
git apply "$R/serve-base/mmq-candidate-full.patch"
cp -a "$R/serve-base/untracked/." .
install -D -m 644 "$R/serve-base/outside-tree/data/build/q38-serve-20261104/mmq-native-parity.cpp" \
  /data/build/q38-serve-20261104/mmq-native-parity.cpp
sha256sum -c "$R/serve-base/serve-tree.sha256"          # every line OK

# the modified sources at their recorded paths
cp -a "$R/build-layout/data/build/." /data/build/
(cd / && sha256sum -c "$R/build-layout.sha256")           # every line OK

# the Python server: a plain checkout of ffa80d7 in the home folder (on the USB stick)
git -C /data/build/Strata-src worktree add --detach /home/ps5/Strata-0210 ffa80d73133ea5c548aefe57889a16e8085a938f
sudo apt install python3-numpy python3-jinja2 python3-regex python3-yaml python3-tqdm \
  python3-requests python3-pil python3-psutil
```

The console ran the server with Ubuntu's own Python 3.14 and these packages (Ubuntu blocks `pip install` into the
system Python). Strata's `requirements.txt` lists the versions upstream pins, if you prefer a virtual environment.

The serve tree hashes were checked against a fresh upstream clone on a PC on 28 Nov 2026: all match.

## 5.3 The exact engine

```sh
cd /data/build/q38-iq3s-rebuild-20261110
bash q38_rebuild_combohc.sh 2>&1 | tee /data/build/q38_rebuild_combohc.log     # about 10 minutes with -j8
```

It configures and builds the base libraries (Strata's CMake, HIP, gfx1013), replays the recorded compiles and archives,
links, and prints the hashes. The 10 Nov rebuild matched 18 of 20 recorded hashes bit for bit; the linked binary was
`6650b1ce26a57a75fd467ac92c451430f5d729733b156238e361fa0322c5d18b` instead of the 6 Nov `26ac3d4c…` (a base library that
was never hashed differs). It gave the same answers; the variant builder checks against `6650b1ce…`. If your binary has a
third hash, check it with a run (step 8) and pass its hash as `Q38_EXACT_SHA`.

## 5.4 The variants

The patch lists are in `console/variants/r39.txt` (45 patches) and `r41.txt` (47: `r39` + `mirror-read` +
`mtp-sl-iq4xs`).

```sh
cd /data/build/q38-iq3s-rebuild-20261110
export Q38_EXACT_SHA=$(sha256sum /data/build/q38-iq3s-tune5-20261106/combohc-build/strata | cut -d' ' -f1)
python3 q38_variant_build.py r39 $(grep -v '^#' variants/r39.txt) 2>&1 | tail -5
python3 q38_variant_build.py r41 $(grep -v '^#' variants/r41.txt) 2>&1 | tail -5
```

Each build copies the build folders to `/data/build/q38-variants-20261110/NAME`, applies the patches, recompiles only
the changed objects and links `NAME/v/t5/combohc-build/strata`. It writes `NAME/variant.json` with the patch list and
every edited file's hash. It refuses to overwrite an existing variant. Stop the model server first: compiling needs the
RAM.

Check the drafter shortlist kernels of `r41` against the CPU reference (from `console/n12-exact/batch_i4.sh`):

```sh
VR=/data/build/q38-variants-20261110
/opt/rocm/bin/amdclang++ -O3 -std=c++20 --offload-arch=gfx1013 -x hip n12-exact/test_mtp_sl.hip \
  $VR/r41/v/t5/ecap-rank-build/ps5_mtp_sl.hip --hip-link -L/opt/rocm/lib -lamdhip64 -o /data/build/test_mtp_sl
/data/build/test_mtp_sl     # must print PASS
```

### Where the patch lists come from

The `variant.json` files of `r39` and `r41` were on the M.2 and were lost when the PS5 OS formatted it (13 Nov). The
lists were rebuilt from the batch scripts that built each variant (`console/n12-exact/batch_*.sh`) and the result notes:
`r22` (28 patches, `06-turns-and-ttft` results) → `r24` (+`hot-large-extra`, `spill-pool`) → `r27` (+`cache-shape`,
`hot-dev-margin`) → `r29` (+`pred-limit16`, `pred-late`, `dense-arena`) → `r30` (+`hot-cap`) → `r31` (+`pred-late-qd`)
→ `r32` (+`pred-late-thread`, `early-boost`, `mtp-keep`) → `r34` (+`hot-gtt`, `embed-compact`) → `r35`
(+`pooled-lazy`) → `r36`-`r38` (+`hc12`, then two versions of its kernel) → `r39` (+`bonus-ahead`). The count, 45,
matches the count recorded for `r39` on 13 Nov.

The console's copy of `q38_variant_patches.py` had four more module loaders than the copy that came back to the PC.
They are restored at the end of `console/q38_variant_patches.py`.

**Checked on a PC (28 Nov 2026):** all 47 patches of `r41` apply in order to the saved sources, every anchor found
exactly once:

```sh
# on a PC with this repository and a Strata clone that has ffa80d7, after building the serve tree as in 5.2:
python3 engine/tools/check_patch_chain.py --serve-tree <serve tree> \
  --layout engine/reconstruct-base/build-layout/data/build --builder console console/variants/r41.txt
# ... 47 of 47 patches applied
```

**Not checked yet:** compiling these variants from this repository, and that their binaries give the recorded
answers (step 8 lists the answer hashes). Do that before you trust a speed number.

## 5.5 What the patches do

Every patch is opt-in: with its environment variable unset, the engine runs the code it ran before. The configs in
step 7 set the variables. The groups:

| Group | Patches | Effect |
| --- | --- | --- |
| Memory limits | `gtt-limit`, `hot-gtt`, `dense-arena`, `embed-compact`, `hc12`, `pooled-lazy`, `lazy-kv`, `lazy-trim`, `kv-direct`, `hot-adapt`, `hot-adaptive`, `hot-cap`, `hot-soft`, `hot-fallback`, `hot-large-extra`, `hot-dev-margin` | fit 128K context and a large expert cache into 14 GB |
| SSD reads | `pred-diag`, `pred-ahead`, `pred-minw`, `pred-limit16`, `pred-late`, `pred-late-qd`, `pred-late-thread`, `early-boost`, `bonus-ahead`, `spill-pool`, `cache-shape`, `mirror-read` | read the next layer's likely experts while the GPU works |
| GPU kernels | `dense-mmv`, `shexp-mmv`, `expert-down`, `hc-v2`, `pk16-dense2`, `pk16-moe`, `lf-prof`, `lf-router`, `lf-host` | faster matrix-vector and prefill kernels for gfx1013 |
| Drafting | `mtp-release`, `mtp-nogate`, `mtp-sl`, `mtp-hcv2`, `mtp-keep`, `mtp-sl-iq4xs`, `logits-pos` | the model's own MTP layer drafts 3-4 tokens per step |
| Turns | `turn-fold`, `prefill-keep`, `turn-trace` | follow-up turns resume from a checkpoint |

Each module's docstring explains its patches; `console/n12-exact/RESULTS.md` has the measurement behind each one.
