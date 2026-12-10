# 14. What was checked, and what was not

The M.2 was formatted by the PS5 OS on 13 Nov 2026, after the last measurements. Everything under `/data` on the
console (models, packs, engine builds) is gone. This repository was assembled on 28 Nov 2026 from the files on the PC.
So the console steps below have not been run again from this repository.

## Checked when this repository was made (28 Nov 2026, on a Linux PC)

| What | How | Result |
| --- | --- | --- |
| The engine's base tree can be rebuilt from public upstream | Strata `ffa80d7` + `serve-base/mmq-candidate-full.patch` + the 6 extra files, then `sha256sum -c serve-tree.sha256` | all hashes match |
| The `r41` patch list applies | `engine/tools/check_patch_chain.py` on the saved sources, 47 patches in order | 47 of 47, every anchor found exactly once |
| The expert profile is the one the measurements used | `data/expert-profile.bin` at `ffa80d7` against the copy saved on 7 Nov | identical (sha256 `8f59b4aa…`) |
| The native app builds and its host tests pass | inside a clean Strata `ffa80d7` checkout as `ps5-native/`, `ctest` | 29 of 29 pass (with `numpy`) |
| No secrets, no personal paths, no LAN addresses, no large files | `tools/check-publish.sh` | clean |

## Measured on the console during the project

| What | When |
| --- | --- |
| The M.2 layout of step 2, PS5 OS boots without a format prompt | 1 Nov 2026 |
| ROCm 7.2.4 + gfx1013 rocBLAS, GEMM checks, Strata HIP builds | 1 Nov 2026 |
| The driver fix (step 3) installed and in use | from 4 Nov 2026 |
| The exact engine rebuilt from these sources (`6650b1ce…`, same answers as the 6 Nov binary) | 10 Nov 2026 |
| `r39` / `r41` built by `q38_variant_build.py`, every number in step 8, the answer hashes | 12-13 Nov 2026 |
| The native app on IQ2_XS (4.47 t/s) and IQ3_S (3.55 t/s) | 10 and 13 Nov 2026 |

## Not checked

- Compiling `r39` / `r41` from **this repository's** copies on a PS5, and getting the answer hashes of step 8. The patch
  lists were rebuilt from the batch scripts, because the console's `variant.json` files were lost.
- The four module loaders restored at the end of `console/q38_variant_patches.py` (they were only on the console).
- `prepare-m2.sh` itself (written for this repository; it runs the same commands that made the tested layout).
- The exact commit of boondocklabs' `gfx1013-cyanskillfish` branch used for rocBLAS (the branch name was recorded,
  not the commit).
- The minimal image of step 11 on a real boot.
- The Qwen3.6 path after the 10 Nov M.2 loss.
- Why the PS5 OS formatted the M.2 on 8 Nov.

If you run any of these, please add what you measured, with the date, the hardware and the exact command.
