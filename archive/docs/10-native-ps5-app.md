# 10. The native PS5 app (experimental)

Strata's expert-streaming engine rewritten as a PS5 homebrew title that runs in the PS5 OS, without Linux, with a Vulkan
GPU path (the PS5_Vulkan RADV port). Title ID `PPSA99584`. The code is in `native/`.

It works, but it is slow: the PS5 OS gives a homebrew process much slower SSD reads than Linux gets.

| Date | Model | Decode | How |
| --- | --- | ---: | --- |
| 10 Nov 2026 | IQ2_XS, models on PS5-formatted M.2 | 4.47 t/s | 46-token prompt, 32 tokens, exact routing (`decode_pair.py`) |
| 13 Nov 2026 | IQ3_S, read from the M.2 through a read-only mount into the title | 3.55 t/s | same method; 16 runs, the same answer every time |
| for comparison | IQ2_XS on Linux, same console | 34.2 t/s | [step 8](08-benchmark.md) |

Why it is slower: a title reads files at about 1.5-1.9 GB/s through the PS5 file system, and two readers on the same
file slow each other down to about 0.2 GB/s. Linux reads the raw NVMe device at about 5.3 GB/s. The two faster paths in
the PS5 OS (the raw device and the game I/O path) are closed to a homebrew process. Details:
`native/NATIVE_SPEED_HANDOVER.md` and `native/CURRENT_STATE.md`.

## What it needs

- The PS5 OS with a homebrew ELF loader already running (this console used etaHEN with `elfldr` on TCP 9021 and an
  FTP server). This repository does not include or explain the jailbreak.
- The models on **PS5-formatted** storage (the M.2 as PS5 extended storage, or internal storage). That is the
  opposite of the Linux setup: see [the M.2 page](02-m2-ssd.md#what-happened-during-this-project).
- On the PC: the open-source [ps5-payload-sdk](https://github.com/ps5-payload-dev/sdk) (`native/tools/setup_sdk.py`
  downloads release v0.42 and checks its SHA-256), CMake, Ninja, Python 3 with `numpy`, Vulkan headers. Check the
  SDK's license before you share built binaries.

## Build and test on a PC (no PS5 needed)

The native code uses Strata's headers (`include/`) and `third_party/ggml` from the folder above it, so it is built
inside a Strata checkout:

```sh
git clone https://github.com/Niko1221/Strata.git && cd Strata
git checkout ffa80d73133ea5c548aefe57889a16e8085a938f
cp -a /path/to/strata-ps5/native ps5-native
cmake -S ps5-native -B ps5-native/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=$(command -v python3)
cmake --build ps5-native/build -j 8
ctest --test-dir ps5-native/build --output-on-failure
```

Checked on 28 Nov 2026 on a Linux PC: **29 of 29 tests pass** (the Python used must have `numpy`; without it the two
NumPy reference tests fail).

## Build the title and run it on the console

These steps were run during the project, but not again from this repository:

```sh
python3 ps5-native/tools/setup_sdk.py                        # ps5-payload-sdk v0.42, SHA-256 checked
python3 ps5-native/tools/build_title.py --help               # build the title (eboot) and its payloads
python3 ps5-native/tools/build_title_deploy.py --help        # the deploy folder
python3 ps5-native/tools/deploy/upload_title.py HOST PORT USER PASSWORD PPSA99584 ARTIFACT   # FTP upload
bash ps5-native/tools/deploy/relaunch_m2.sh CONF             # restart the title with a config and the /m2 mount
python3 ps5-native/tools/deploy/decode_pair.py --help        # the 2-minute speed check
```

The title reads its settings from `/data/strata/engine.conf` on the console. The configs that were measured are under
`native/results/` on the original PC only (not in this repository); the keys are documented in
`native/include/ps5_native/title_config.hpp` and `native/CURRENT_STATE.md`. `native/README.md` and
`native/docs/CONSOLE_VALIDATION.md` are the detailed guides. `native/track.md` is the full log.

Prebuilt binaries (`ftpsrv.elf`, `relaunch.elf`, the eboot) are not in this repository. Get `ftpsrv` from
[ps5-payload-dev/ftpsrv](https://github.com/ps5-payload-dev/ftpsrv); build `relaunch.elf` from
`native/tools/deploy/relaunch.c`.

**Never touch `PPSA99000`** (another installed title on this console); the Strata title is `PPSA99584`.
