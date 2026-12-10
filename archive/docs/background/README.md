# Background reports

The original reports written during the project (1-13 Nov 2026), kept as they were except that LAN addresses and home
folders were replaced by placeholders, and links now point to the file's place in this repository or, when the file is
not in it (raw results, Strata sources), show its old path as plain text. They are the record behind the guide in
`docs/`.

Paths in them refer to the original working copy: `ps5/...` is now mostly `console/`, `linux/` or `other-models/`
in this repository, and `ps5-native/...` is `native/...`. Where a report and the guide disagree, the guide is newer.

| Report | What it covers |
| --- | --- |
| `PS5_STRATA_ANALYSIS.md` | 1 Nov: can Strata run on a PS5 at all; the options considered |
| `PS5_GFX1013_PORT.md` | 1 Nov: ROCm, the gfx1013 rocBLAS build, the first Strata HIP build |
| `CRITICAL_M2_PS5_STORAGE.md` | 1 Nov: the M.2 layout and the rules for it |
| `PS5_QWEN36_IQ2M.md` | 2-5 Nov: Qwen3.6-35B-A3B at 128K |
| `QWEN38_DRIVER_CRASH.md`, `QWEN38_DRIVER_RUNLIST.md` | 3-4 Nov: the GPU fault and the driver fix |
| `MINIMAL_OS_PLAN.md` | 5-6 Nov: the small Linux image |
| `QWEN38_IQ2_XS_TUNE1_2026-11-07.md` | 7 Nov: IQ2_XS tuning (with expert skipping) |
| `PS5_64GB_SSD_ASSESSMENT_2026-11-08.md` | 8 Nov: why a cheap USB SSD does not help |
| `PS5_NATIVE_STRATA_FEASIBILITY_2026-11-08.md` | 8 Nov: the native PS5 app plan |
| `PS5_LINUX_STRATA_SETUP.md` | 8 Nov: the first setup guide (superseded by `docs/`) |
| `QWEN38_IQ3_S_REBUILD_40_350_2026-11-10.md` | 10-11 Nov: the rebuild after the M.2 loss and the 40/350 work |

The exact-mode work of 12-13 Nov, the current configs and every measured arm are in `console/n12-exact/`
(`SETUP.md`, `RESULTS.md`, `DECODE_INVESTIGATION.md`).
