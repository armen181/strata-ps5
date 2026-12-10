# 13. Troubleshooting

| What you see | Check | What to do |
| --- | --- | --- |
| `/data` is empty or not mounted after a restart | `lsblk -f`, `sudo ./linux/m2/prepare-m2.sh --check` | If `nvme0n1` has no `ps5-data` partition, the PS5 OS formatted it: [02-m2-ssd.md](02-m2-ssd.md#if-the-drive-was-formatted-anyway). |
| The PS5 OS asks to format the M.2 | - | Decline. Power off. Check from Linux. |
| The server refuses to start at the driver check | `python3 q38_stage_bench.py --check-driver`, `cat /sys/module/amdgpu/parameters/ps5_gfx1013_runlist_flush` | The driver of step 3 is not loaded, or GTT is still in use. Stop all engines; power off and on if needed. |
| `amdgpu` page fault, oops, GPU hang | `sudo dmesg -T \| tail -50` | Stop. Keep the logs. Power the console off and on. Never unload or reset `amdgpu`. |
| The server stops by itself | `/data/models/q38-iq3s-tune6-server/server.log` | GTT or free RAM hit the guard: stop other GPU or memory users (desktop: `sudo systemctl stop gdm`, downloads, builds). |
| `demand overlap: selected expert read/plan failed` | engine log | The engine lacks `spill-pool`, or the config lacks `STRATA_PS5_SPILL_POOL=16`. Use `r39`/`r41` with the shipped configs. |
| `demand plan rejected: … missing_aliases` | context size | Use 128K; 256K cannot decode, 204K works but is slower. |
| `r39` refuses `STRATA_PS5_MTP_SL` with IQ2_XS | engine log | IQ2_XS needs `r41` (`mtp-sl-iq4xs`). |
| `timeout`, `sudo` or other tools crash in your shell | `echo $LD_PRELOAD` | Remove `LD_PRELOAD` from your shell. The runner sets it for the engine only. |
| `q38_variant_build.py`: `build and verify the exact combohc binary first` | `sha256sum .../combohc-build/strata` | Set `Q38_EXACT_SHA` to your rebuilt binary's hash after checking it (step 5.3). |
| `q38_variant_build.py`: `anchor found 0 times` | the patch name in the message | The patch list order or a module version is wrong. Run `engine/tools/check_patch_chain.py` on a PC. |
| Answer hash differs from the table in step 8 | `checks/LABEL.json` | The engine or config differs from the measured one. Do not compare speeds until it matches. |
| Decode slower than expected | `decode timing` line in the engine log, `decode_mb_per_tok` | Fresh server? First request? Nothing else reading the M.2? The drive varies 3-7% between runs. |
| ROCm's `lld` fails with `libxml2.so.2` | `ls ~/compat` | Step 4.2. |
| `rocminfo` does not show gfx1013 | `ls -l /dev/kfd`, group membership | Add `ps5` to the `render` and `video` groups, log in again. Do not install `amdgpu-dkms`. |

After any GPU fault, reset, timeout or kernel oops: stop, keep the logs, power off and on. A soft reset has not been
reliable on this chip.
