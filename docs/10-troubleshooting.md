# 10. Troubleshooting

| What you see | Check | What to do |
| --- | --- | --- |
| `build-ssd.sh`: "has no ps5_autoloader/" | `git log -1 --format=%ad` in `~/strata-ps5` | The scripts from before 17 Dec 2026 asked for a folder that the ps5-linux image does not have ([issue #1](https://github.com/armen181/strata-ps5/issues/1)). `git pull`, then run it again: [03](03-linux-ssd.md#32-the-ps5-boot-files). |
| The TV stays black / the old system starts | which USB drive is plugged in | Only the SSD may be plugged in; the loader takes the first drive it finds. |
| "Gave up waiting for root file system device" | - | The enclosure's UAS mode: add `usb-storage.quirks=<vendor>:<product>:u` to `cmdline.txt` ([03](03-linux-ssd.md#37-if-linux-does-not-find-its-root-on-the-ssd)). |
| No network / unknown address | `ip -br a` on the TV console | The SSD system uses Ethernet by DHCP only. Check the cable; see your router's DHCP list. |
| `ssh` refuses the password for root | - | Root logins are off; log in as `ps5`. |
| `/data` empty after a restart | `lsblk -f`, `sudo ~/strata-ps5/linux/m2/prepare-m2.sh --check` | If `nvme0n1` has no `ps5-data` partition, the PS5 OS formatted it: [02](02-m2-ssd.md#if-the-drive-was-formatted-anyway). |
| The PS5 OS asks to format the M.2 | - | Decline. Power off. Check from Linux. |
| `qwen4.service` does not start | `systemctl status qwen4`, `journalctl -u qwen4` | `ConditionPathExists` not met: `/data/build/q4/ps5/q4serve.sh` is missing (step 7.1), or `/data` is not mounted. |
| "not ready after 180 s" | `tail /data/build/q4/server/server.log` | A cold first start can take longer: `qwen4-start` keeps a server that is still loading. Wait, then `q4serve.sh status`. |
| `amdgpu` page fault, GPU hang, an oops | `sudo dmesg -T \| tail -50` | Stop. Keep the logs. **Power the console off and on.** Never unload or reset `amdgpu`. |
| "no progress for 60 s" in the engine log, then an abort (`SIGABRT`) | the date of your engine build | An engine deadlock, fixed in the patch on 17 Dec 2026 ([issue #2](https://github.com/armen181/strata-ps5/issues/2)): [update the engine](05-engine.md#54-update-an-older-build). Until then, remove `STRATA_PS5_STAGE_GROW` from the config's `env` and restart the server. If it still happens after the update, `engine.log` now holds the call stack of every thread: please attach it to an issue. |
| The same prompt gives different answers with `temperature: 0` | the date of your engine build | Builds before 17 Dec 2026 sometimes used the previous words' n-gram data ([09](09-how-it-works.md#problems-found-and-fixed)): [update the engine](05-engine.md#54-update-an-older-build). Do not set `STRATA_VERIFY_DEVICE_PLAN` to `0` instead, as this page once said: two of three test runs with the old engine and that setting ended in a GPU page fault. [`repeatcheck.py`](../qwen4/tests/repeatcheck.py) tests for the problem. |
| Pictures fail, "hold was refused" in the engine log | free RAM | The engine could not free enough RAM for the reader (very long conversation and other RAM users). Start a new conversation, or stop other programs. |
| The reader's GPU memory is refused | `cat /proc/cmdline` | `amdgpu.no_system_mem_limit=1` is missing from the boot line. |
| int8 K/V refused at 256K ("no VRAM left"), GPU pauses of seconds | `cat /proc/cmdline` | `ttm.pages_limit=2621440` is missing. |
| `exact-check.sh` mismatch | which file differs | Engine source (`git -C /data/build/q4/Strata-v0229 status`), model files (hashes in [06](06-model.md)), the config's switches. Compare speeds only after it matches. |
| Answers at ~5 tok/s, and the engine log says "the graphics driver paused the GPU for ... ms" in every request | `grep "file tier reads" engine.log` | The engine reads the experts through Linux's file cache, which pushes the GPU's memory around. It chooses that when about 1.5 GiB of RAM or more would stay free after the start. `"STRATA_UNBUFFERED_LOAD": "1"` in the config's `env` makes it always read directly. |
| Slower than [08](08-tests.md) | `free -m`, other processes, `--long 6000` in the benchmark | A fresh server is ~20 % slower for its first answers. Builds, downloads or a second engine take RAM and M.2 bandwidth. |
| `timeout`, `sudo` or other tools crash in your shell | `echo $LD_PRELOAD` | Remove `LD_PRELOAD` from your shell; only the engine and the reader get it. |
| ROCm's `lld` fails with `libxml2.so.2` | `ls ~/compat` | [04.1](04-rocm.md#41-two-old-libraries-for-rocms-linker); build with `LD_LIBRARY_PATH=$HOME/compat:/opt/rocm/lib`. |
| `rocminfo` does not show gfx1013 | `ls -l /dev/kfd`, `id` | `ps5` must be in the `render` and `video` groups (log in again after adding). Do not install `amdgpu-dkms`. |
| `apt install` finds nothing | - | `sudo apt update` first: the SSD system keeps no package lists. |

After any GPU fault, reset, timeout or kernel oops: stop, keep the logs, power off and on. A soft reset has not been
reliable on this chip.
