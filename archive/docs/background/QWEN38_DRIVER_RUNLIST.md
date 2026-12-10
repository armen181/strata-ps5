# PS5 runlist driver candidate — 2026-11-04

**Loaded and exercised after the user's physical restart.** Boot
`422511ed-4029-4c8d-a9ac-f5aa68da6493` has the expected candidate build ID and
runlist mask 3. The allocation trace, GPU byte check and Qwen inference passed.
No GPU page fault, cleanup oops or leaked GTT was recorded in these trials.
This does not prove the cause of the original corruption or sustained stability.

Postboot inference, memory-pressure findings and current run commands are in
`QWEN38_POSTBOOT.md`. A 131072-cell K8V4 configuration has
processed and answered a 130,999-token prompt. The measured decode result was
5.55 tok/s; 25 tok/s remains unverified.

That full-context trial ran for 1,370.4 seconds, including 1,360.9 seconds of
prefill. Its peak GTT was 6,220,279,808 bytes and cleanup returned GTT to
28,565,504 bytes. No GPU fault, cleanup oops, allocation failure or timeout was
recorded. This is a sustained success for the tested workload, not proof that
the original crash source was eliminated under every concurrent workload.

## Postboot driver measurements

| Trace | PASID calls | Per-VMID internal invalidations | New runlist helper | Runlist execution |
| --- | ---: | ---: | ---: | ---: |
| Allocate/free only | 9 | 0 | 20 | 21 |
| GPU byte verification | 37 | 0 | 69 | 74 |

The byte probe ran `hipMemset`, copied back and compared every byte of 3 MiB
and 4 MiB allocations. Both passed. GTT was 30,662,656 bytes before and after
each probe. The function trace had no buffer overruns or dropped events.
Compiler suffixes such as `execute_queues_cpsch.constprop.0` are included.
The workaround executes even though the original PASID lookup still records
no internal per-VMID flush during these probes.

Raw traces and probe logs:
`results/q38-postboot-2026-11-04`.
The later 8.7K, 35K and full-context inference evidence is in
`results/q38-full-context-2026-11-04`.

## What was measured

On clean boot `a88e0052-071c-4968-9d7e-2a7acc564757`, a small HIP program allocated
and freed 3 MiB and 4 MiB without launching a GPU kernel. Both allocations and
frees passed. Idle GTT returned to 32,759,808 bytes, with no kernel GPU faults.

An isolated function-graph trace selected the PASID flush function and its
per-VMID invalidation function. The captured raw trace records:

| Function | Calls |
| --- | ---: |
| `gmc_v10_0_flush_gpu_tlb_pasid` | 9 |
| `gmc_v10_0_flush_gpu_tlb_internal` | 0 |

The installed function's disassembly calls the internal invalidation only when
its ATC VMID/PASID lookup matches. This supports an empty lookup during this
allocation workload. Adding `13fc` to the existing predicate alone would not
repair an empty lookup. It does not prove the cause of the earlier corrupted
page-pointer crash, or establish behavior under every workload.

The initial standalone probe crashed in libc before main because rocRoller was
preloaded unnecessarily. Removing that preload produced the passing allocation
run. No KFD flush calls or GPU faults were recorded in the failed attempt.
The first trace setup also encountered instance-specific graph controls absent
from this kernel; the final helper uses an instance-local two-function filter.
The initial count parser missed `[amdgpu]` annotations. It was corrected and the
unchanged raw trace reparsed to obtain the counts above. The trace is saved.

## Implemented workaround

[gfx1013-runlist-flush.patch](../../linux/driver/gfx1013-runlist-flush.patch) adds an opt-in helper
at four explicit map/unmap sites: the KFD map and unmap ioctls and the SVM map
and unmap functions. It asks the hardware scheduler to rebuild the runlist so
the firmware can invalidate translations while reassigning VMIDs.

The mechanism comes from
[GabriWar's BC-250 investigation](https://github.com/GabriWar/bc250-rocm-working/blob/master/docs/24-flushing-the-tlb-by-rebuilding-the-runlist.md),
with the map/SVM extension described by
[akandr](https://github.com/akandr/bc250-rocm#1-kernel-module).
Their results are outside measurements. The PS5 trace above now confirms that
this port executes its new path; it does not reproduce their full experiments.

The helper requires PCI ID `13fc`, gfx10.1.3, hardware scheduling and no MES.
Its module parameter is read-only after loading:
`ps5_gfx1013_runlist_flush`, default 0, 1=unmap, 2=map, 3=both. The installed
configuration selects 3. Rebuild errors propagate to the mapping caller and
produce a kernel error recognized by the trial guard. The helper is not called
from generic `kfd_flush_tlb`, whose callers can already hold the DQM lock.
It asserts that lock is not held before taking it at the explicit call sites.
The trials now include a 22.8-minute, storage-heavy full-context inference pass;
concurrent workloads, preemption stress and longer operation remain unverified.

The candidate also contains the earlier `13fc` PASID predicate correction.
Routing remains top-10, and model weights and the file-staging engine are unchanged.

## Build and activation checks

The separate full module build passed against the installed 7.2.3 headers.
Native objtool validation and modpost passed. BTF was skipped because the
original `vmlinux` is unavailable. Compiler: GCC 15.2, compared with GCC 14.2 for
the running kernel. Sources are Linux 7.2.3 with PS5 patch snapshot
`a3e684661f534194091c85a45358e5b9540de33d`; the exact original full source tree
was not recovered.

All 1,141 imported symbol versions match the original module, with no new or
removed imports. Module dependencies and vermagic match. A separate install
copy has debug information removed; all 42 allocated ELF sections, including
code, data, symbol versions and the build ID, compare equal before/after stripping.

Install module SHA-256:
`314817fc5549eb5d7ebe5191784aa17f3558b08286039d68237373b722cdcb0b`.
Unstripped build SHA-256:
`187c2931d8683d9ef1616e943491773e34482cfb73e130d0c3dd1010a75c49a0`.

Installed paths:

- `/lib/modules/7.2.3/updates/ps5-q38/amdgpu.ko` — selected by depmod for next boot.
- `/etc/modprobe.d/ps5-q38-runlist.conf` — selects the explicit mask 3.
- `/data/build/ps5-driver-runlist/activation/state.json` — hashes and activation record.
- `/data/build/ps5-driver-runlist/activation/amdgpu.original.ko` — additional backup.

The original module remains at its original kernel path. The running module's
build ID was checked unchanged after installation. Hashes of `bzImage`,
`initrd.img`, `cmdline.txt` and `vram.txt` were checked unchanged. The inspected
initramfs contains no amdgpu module, so this console loads it from the root
module tree. No image rebuild, root change, firmware replacement, repartition,
live unload, GPU reset or automatic reboot was performed.

Five CPU-only activation/parser tests passed locally and on PS5, including
install/rollback, preserved user configuration, rollback refusal after a user
edit, failure cleanup and the real trace's module annotation. Three guard tests
also passed locally and on PS5. The live post-install preflight correctly
refused the old loaded driver before opening a GPU context.

## Check a subsequent boot

First check state, as `ps5`:

```sh
python3 /data/build/ps5_driver_install.py --status
python3 /data/build/q38_stage_bench.py --check-driver
```

The loaded build note must match `candidate.json`, and the runlist parameter
must read `3`. Then trace the patched allocation path and perform a byte check:

```sh
sudo python3 /data/build/trace_gfx1013_alloc.py --runlist
sudo python3 /data/build/trace_gfx1013_alloc.py --runlist --verify
```

The wrapper runs the probe as `ps5`, monitors the kernel and stops on faults.
Check that the helper and `execute_queues_cpsch` actually execute, that the GPU
byte check passes, that cleanup returns GTT to idle, and that the kernel stays
clean. A successful allocation-only run does not validate GPU computation.

Only then resume the baseline/control/stage sequence in
`QWEN38_FILE_GPU_STAGE.md`. Stop after any fault. Full
128K input and decode have now passed; the 25 tok/s target remains unverified.

Rollback selection for the following boot:

```sh
sudo python3 /data/build/ps5_driver_install.py --rollback
```

Then physically restart and relaunch Linux. Rollback preserves the running
driver until restart and refuses to remove files edited since installation.

Rebuild without installing:

```sh
PS5_DRIVER_RUNLIST=1 PS5_DRIVER_BUILD_MODULE=1 bash /data/build/build_ps5_driver_candidate.sh
```

Evidence: `results/q38-driver-runlist-2026-11-04`.
Helpers: [ps5_driver_install.py](../../linux/driver/ps5_driver_install.py),
`prepare_ps5_driver_candidate.py`,
`gfx1013_alloc_probe.cpp`,
`run_gfx1013_alloc_probe.py`,
[trace_gfx1013_alloc.py](../../linux/driver/trace_gfx1013_alloc.py).
