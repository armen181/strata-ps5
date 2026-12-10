# PS5 GPU driver crash investigation — 2026-11-03

The previous boot had **GPU write faults followed by a kernel cleanup crash**.
The installed driver also excludes this PS5's PCI device ID from an existing
gfx1013 TLB workaround. That omission is confirmed in its machine code. Its role
in the original GPU faults remains **unconfirmed static analysis**.

Follow-up, 2026-11-04: read [QWEN38_DRIVER_RUNLIST.md](QWEN38_DRIVER_RUNLIST.md).
An allocation-only probe measured nine PASID flush requests and zero per-VMID
invalidations. After the user's restart, the separate runlist candidate is now
loaded with mask 3. The runlist trace, GPU byte checks and Qwen inference have
passed without GPU faults or leaked GTT. A 130,999-token inference trial ran for
22.8 minutes with a 6.22 GB GTT peak and cleanly returned GTT to idle. The
original crash's cause remains unproven. Read
`QWEN38_POSTBOOT.md` for current measurements.

## What the console actually recorded

Previous boot: `9a2b95aa-db0b-4be9-a84a-3e4e999c5923`.

| Uptime | Event |
| --- | --- |
| 340.762 s | GPU faults attributed to `strata`, PID 4010. |
| 707.537 s | Another GPU fault series attributed to `strata`, PID 6650. |
| 1004.803 s | Kernel general protection fault in the KFD cleanup workqueue. |

The GPU faults were writes from the TCP client through UTCL2, VMID 8, ring 40.
Status was `0x00841051`, permission faults `0x5`, write `0x1`, walker and mapping
errors both zero. These fields identify a GPU access fault; they do not identify
which engine allocation or kernel caused it.

The later crash was in `amdgpu_ttm_tt_unpopulate+0x4b`, called by
`kfd_process_wq_release` while freeing outstanding buffer objects. Disassembly
shows a store through an entry from the TTM page-pointer array. The pointer in
RDX was `0xbb3f3ba2ba9fbc53`; the faulting address was that value plus `0x18`.
This is a corrupted, noncanonical pointer. A NULL check would not repair it.

Afterward, 3,941,916,672 bytes of GTT remained allocated. Opening KFD from a
later legacy test blocked in `kfd_create_process -> __flush_workqueue`.
This explains why subsequent starts hung on that boot. It does not establish
what originally corrupted the page-pointer data.

No OOM-killer event was found in the inspected previous-boot kernel journal.
One saved runner configuration used context 2048, cache 2000 and prefill 512;
that alone does not establish memory exhaustion or the exact command of each
faulting PID. The earlier retry scripts also used timeouts and forced kills.
Do not reuse their retry behavior after a GPU fault.

## Confirmed driver mismatch

The console has PCI GPU `1002:13fc`, gfx1013, kernel `7.2.3`. Its installed
`amdgpu.ko` SHA-256 is
`81d8154359ea6ddeffb4567e0d846abfff18d5ea940b78cd3f5baa4d680a4f33`.

`gmc_v10_0_flush_gpu_tlb_pasid` enables `gfx1013_pasid_path` only for devices
`13fe` and `13fb`. Installed disassembly contains those two comparisons and no
path accepting `13fc`. The source in the
[PS5 patch snapshot before the kernel's build date](https://github.com/ps5-linux/ps5-linux-patches/blob/a3e684661f534194091c85a45358e5b9540de33d/linux.patch)
has the same predicate. The current upstream patch inspected also has it.

The excluded path changes GFXHUB PASID type-2 invalidation to type 0, takes the
invalidation semaphore and avoids a KIQ register-write route. The startup
message `PASID-only CPU type-0 invalidation` is printed for all gfx1013 devices,
so seeing that message does not mean this particular path was enabled.

There is a second question. The function first scans ATC VMID-to-PASID registers;
if none match, neither path flushes a VMID. Independent BC-250 investigations
report that this scan matches zero VMIDs under hardware scheduling, and that
freed/reallocated memory can then use stale physical translations. They report
a workaround that rebuilds the compute runlist on unmap and map:

- [GabriWar's mechanism and counterbalanced experiment](https://github.com/GabriWar/bc250-rocm-working/blob/master/docs/24-flushing-the-tlb-by-rebuilding-the-runlist.md).
- [akandr's follow-up, including SVM map and unmap](https://github.com/akandr/bc250-rocm#1-kernel-module).

Those are outside measurements on BC-250, **not measurements on this PS5**.
The installed PS5 module exposes neither their runlist-flush parameter nor
their named helper. Scheduling policy here is 0 (hardware scheduling).
Adding `13fc` does not fix a scan that matches zero VMIDs. The follow-up probe
now records nine PASID calls and zero internal invalidations on this console;
see the linked runlist report. The small patch alone is not a complete proven fix.

Stale translations are a plausible explanation for GPU writes and corrupted
cleanup data. An engine buffer overrun, lifetime bug, or a separate driver race
could also produce corruption. Allocation/dispatch tracing at the first fault
is still needed to separate them. The NVMe throughput measurements do not
explain the permission fault. Boot-time SDMA fence warnings predate any new
model run and are separate evidence; the runner keeps `HSA_ENABLE_SDMA=0`.

## Changes prepared

- [gfx1013-pasid-13fc.patch](../../linux/driver/gfx1013-pasid-13fc.patch) adds the console's device
  ID to the existing predicate. It retains the gfx10.1.3 IP check and both
  existing IDs. It makes no broader scheduler or firmware change.
- [build_ps5_driver_candidate.sh](../../linux/driver/build_ps5_driver_candidate.sh) downloads the
  checksum-verified Linux 7.2.3 sources and the pinned PS5 patch snapshot, then
  compiles in `/data/build/ps5-driver-13fc` against the installed kernel headers.
  `PS5_DRIVER_BUILD_MODULE=1` also builds the complete candidate module. The
  helper has no install, boot-edit, firmware-replacement or reset step.
- [q38_stage_bench.py](../../console/q38_stage_bench.py) now checks the kernel journal before
  launch, checks new entries once per second, and checks cleanup after exit.
  It records faults and refuses further trials on the same faulted boot. A
  successful model exit cannot hide a kernel fault. It also rejects leftover
  GTT allocations above 512 MiB after cleanup. These checks contain retries;
  they cannot prevent a GPU write from corrupting memory before it is reported.

The corrected `gmc_v10_0.o` compiled on the PS5, exit 0. Its disassembly accepts
the `13fb..13fc` range plus `13fe`, retaining the IP-version check. Object
SHA-256: `4f56c9d6aad65764ac3f82194f91b848c63d448b3521aed52f32489f846c69e8`.

The complete candidate module also built, exit 0, including native objtool
validation and modpost. Its vermagic matches the installed module:
`7.2.3 SMP preempt mod_unload modversions`. The candidate is at
`/data/build/ps5-driver-13fc/linux-7.2.3/drivers/gpu/drm/amd/amdgpu/amdgpu.ko`,
SHA-256 `c77e5b04efe6d44c38f870610df3d40e9f22c4092cca7644e13edfa9b695ba4b`.
It has **not been installed or loaded**.

Initial full-build attempts exposed missing trace include paths and an ARM64
objtool in the installed x86 kernel headers. The helper now supplies a private
trace search path and builds a native x86 objtool in the candidate directory.
The installed headers were not edited. A subsequent tool-build invocation error
was corrected before the successful complete build. All attempt logs are saved.

The compiler is GCC 15.2; the running kernel used GCC 14.2. Module BTF generation
was skipped because the original `vmlinux` is unavailable. The patch snapshot
is a reconstruction from before the build date, not a recovered copy of the
original complete source tree. Compilation and matching version metadata are
not runtime validation. Those limits must remain visible before installation.

Three CPU-only guard regression tests passed locally and on the PS5. They check the saved PS5 faults,
journal cursor handling and unreadable-log refusal, and a real harmless CPU
child whose exit 0 must still be rejected when a late kernel fault is injected.

On the restarted console, `--check-driver` passed without opening a GPU context:
boot `a88e0052-071c-4968-9d7e-2a7acc564757`, GTT 32,759,808 bytes, available RAM
13,827,198,976 bytes, and no recorded kernel faults. This is an idle health check,
not evidence that inference or the candidate driver works.

## Postboot validation

The separate map/unmap runlist candidate has passed the loaded-code check,
allocation trace, GPU byte check and baseline/control/staging inference.
Read `QWEN38_POSTBOOT.md`. Buffered file reads also exposed
memory pressure: a full-GPU trial recorded a `kswapd0` order-0 allocation warning
and its journal monitor timed out. It terminated cleanly, without a GPU fault.
This is separate from the previous corrupted-pointer crash. A persistent journal
follower, pressure guard, bounded ordinary-RAM tier and direct NVMe reads were
added and exercised. No live unload/rebind or GPU reset was attempted.

Full 128K input and decode have passed. The measured decode result in the
full-context trial was 5.55 tok/s; 25 tok/s remains unverified. The original
module, baseline engine, model routing and boot files are preserved.

Raw evidence: `results/q38-file-stage-2026-11-03`,
especially `previous-boot-fault-details.log`,
`installed-pasid-flush-disassembly.txt`, `installed-cleanup-and-module.txt`,
`candidate-pasid-flush-disassembly.txt`, `driver-candidate-object-build.log`,
`driver-candidate-final-audit.txt`, `driver-build-attempts.tar.gz`,
`driver-guard-test.log`, `driver-guard-test-ps5.log`, and
`restarted-driver-preflight.log`.
