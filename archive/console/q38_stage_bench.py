#!/usr/bin/env python3
"""Run on PS5 Linux. Bounded, opt-in Qwen3.8 staging experiment; --plan never opens the GPU.

Each invocation runs ONE variant. Compare baseline/control/stage in repeated, alternating order.
The default three-token input is a transport smoke test, not a chat-quality or 128K benchmark.
"""
import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

BASE = Path('/data/build/Strata-q38-file-stage')
GTT = Path('/sys/class/drm/card0/device/mem_info_gtt_used')
FAULT_BOOT = Path('/data/build/q38-stage-driver-fault.boot-id')
BOOT_ID = Path('/proc/sys/kernel/random/boot_id')


def kernel_fault(message):
    # Ignore the boot-time SDMA fence fallback warning. A protection fault or
    # failed compute recovery makes subsequent trials on this boot unsafe.
    if re.search(r'Oops:|BUG:|general protection fault|Kernel panic', message, re.I):
        return True
    return bool(re.search(r'amdgpu|kfd|ttm|gfxhub|mmhub', message, re.I) and re.search(
        r'page fault|VM fault|GPU fault|GPU reset|GPU recovery|'
        r'ring .*time(?:d? ?out)|preemption.*time(?:d? ?out)|kfd_hws_hang|runlist.*failed', message, re.I))


class KernelJournal:
    """Read new kernel messages by journal cursor; no privileged GPU access."""

    def __init__(self):
        self.cursor = None
        self.events = []
        self.pressure_events = []
        self.stream = None
        self.pending = b''

    @contextlib.contextmanager
    def follow(self):
        # Start before loading the model. Forking and paging journalctl once a
        # second can itself block under memory pressure and delay the guard.
        cmd = ['journalctl', '-k', '-b', '--follow', '--no-pager', '--quiet', '-o', 'json',
               '--after-cursor', self.cursor]
        self.stream = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        os.set_blocking(self.stream.stdout.fileno(), False)
        try:
            yield
        finally:
            self.stream.terminate()
            try:
                self.stream.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.stream.kill()
                self.stream.wait(timeout=2)
            self.stream.stdout.close()
            self.stream = None

    def poll(self):
        if self.stream is not None:
            if self.stream.poll() is not None:
                raise RuntimeError('kernel journal follower exited')
            while True:
                try:
                    chunk = os.read(self.stream.stdout.fileno(), 65536)
                except BlockingIOError:
                    break
                if not chunk:
                    raise RuntimeError('kernel journal follower closed its output')
                self.pending += chunk
            lines = self.pending.split(b'\n')
            self.pending = lines.pop()
            return self.consume([json.loads(line) for line in lines if line.strip()])
        cmd = ['journalctl', '-k', '-b', '--no-pager', '--quiet', '-o', 'json']
        if self.cursor:
            cmd += ['--after-cursor', self.cursor]
        try:
            output = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f'cannot read the kernel journal: {exc}') from exc
        rows = [json.loads(line) for line in output.stdout.splitlines() if line.strip()]
        if self.cursor is None and not rows:
            raise RuntimeError('kernel journal is not readable; run as ps5 with the adm group')
        return self.consume(rows)

    def consume(self, rows):
        found = []
        for row in rows:
            self.cursor = row['__CURSOR']
            message = row.get('MESSAGE', '')
            if not isinstance(message, str):
                raise RuntimeError('unexpected non-text kernel journal entry')
            if kernel_fault(message):
                found.append({'monotonic_us': row.get('__MONOTONIC_TIMESTAMP'), 'message': message})
            if re.search(r'page allocation failure|out of memory|oom-kill|Killed process', message, re.I):
                self.pressure_events.append({'monotonic_us': row.get('__MONOTONIC_TIMESTAMP'), 'message': message})
        self.events.extend(found)
        return found


def mark_fault_boot():
    FAULT_BOOT.write_text(BOOT_ID.read_text().strip() + '\n')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=['baseline', 'control', 'stage'], default='stage')
    p.add_argument('--binary', type=Path, help='explicit experimental binary; preserves the known-good default')
    p.add_argument('--plan', action='store_true', help='print command and settings; do not inspect/launch GPU')
    p.add_argument('--check-driver', action='store_true', help='check idle state and kernel log without launching the model')
    p.add_argument('--slots', type=int, choices=range(1, 65), default=16, metavar='1..64')
    p.add_argument('--share', type=float, default=0.5)
    p.add_argument('--pcie-mode', choices=['kernel', 'direct'], default='kernel',
                   help='direct shared-RAM reads require the experimental demand cache')
    p.add_argument('--cache', type=int, default=64)
    p.add_argument('--context', type=int, default=2048)
    p.add_argument('--kv', choices=['fp16', 'int8', 'k8v4'], default='fp16')
    p.add_argument('--max-new', type=int, default=32)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--prefill', type=int, default=128)
    p.add_argument('--lookahead', choices=['on', 'off', 'measure'], default='on',
                   help='routing predictor/page warming; measure needs the patched diagnostic binary')
    p.add_argument('--spec-min-p', type=float, default=0.5)
    p.add_argument('--lookup-max-t', type=int, default=0,
                   help='widest prompt-lookup window; 0 keeps the released short-window behavior')
    p.add_argument('--stop-eos', action='store_true', help='stop at the first end-of-turn token')
    p.add_argument('--verify-one', action='store_true',
                   help='diagnostic: one verified row per round; disables suffix drafts, never forces output IDs')
    p.add_argument('--resident-gib', type=float, default=0,
                   help='bounded ordinary-RAM hot expert tier; does not pin another copy in GPU memory')
    p.add_argument('--resident-pin', action=argparse.BooleanOptionalAction, default=False,
                   help='experimental: map the bounded RAM tier for direct GPU reads')
    p.add_argument('--resident-headroom-gib', type=float,
                   help='experimental demand cache only: 2..4 GiB allocation reserve; runtime guards stay unchanged')
    p.add_argument('--paced-pin', action='store_true',
                   help='explicit paced registration for bounded mapped expert RAM; keeps the allocation reserve')
    p.add_argument('--startup-cache-release', action='store_true',
                   help='release only model startup file cache before paced registration; patched binary only')
    p.add_argument('--file-io', choices=['cache', 'direct'], default='cache')
    p.add_argument('--io-stats', action='store_true',
                   help='measure page-cache residency and direct-read wait time (diagnostic overhead)')
    p.add_argument('--decode-io-stats', action='store_true',
                   help='inclusive verifier file-copy bytes; requires an explicit diagnostic binary')
    p.add_argument('--routing-trace', type=Path, help='write the engine routing trace for offline analysis')
    p.add_argument('--dispatch-report', type=Path, help='write chosen kernel paths at exit; explicit binary only')
    p.add_argument('--draft-model', type=Path, help='compatible Flash-Next DFlash2 pack, opt-in')
    p.add_argument('--draft-vocab', type=Path, help='DFlash2 vocabulary shipped by the same Strata revision')
    p.add_argument('--draft-head', choices=['subset', 'native'], default='subset')
    p.add_argument('--draft-conf', type=float, default=0, help='DFlash2 confidence cutoff; release CLI default 0')
    p.add_argument('--mtp', type=Path, help='compatible native Flash-Next MTP runtime directory, opt-in')
    p.add_argument('--mtp-window', type=int, default=2048, help='draft attention window; target context is unchanged')
    p.add_argument('--mtp-hnorm', choices=['pooled', 'stream'], default='pooled')
    p.add_argument('--mtp-full-head', action='store_true', help='reuse target head instead of allocating a subset head')
    p.add_argument('--mtp-draft-vocab', type=Path, help='native MTP head vocabulary subset; saves memory with English-only IDs')
    p.add_argument('--mtp-mapped', action='store_true', help='opt-in patched HIP MTP experts in immutable registered RAM')
    p.add_argument('--spec', type=int, choices=range(2, 9), default=2, metavar='2..8')
    p.add_argument('--release-prefill', action='store_true',
                   help='release CLI prompt scratch before decode; requires the memory candidate binary')
    p.add_argument('--demand-cache', action='store_true',
                   help='experimental window-protected demand cache; requires bounded direct RAM and explicit binary')
    p.add_argument('--stream-copy', action='store_true', help='opt-in AVX2 expert copies; demand cache only')
    p.add_argument('--demand-direct-io', action='store_true', help='patched Linux: aligned AIO into registered cache slots')
    p.add_argument('--demand-overlap', action='store_true', help='experimental: compute protected hits while direct demand reads run')
    p.add_argument('--demand-overlap-serial', action='store_true', help='diagnostic: same hot/cold plan, published after reads')
    p.add_argument('--demand-split', action='store_true', help='patched experiment: two completed cold batches on the existing flags')
    p.add_argument('--demand-queued', action='store_true', help='patched experiment: one full AIO queue with early first-half release')
    p.add_argument('--demand-policy', choices=['cycle-frequency'], help='opt-in exact-routing cache eviction policy')
    p.add_argument('--demand-ahead', type=int, choices=range(1, 9), metavar='1..8',
                   help='bounded exact-routing NVMe predictions; explicit patched demand-overlap binary only')
    p.add_argument('--predict-probe', type=Path, help='read-only demand-miss prediction/timing trace; explicit patched overlap binary only')
    p.add_argument('--grouped-v1', action='store_true', help='explicit experiment: full expert group grid and separate activation passes')
    p.add_argument('--gu-swiglu', action='store_true', help='explicit experiment: fuse compatible expert gate/up and activation quantization')
    p.add_argument('--expert-mode', type=int, choices=[0, 1, 2, 4, 8], help='explicit expert kernel layout experiment')
    p.add_argument('--cold-grid', type=int, choices=[0, 4, 8, 16, 32], help='patched verifier cold expert grid; 0 means full capacity')
    p.add_argument('--fuse-wait', action='store_true', help='explicit experiment: fold plan/row waits into copies')
    p.add_argument('--fuse-hits', action='store_true', help='explicit experiment: fold GPU row addition into the combine')
    p.add_argument('--quant-fusion', action='store_true', help='explicit experiment: producers write activation quantization')
    p.add_argument('--quant-dedup', action='store_true', help='explicit experiment: reuse compatible shared/expert quantization')
    p.add_argument('--cold-cache-gib', type=float, default=0,
                   help='0 or 0.5..2 GiB ordinary-RAM victim cache; mapped demand cache only')
    p.add_argument('--device-stage-blobs', type=int, choices=[16, 32, 64, 128], default=16,
                   help='total device copy slots across both verifier groups; patched binary only')
    p.add_argument('--expert-profile', type=Path, default=Path('/home/ps5/Strata/data/expert-profile.bin'))
    p.add_argument('--pack', type=Path, default=Path('/data/models/qwen38-iq2-xs/pack'),
                   help='optional separately verified pack, including a contiguous expert sidecar')
    p.add_argument('--no-fallback-drafts', action='store_true',
                   help='opt-in engine fix: no placeholder draft rows without a real drafter; lookup remains available')
    p.add_argument('--tokens-file', type=Path, help='pretokenized meaningful prompt for quality/performance tests')
    p.add_argument('--follow-file', type=Path, help='fixed continuation token IDs for matched-input tests')
    p.add_argument('--timeout', type=int, default=300)
    p.add_argument('--output-dir', type=Path, default=Path('/data/models/q38-stage-results'))
    return p


def configure(a):
    if (not 0 < a.share <= 1 or a.cache <= 0 or a.context < 128 or a.max_new < 2
            or a.workers < 1 or a.timeout < 1 or a.prefill < 1 or not 0 <= a.spec_min_p <= 1
            or not 0 <= a.lookup_max_t <= 16):
        raise ValueError('invalid share, cache, context, token count, workers, or timeout')
    if not 0 <= a.resident_gib <= 5 or (a.file_io == 'direct' and a.resident_gib <= 0):
        raise ValueError('resident GiB must be 0..5; direct expert reads require a positive bounded RAM tier')
    if a.resident_gib > 4 and (not (a.demand_cache or a.paced_pin) or (a.resident_pin and not a.paced_pin)
                             or a.prefill > 1024):
        raise ValueError('RAM above 4 GiB requires demand cache, paced mapping or pageable RAM, and prefill <= 1024')
    if a.resident_headroom_gib is not None and (not a.binary or not (a.demand_cache or a.paced_pin)
            or not 2 <= a.resident_headroom_gib <= 4
            or (a.resident_pin and a.resident_gib > 3.5 and not a.paced_pin)):
        raise ValueError('allocation reserve needs demand cache, 2..4 GiB, and explicit pacing above 3.5 GiB mapped')
    if a.paced_pin and (not a.binary or not a.resident_pin or a.variant != 'stage'
                       or a.resident_gib <= 0 or a.file_io != 'direct' or a.lookahead != 'off'):
        raise ValueError('paced registration requires explicit binary, bounded mapped direct RAM, stage, and lookahead off')
    if a.startup_cache_release and not a.paced_pin:
        raise ValueError('startup cache release requires explicit paced registration')
    if a.no_fallback_drafts and a.variant == 'baseline':
        raise ValueError('the original binary has no --no-fallback-drafts flag; use --verify-one for its diagnostic comparison')
    if a.binary and (not a.binary.is_absolute() or a.variant == 'baseline'):
        raise ValueError('experimental binary must be absolute and cannot replace the baseline variant')
    if (a.decode_io_stats or a.lookahead == 'measure') and not a.binary:
        raise ValueError('new diagnostics require an explicit patched --binary')
    if a.dispatch_report and (not a.binary or not a.dispatch_report.is_absolute()):
        raise ValueError('dispatch report requires explicit --binary and an absolute output path')
    if a.release_prefill and not a.binary:
        raise ValueError('prefill release requires an explicit patched --binary')
    if a.device_stage_blobs != 16 and not a.binary:
        raise ValueError('device stage sizing requires an explicit patched --binary')
    if a.demand_cache and (not a.binary or a.variant != 'stage'
                           or a.resident_gib <= 0 or a.file_io != 'direct' or a.lookahead != 'off'):
        raise ValueError('demand cache requires explicit --binary, stage, bounded direct RAM, and lookahead off')
    if a.pcie_mode == 'direct' and (not a.demand_cache or not a.resident_pin):
        raise ValueError('direct shared-RAM reads require mapped --demand-cache')
    if a.stream_copy and not a.demand_cache:
        raise ValueError('stream copies require --demand-cache')
    if a.demand_direct_io and (not a.demand_cache or not a.resident_pin or not a.paced_pin):
        raise ValueError('direct cache AIO requires paced registered mapped demand cache')
    if a.demand_overlap and (not a.demand_direct_io or a.pcie_mode != 'direct'
                             or a.share != 1 or a.cold_cache_gib):
        raise ValueError('demand overlap requires direct cache AIO, direct GPU reads, share 1, and no cold tier')
    if a.demand_overlap_serial and not a.demand_overlap:
        raise ValueError('serial overlap control requires --demand-overlap')
    if a.demand_split and (not a.demand_overlap or a.demand_overlap_serial or a.cold_grid is not None):
        raise ValueError('split cold batches require demand overlap without serial control or a different cold grid')
    if a.demand_queued and (not a.demand_split or not a.demand_direct_io):
        raise ValueError('queued release requires explicit demand split and direct cache AIO')
    if a.predict_probe and (not a.demand_overlap or a.lookahead != 'off' or not a.predict_probe.is_absolute()):
        raise ValueError('prediction probe requires bounded demand overlap, lookahead off, and an absolute fresh trace path')
    if a.demand_policy and (not a.binary or not a.demand_overlap or a.demand_split
            or a.demand_queued or a.demand_overlap_serial or a.predict_probe):
        raise ValueError('demand policy requires explicit bounded overlap without split, queued, serial, or probe mode')
    if a.demand_ahead and (not a.binary or not a.demand_overlap or a.lookahead != 'off'
            or a.demand_split or a.demand_queued or a.demand_overlap_serial or a.predict_probe):
        raise ValueError('bounded ahead requires explicit demand overlap without split, queued, serial, or probe mode')
    if (a.grouped_v1 or a.gu_swiglu or a.expert_mode is not None or a.cold_grid is not None
            or a.fuse_wait or a.fuse_hits or a.quant_fusion or a.quant_dedup) and not a.binary:
        raise ValueError('GPU scheduling experiments require an explicit --binary')
    if a.cold_grid is not None and not a.demand_overlap:
        raise ValueError('cold grid requires the bounded demand overlap path')
    if a.grouped_v1 and a.gu_swiglu:
        raise ValueError('grouped v1 disables gate/up activation fusion; test them separately')
    if a.cold_cache_gib != 0 and (not 0.5 <= a.cold_cache_gib <= 2
            or not a.demand_cache or not a.resident_pin):
        raise ValueError('cold cache requires mapped demand cache and 0.5..2 GiB')
    if not a.expert_profile.is_absolute() or not a.pack.is_absolute():
        raise ValueError('expert profile and pack must be absolute')
    if bool(a.draft_model) != bool(a.draft_vocab):
        raise ValueError('DFlash2 requires both --draft-model and --draft-vocab')
    if a.draft_model and (a.variant == 'baseline' or not a.draft_model.is_absolute() or not a.draft_vocab.is_absolute()):
        raise ValueError('DFlash2 paths must be absolute and cannot replace the baseline variant')
    if not 0 <= a.draft_conf <= 1:
        raise ValueError('draft confidence must be 0..1')
    if a.mtp and (a.draft_model or not a.binary or a.variant == 'baseline' or not a.mtp.is_absolute()):
        raise ValueError('native MTP needs an absolute runtime, explicit binary, and no DFlash2')
    if a.mtp and not 128 <= a.mtp_window <= a.context:
        raise ValueError('MTP window must be 128..target context')
    if not a.mtp and (a.mtp_full_head or a.mtp_mapped or a.mtp_draft_vocab or a.mtp_hnorm != 'pooled' or a.mtp_window != 2048):
        raise ValueError('MTP controls require --mtp')
    if a.mtp_draft_vocab and (not a.mtp_draft_vocab.is_absolute() or a.mtp_full_head):
        raise ValueError('MTP subset needs an absolute vocabulary path and cannot use the full head')
    if a.mtp and (a.draft_head != 'subset' or a.draft_conf != 0):
        raise ValueError('DFlash2 head/confidence controls cannot configure native MTP')
    if not (a.draft_model or a.mtp) and (a.spec != 2 or a.draft_head != 'subset' or a.draft_conf != 0):
        raise ValueError('a wider window or draft head requires --draft-model')
    binary = (Path('/home/ps5/Strata-0210/build-hip-gfx1013/strata') if a.variant == 'baseline'
              else a.binary or BASE / 'build-hip-gfx1013/strata')
    model = Path('/data/models/qwen38-iq2-xs')
    cmd = [str(binary), '--pack', str(a.pack), '--native',
           str(model / 'Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf'), '--ple-gguf',
           str(model / 'Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf'),
           '--mmap-experts', '--max-context', str(a.context), '--kv', a.kv,
           '--expert-cache', str(a.cache), '--ple-io', 'direct', '--prefill', str(a.prefill),
           '--pool-workers', str(a.workers), '--spec', str(a.spec), '--spec-min-p', str(a.spec_min_p),
           '--greedy', '--adapt-swaps', '0', '--stats',
           '--expert-profile', str(a.expert_profile),
           '--pcie-frac', str(a.share), '--pcie-mode', a.pcie_mode, '--max-new', str(a.max_new)]
    cmd += ['--tokens-file', str(a.tokens_file)] if a.tokens_file else ['--tokens', '1,2,3']
    cmd += ['--lookup-max-t', str(a.lookup_max_t)]
    if a.follow_file:
        cmd += ['--spec-follow', str(a.follow_file)]
    if a.stop_eos:
        cmd += ['--stop-eos']
    if a.verify_one:
        cmd += ['--suffix-draft', '0']
    if a.resident_gib > 0:
        cmd += ['--resident-budget-gib', str(a.resident_gib)]
    if a.no_fallback_drafts:
        cmd += ['--no-fallback-drafts']
    if a.variant == 'stage' and a.pcie_mode == 'kernel':
        cmd += ['--file-gpu-stage', str(a.slots)]
    if a.routing_trace:
        cmd += ['--dump-routing', str(a.routing_trace)]
    if a.draft_model:
        cmd += ['--draft', 'dflash2', '--draft-model', str(a.draft_model), '--draft-fallback', 'none',
                '--mtp-draft-vocab', str(a.draft_vocab), '--draft-conf', str(a.draft_conf)]
    if a.mtp:
        cmd += ['--draft', 'mtp', '--mtp', str(a.mtp), '--mtp-window', str(a.mtp_window),
                '--mtp-hnorm', a.mtp_hnorm]
        if a.mtp_draft_vocab:
            cmd += ['--mtp-draft-vocab', str(a.mtp_draft_vocab)]
    env = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_')}
    overrides = {
        'LD_LIBRARY_PATH': '/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib',
        'LD_PRELOAD': '/opt/rocm/lib/librocroller.so.1', 'HSA_ENABLE_SDMA': '0', 'GPU_MAX_HW_QUEUES': '1',
        'ROCBLAS_LIBRARY_PATH': '/home/ps5/opt/rocblas-gfx1013/lib/rocblas/library',
        'STRATA_READ_AHEAD': '0', 'STRATA_PLE_AUTO_RAM': '0', 'STRATA_FILL_AHEAD': '0',
        'STRATA_IO_PREFETCH': '0', 'STRATA_ROUTE_TAIL_SKIP': '0', 'STRATA_STAGE_PIN': '0',
        'STRATA_PCIE_BALANCE': '0', 'STRATA_VERIFY_DEVICE_PLAN': '0',
        'STRATA_LOOKAHEAD': '0' if a.lookahead == 'off' else '1',
    }
    if a.lookahead == 'measure':
        overrides.update(STRATA_LOOKAHEAD_STATS='1', STRATA_LOOKAHEAD_MEASURE_ONLY='1')
    if a.decode_io_stats:
        overrides['STRATA_DECODE_IO_STATS'] = '1'
    if a.dispatch_report:
        overrides['STRATA_DISPATCH_REPORT'] = str(a.dispatch_report)
    if a.release_prefill:
        overrides['STRATA_CLI_RELEASE_PREFILL'] = '1'
    if a.demand_cache:
        overrides['STRATA_PS5_DEMAND_CACHE'] = '1'
    if a.stream_copy:
        overrides['STRATA_PS5_STREAM_COPY'] = '1'
    if a.demand_direct_io:
        overrides['STRATA_PS5_DEMAND_DIRECT_IO'] = '1'
    if a.demand_overlap:
        overrides['STRATA_PS5_DEMAND_OVERLAP'] = '1'
    if a.demand_overlap_serial:
        overrides['STRATA_PS5_DEMAND_OVERLAP_SERIAL'] = '1'
    if a.demand_split:
        overrides['STRATA_PS5_DEMAND_SPLIT'] = '1'
    if a.demand_queued:
        overrides['STRATA_PS5_DEMAND_QUEUED'] = '1'
    if a.predict_probe:
        overrides.update(STRATA_PS5_PREDICT_PROBE=str(a.predict_probe),STRATA_LOOKAHEAD='1',
                         STRATA_LOOKAHEAD_STATS='1',STRATA_LOOKAHEAD_MEASURE_ONLY='1')
    if a.demand_policy:
        overrides['STRATA_PS5_DEMAND_POLICY'] = a.demand_policy
    if a.demand_ahead:
        overrides.update(STRATA_PS5_DEMAND_AHEAD=str(a.demand_ahead),STRATA_LOOKAHEAD='1',
                         STRATA_LOOKAHEAD_STATS='1',STRATA_LOOKAHEAD_MEASURE_ONLY='1')
    if a.grouped_v1:
        overrides['STRATA_GROUPED_V1'] = '1'
    if a.gu_swiglu:
        overrides['STRATA_GU_SWIGLU'] = '1'
    if a.expert_mode is not None:
        overrides['STRATA_EXP_MODE'] = str(a.expert_mode)
    if a.cold_grid is not None:
        overrides['STRATA_PS5_COLD_GRID'] = str(a.cold_grid)
    for enabled, name in ((a.fuse_wait, 'STRATA_FUSE_WAIT'), (a.fuse_hits, 'STRATA_FUSE_HITS'),
                          (a.quant_fusion, 'STRATA_QFUSE'),
                          (a.quant_dedup, 'STRATA_VERIFY_QDEDUP')):
        if enabled:
            overrides[name] = '1'
    if a.cold_cache_gib:
        overrides['STRATA_PS5_COLD_CACHE_GIB'] = str(a.cold_cache_gib)
    if a.resident_headroom_gib is not None:
        overrides['STRATA_RESIDENT_HEADROOM_GIB'] = str(a.resident_headroom_gib)
    if a.paced_pin:
        overrides['STRATA_PIN_GUARD'] = '2'
    if a.startup_cache_release:
        overrides['STRATA_PS5_STARTUP_CACHE_RELEASE'] = '1'
    if a.device_stage_blobs != 16:
        overrides['STRATA_VERIFY_STAGE_BLOBS'] = str(a.device_stage_blobs)
    if a.draft_model:
        overrides['STRATA_DF2_HEAD'] = a.draft_head
    if a.mtp_full_head:
        overrides['STRATA_MTP_FULL_HEAD'] = '1'
    if a.mtp_mapped:
        overrides['STRATA_PS5_MTP_MAPPED'] = '1'
    env.update(overrides)
    if a.verify_one:
        overrides['STRATA_SPEC_T_CYCLE'] = '1'
        env['STRATA_SPEC_T_CYCLE'] = '1'
    if a.resident_gib > 0:
        overrides.update(STRATA_RESIDENT_PIN='1' if a.resident_pin else '0',
                         STRATA_UNBUFFERED_LOAD='1' if a.file_io == 'direct' else '0')
        env.update(overrides)
    if a.io_stats:
        overrides['STRATA_IO_STATS'] = '1'
        env['STRATA_IO_STATS'] = '1'
    # Keep transport comparisons reproducible; no unrelated STRATA experiments are inherited.
    return cmd, env, overrides


def snapshot():
    mem = dict(re.findall(r'^(\w+):\s+(\d+)', Path('/proc/meminfo').read_text(), re.M))
    stat = Path('/sys/class/block/nvme0n1/stat').read_text().split()
    pressure = Path('/proc/pressure/memory').read_text()
    full = re.search(r'^full .*total=(\d+)', pressure, re.M)
    return {'gtt_bytes': int(GTT.read_text()), 'available_bytes': int(mem['MemAvailable']) * 1024,
            'free_bytes': int(mem['MemFree']) * 1024, 'swap_free_bytes': int(mem['SwapFree']) * 1024,
            'cached_bytes': int(mem.get('Cached', 0)) * 1024,
            'anonymous_bytes': int(mem.get('AnonPages', 0)) * 1024,
            'gpu_active_bytes': int(mem.get('GPUActive', 0)) * 1024,
            'cma_free_bytes': int(mem.get('CmaFree', 0)) * 1024,
            'memory_full_stall_us': int(full[1]) if full else 0,
            'nvme_read_bytes': int(stat[2]) * 512}


def preflight():
    if os.geteuid() == 0:
        raise RuntimeError('run as user ps5 so the native gfx1013 rocBLAS configuration is used')
    mounts = [line.split() for line in Path('/proc/mounts').read_text().splitlines()]
    if not any(m[1] == '/data' and m[0].startswith('/dev/nvme') and m[2] == 'ext4' for m in mounts):
        raise RuntimeError('/data must already be the ext4 NVMe mount; this tool never changes storage')
    if FAULT_BOOT.exists() and FAULT_BOOT.read_text().strip() == BOOT_ID.read_text().strip():
        raise RuntimeError('this boot has a recorded GPU fault or incomplete cleanup; physically restart PS5 and relaunch Linux first')
    activation = Path('/data/build/ps5-driver-runlist/activation/state.json')
    if activation.exists():
        expected = json.loads(Path('/data/build/ps5-driver-runlist/candidate.json').read_text())
        loaded = Path('/sys/module/amdgpu/notes/.note.gnu.build-id').read_bytes().hex()
        if loaded != expected['loaded_module_note_hex']:
            raise RuntimeError('driver candidate is selected for next boot; physically restart PS5 and relaunch Linux before GPU trials')
        parameter = Path('/sys/module/amdgpu/parameters/ps5_gfx1013_runlist_flush')
        if not parameter.exists() or parameter.read_text().strip() != '3':
            raise RuntimeError('candidate driver loaded without the expected runlist mask 3; inspect module options before GPU trials')
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            if (entry / 'comm').read_text().strip() == 'strata':
                raise RuntimeError(f'another Strata process exists (PID {entry.name}); leave it alone and stop this trial')
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    state = snapshot()
    if state['gtt_bytes'] > 512 * 1024**2 or state['available_bytes'] < 7 * 1024**3:
        raise RuntimeError(f'not a clean idle GPU/memory state: {state}')
    journal = KernelJournal()
    faults = journal.poll()
    if faults:
        mark_fault_boot()
        raise RuntimeError(f'kernel fault already recorded on this boot; stop GPU experiments: {faults[0]}')
    # A recovered allocation warning is evidence about a prior configuration,
    # not a permanent ban on lower-memory work on an otherwise healthy boot.
    journal.pressure_events.clear()
    return state, journal


def proc_io(pid):
    try:
        return {key: int(value) for key, value in re.findall(r'^(\w+):\s+(\d+)',
                Path(f'/proc/{pid}/io').read_text(), re.M)}
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return {}


def stop_child(child):
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    try:
        child.wait(timeout=20)
        return True
    except subprocess.TimeoutExpired:
        return False


def main():
    p = parser()
    a = p.parse_args()
    try:
        cmd, env, overrides = configure(a)
    except ValueError as e:
        p.error(str(e))
    plan = {'variant': a.variant, 'command': cmd, 'environment': overrides,
            'removed_inherited_strata_variables': sorted(k for k in os.environ if k.startswith('STRATA_')),
            'context_capacity': a.context, 'kv': a.kv,
            'prompt_type': 'pretokenized' if a.tokens_file else 'three-token transport smoke only'}
    if a.plan:
        print(json.dumps(plan, indent=2))
        return 0
    before, journal = preflight()
    if a.check_driver:
        print(json.dumps({'boot_id': BOOT_ID.read_text().strip(), 'idle_state': before,
                          'kernel_faults': journal.events, 'model_launched': False}, indent=2))
        return 0
    if not Path(cmd[0]).is_file():
        raise RuntimeError(f'binary missing: {cmd[0]}')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    prefix = a.output_dir / f'{stamp}-{a.variant}'
    # The timestamp contains a decimal point; with_suffix would discard its
    # microseconds and the variant, allowing runs within one second to collide.
    log = Path(str(prefix) + '.log')
    hashes = Path(str(prefix) + '.windows')
    cmd += ['--window-hashes', str(hashes)]
    result = dict(plan, boot_id=BOOT_ID.read_text().strip(), before=before, command=cmd,
                  log=str(log), window_hashes=str(hashes), started_utc=stamp)
    with Path(cmd[0]).open('rb') as binary_file:
        result['binary_sha256'] = hashlib.file_digest(binary_file, 'sha256').hexdigest()
    result['runner_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    t0 = time.monotonic()
    samples, last_io, reason = [], {}, None
    next_journal_poll = t0
    with log.open('w') as output, journal.follow():
        child = subprocess.Popen(cmd, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while child.poll() is None:
                current = snapshot()
                previous = samples[-1] if samples else before
                pressure_stop = (current.get('free_bytes', 2**40) < 384 * 1024**2 and
                                 current.get('memory_full_stall_us', 0) -
                                 previous.get('memory_full_stall_us', 0) > 200000)
                samples.append(dict(seconds=round(time.monotonic() - t0, 3), **current))
                last_io = proc_io(child.pid) or last_io
                if time.monotonic() >= next_journal_poll:
                    try:
                        if journal.poll():
                            reason = 'kernel GPU fault; stop experiments on this boot'
                            mark_fault_boot()
                        if journal.pressure_events:
                            reason = reason or 'kernel allocation failure or OOM; stop this configuration'
                    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
                        reason = f'kernel monitor failed: {exc}'
                    next_journal_poll = time.monotonic() + 1
                if current['gtt_bytes'] > 6300 * 1024**2 or current['available_bytes'] < 768 * 1024**2:
                    reason = reason or 'memory guard'
                if pressure_stop:
                    reason = reason or 'memory pressure guard (low free RAM and sustained full stalls)'
                if time.monotonic() - t0 > a.timeout:
                    reason = reason or 'timeout'
                if reason:
                    if not stop_child(child):
                        reason += '; process did not exit after SIGTERM; stop experiments and recover console'
                        mark_fault_boot()
                    break
                time.sleep(0.5)
        except BaseException:
            stop_child(child)
            mark_fault_boot()
            raise
        # Cleanup is asynchronous. Inspect it even when the child returned zero.
        time.sleep(1)
        try:
            if journal.poll():
                reason = reason or 'kernel GPU fault during exit; stop experiments on this boot'
                mark_fault_boot()
            if journal.pressure_events:
                reason = reason or 'kernel allocation failure or OOM during trial'
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
            reason = reason or f'kernel monitor failed during exit: {exc}'
        after = snapshot()
        if after['gtt_bytes'] > 512 * 1024**2:
            reason = reason or 'GPU allocations remain after exit; stop experiments on this boot'
            mark_fault_boot()
        result.update(exit_code=child.poll(), stopped_reason=reason, wall_seconds=time.monotonic() - t0,
                      after=after, last_sampled_process_io=last_io, samples=samples,
                      kernel_faults=journal.events, kernel_monitor_interval_seconds=1,
                      kernel_pressure_events=journal.pressure_events,
                      cleanup_wait_seconds=1)
    content = log.read_text(errors='replace')
    if a.demand_cache and 'owned slots,' not in content:
        reason = reason or 'requested demand cache did not initialize'
    if a.cold_cache_gib and 'demand cold cache:' not in content:
        reason = reason or 'requested cold cache did not initialize'
    if a.mtp and 'strata mtp: draft layer loaded,' not in content:
        reason = reason or 'requested native MTP did not initialize'
    if a.mtp_mapped and 'strata mtp: immutable experts in ' not in content:
        reason = reason or 'requested immutable mapped MTP experts did not initialize'
    if a.demand_direct_io:
        direct_match = re.search(r'^demand direct AIO\s+bytes=(\d+) batches=(\d+)', content, re.M)
        file_match = re.search(r'^verify file I/O\s+total_logical_bytes=(\d+)', content, re.M)
        if not direct_match or (file_match and int(file_match[1]) > 0 and int(direct_match[1]) == 0):
            reason = reason or 'requested direct cache AIO did not initialize or transfer required payloads'
    if a.demand_overlap:
        overlap_match = re.search(r'^demand overlap\s+batches=(\d+) hot=(\d+) cold=(\d+)', content, re.M)
        if not overlap_match or int(overlap_match[1]) == 0:
            reason = reason or 'requested demand overlap did not publish any guarded batches'
    if a.cold_grid is not None and f'experimental demand cold grid: {a.cold_grid} (0 = full capacity)' not in content:
        reason = reason or 'requested cold expert grid did not initialize'
    if a.demand_split and 'experimental demand split: first cold after B, second cold after rows' not in content:
        reason = reason or 'requested split cold batches did not initialize'
    if a.demand_queued:
        queued_match = re.search(r'^demand queued release\s+early=(\d+) after_all=(\d+)', content, re.M)
        if not queued_match or int(queued_match[1])+int(queued_match[2]) == 0:
            reason = reason or 'requested full-queue completion release did not run'
    if a.predict_probe and ('strata demand predictor probe: read-only cache mask and readiness timing' not in content
                            or 'demand predictor probe: invalid demand-cache snapshot' in content):
        reason = reason or 'requested read-only demand predictor probe did not initialize or snapshot its cache'
    if a.demand_policy and 'demand cache policy: cycle-frequency, past demand only, 48 layers' not in content:
        reason = reason or 'requested demand policy did not initialize'
    if a.demand_ahead:
        ahead_match = re.search(r'^demand bounded ahead\s+reads=(\d+).* failed=(\d+)$', content, re.M)
        if (f'strata bounded demand ahead: at most {a.demand_ahead} uncached predictions per layer' not in content
                or not ahead_match or int(ahead_match[1]) == 0 or int(ahead_match[2]) != 0):
            reason = reason or 'requested bounded ahead did not initialize, read, or finish successfully'
    result['stopped_reason'] = reason
    match = re.search(r'^decode\s+(\d+) tokens in ([\d.]+) ms\s+->\s+([\d.]+) tok/s', content, re.M)
    if match:
        result['decode'] = {'tokens': int(match[1]), 'ms': float(match[2]), 'tokens_per_second': float(match[3])}
    generated = re.search(r'^output[ \t]*:[ \t]*(.*)$', content, re.M)
    if generated:
        result['generated_ids'] = [int(x) for x in generated[1].split()]
    result['nvme_device_read_bytes_during_process'] = result['after']['nvme_read_bytes'] - before['nvme_read_bytes']
    result['peak_sampled_gtt_bytes'] = max((s['gtt_bytes'] for s in samples), default=before['gtt_bytes'])
    Path(str(prefix) + '.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'samples'}, indent=2))
    return 0 if result['exit_code'] == 0 and reason is None and match else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError) as exc:
        raise SystemExit(f'preflight/run stopped: {exc}')
