#!/usr/bin/env python3
"""Root-only, isolated function-graph trace around the guarded allocation probe."""
import argparse
import datetime
import json
import os
from pathlib import Path
import pwd
import re
import subprocess


def parse_trace_counts(trace, names):
    return {name: len(re.findall(r'\b' + re.escape(name) + r'(?:\.[\w.]+)?(?: \[[^\]]+\])?\(', trace))
            for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--runlist', action='store_true', help='also trace the patched helper and runlist execution')
    args = parser.parse_args()
    if os.geteuid() != 0:
        raise SystemExit('Trace setup requires root; the probe itself runs as ps5.')
    account = pwd.getpwnam('ps5')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')
    directory = Path('/data/build/q38-driver-trace')
    directory.mkdir(exist_ok=True)
    os.chown(directory, account.pw_uid, account.pw_gid)
    stem = directory / (stamp + ('-verify' if args.verify else '-alloc-only'))
    instance = Path('/sys/kernel/tracing/instances') / ('q38_pasid_' + stamp)
    instance.mkdir()
    trace = ''
    status = None
    selected = ['gmc_v10_0_flush_gpu_tlb_pasid', 'gmc_v10_0_flush_gpu_tlb_internal']
    if args.runlist:
        selected += ['kfd_ps5_gfx1013_flush_by_runlist', 'execute_queues_cpsch']
    trace_filter = ''
    buffer_stats = {}
    try:
        (instance / 'tracing_on').write_text('0\n')
        (instance / 'buffer_size_kb').write_text('512\n')
        # This kernel exposes graph-root/depth controls only in the global
        # instance. An instance-local two-function filter avoids changing them.
        (instance / 'set_ftrace_filter').write_text('\n'.join(name + '*' for name in selected) + '\n')
        trace_filter = (instance / 'set_ftrace_filter').read_text()
        (instance / 'options/funcgraph-proc').write_text('1\n')
        (instance / 'options/funcgraph-abstime').write_text('1\n')
        (instance / 'current_tracer').write_text('function_graph\n')
        (instance / 'tracing_on').write_text('1\n')
        command = ['runuser', '-u', 'ps5', '--', 'python3', '/data/build/run_gfx1013_alloc_probe.py',
                   '--output', str(stem.with_suffix('.json'))]
        if args.verify:
            command.append('--verify')
        status = subprocess.run(command, timeout=65).returncode
    finally:
        (instance / 'tracing_on').write_text('0\n')
        trace = (instance / 'trace').read_text()
        buffer_stats = {p.parent.name: p.read_text() for p in (instance / 'per_cpu').glob('cpu*/stats')}
        target = stem.with_suffix('.trace')
        target.write_text(trace)
        os.chown(target, account.pw_uid, account.pw_gid)
        (instance / 'current_tracer').write_text('nop\n')
        instance.rmdir()
    counts = parse_trace_counts(trace, selected)
    report = dict(probe_exit=status, trace=str(stem.with_suffix('.trace')), calls=counts,
                  trace_header=trace.splitlines()[:10], trace_filter=trace_filter,
                  buffer_stats=buffer_stats)
    report_path = stem.with_suffix('.counts.json')
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    os.chown(report_path, account.pw_uid, account.pw_gid)
    print(json.dumps(report, indent=2))
    return status


if __name__ == '__main__':
    raise SystemExit(main())
