#!/usr/bin/env python3
"""Check that every anchor of lf_patch.py occurs exactly once in the r9 sources, in the build order.

Round 2 spec 04 (11 Nov 2026). Read-only on the repository: the patched texts are kept in memory, or written
to --out DIR (for a look or a syntax check) when asked.

    python3 -I check_anchors.py [--r9 ps5/engine-src/r9] [--out /tmp/lf-check]

Chains checked (each from the r9 file, patches applied in this order):
    verify.cpp:         lf-prof | lf-prof lf-router | lf-prof lf-router lf-hc3 | lf-hc3 | lf-prof lf-hc3
    expert_source.cpp:  lf-host
"""
import argparse
import difflib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_patches():
    spec = importlib.util.spec_from_file_location('lf_patch', str(HERE / 'lf_patch.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PATCHES


def apply_chain(text, key, names, patches, log):
    ok = True
    for name in names:
        for fkey, edits in patches[name]['edits']:
            if fkey != key:
                continue
            for i, edit in enumerate(edits):
                old, new = edit[0], edit[1]
                want = edit[2] if len(edit) > 2 else 1
                got = text.count(old)
                status = 'ok' if got == want else f'FOUND {got}x (want {want})'
                first = old.strip().splitlines()[0][:70] if old.strip() else '(blank)'
                log.append(f'  {name:9s} edit {i}: {status:18s} {first}')
                if got != want:
                    ok = False
                    continue
                text = text.replace(old, new)
    return ok, text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    def _default_r9() -> str:
        for parent in (HERE, *HERE.parents):
            if (parent / 'ps5/engine-src/r9').is_dir():
                return str(parent / 'ps5/engine-src/r9')
        return str(HERE.parents[2] / 'engine-src' / 'r9')

    ap.add_argument('--r9', default=_default_r9())
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    patches = load_patches()
    r9 = Path(a.r9)
    files = {
        'v/t5/ecap-rank-build/verify.cpp': r9 / 'v/t5/ecap-rank-build/verify.cpp',
        'v/t5/tail-build/expert_source.cpp': r9 / 'v/t5/tail-build/expert_source.cpp',
    }
    chains = [
        ('v/t5/ecap-rank-build/verify.cpp', ['lf-prof']),
        ('v/t5/ecap-rank-build/verify.cpp', ['lf-prof', 'lf-router']),
        ('v/t5/ecap-rank-build/verify.cpp', ['lf-prof', 'lf-router', 'lf-hc3']),
        ('v/t5/ecap-rank-build/verify.cpp', ['lf-hc3']),
        ('v/t5/ecap-rank-build/verify.cpp', ['lf-prof', 'lf-hc3']),
        ('v/t5/tail-build/expert_source.cpp', ['lf-host']),
    ]
    all_ok = True
    for key, names in chains:
        base = files[key].read_text()
        log = []
        ok, text = apply_chain(base, key, names, patches, log)
        all_ok = all_ok and ok
        added = sum(1 for d in difflib.ndiff(base.splitlines(), text.splitlines()) if d.startswith('+ '))
        removed = sum(1 for d in difflib.ndiff(base.splitlines(), text.splitlines()) if d.startswith('- '))
        print(f'{key} <- {" ".join(names)}: {"OK" if ok else "FAILED"} (+{added} -{removed} lines)')
        print('\n'.join(log))
        if a.out and ok:
            out = Path(a.out) / ('_'.join(names)) / key
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text)
    # every hip source the patches add must exist here
    for name, p in patches.items():
        for src, _dst in p.get('add_files', []):
            path = HERE / Path(src).name
            print(f'{name}: add_files {src}: {"present" if path.exists() else "MISSING"}')
            all_ok = all_ok and path.exists()
    print('ALL ANCHORS OK' if all_ok else 'SOME ANCHORS FAILED')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
