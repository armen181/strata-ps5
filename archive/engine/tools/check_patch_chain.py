#!/usr/bin/env python3
"""Apply an engine patch list to the saved sources without compiling anything.

  check_patch_chain.py --serve-tree DIR --layout DIR --builder DIR LIST.txt

  --serve-tree  a checkout of Strata ffa80d7 with engine/reconstruct-base/serve-base applied
                (on the PS5: /data/build/Strata-q38-serve-20261104)
  --layout      engine/reconstruct-base/build-layout/data/build (on the PS5: /data/build)
  --builder     the console folder (q38_variant_patches.py and its module folders)
  LIST.txt      one patch name per line, '#' starts a comment (console/variants/r39.txt, r41.txt)

It does what q38_variant_build.py does before it compiles: it copies the build folders, then applies each
patch's text edits in order and checks that every anchor occurs exactly as often as the patch expects. It also
runs a patch's edit scripts and copies its new files. It writes only to a new temporary folder and prints one
line per patch. Exit code 0 means every edit applied.
"""
import argparse
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FOLDERS = {   # the same keys as q38_variant_build.py; values relative to /data/build
    't5/tail-build': 'q38-iq3s-tune5-20261106/tail-build',
    't5/ecap-rank-build': 'q38-iq3s-tune5-20261106/ecap-rank-build',
    't5/df2-loan-build': 'q38-iq3s-tune5-20261106/df2-loan-build',
    't5/dense-build-bf16-1024': 'q38-iq3s-tune5-20261106/dense-build-bf16-1024',
    't5/mmq-down-build': 'q38-iq3s-tune5-20261106/mmq-down-build',
    't5/loan-chunk1024-build': 'q38-iq3s-tune5-20261106/loan-chunk1024-build',
    't5/combohc-build': 'q38-iq3s-tune5-20261106/combohc-build',
    't2/lm-build-v3': 'q38-iq3s-tune2-20261106/lm-build-v3',
    'i1/large-hot-build': 'q38-iq3s-20261106/large-hot-build',
    'c4/stager-build': 'q38-coder-tune4-20261106/stager-build',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--serve-tree', required=True, type=Path)
    ap.add_argument('--layout', required=True, type=Path)
    ap.add_argument('--builder', required=True, type=Path)
    ap.add_argument('list', type=Path)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location('q38_variant_patches', args.builder / 'q38_variant_patches.py')
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(args.builder))
    spec.loader.exec_module(module)
    patches = module.PATCHES

    names = [line.split('#')[0].strip() for line in args.list.read_text().splitlines()]
    names = [n for n in names if n]
    missing = [n for n in names if n not in patches]
    if missing:
        print('unknown patches:', ' '.join(missing))
        return 1

    work = Path(tempfile.mkdtemp(prefix='patch-chain-'))
    for key, rel in FOLDERS.items():
        src = args.layout / rel
        if src.exists():
            shutil.copytree(src, work / 'v' / key, symlinks=True)

    def path_of(key):
        return work / key

    failures = 0
    for name in names:
        p = patches[name]
        problems = []
        for key, edits in p['edits']:
            target = path_of(key)
            if key.startswith('base/'):
                source = args.serve_tree / key[len('base/'):]
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
            if not target.exists():
                problems.append(f'{key}: file missing')
                continue
            text = target.read_text()
            for edit in edits:
                old, new = edit[0], edit[1]
                want = edit[2] if len(edit) > 2 else 1
                found = text.count(old)
                if found != want:
                    problems.append(f'{key}: anchor found {found}x, want {want}: {old[:70]!r}')
                    continue
                text = text.replace(old, new)
            target.write_text(text)
        for script, targets in p.get('scripts', []):
            r = subprocess.run([sys.executable, '-I', str(args.builder / script)] + [str(path_of(t)) for t in targets],
                               capture_output=True, text=True)
            if r.returncode:
                problems.append(f'script {script} failed: {(r.stderr or r.stdout)[-200:]}')
        for src, dst in p.get('add_files', []):
            if not (args.builder / src).exists():
                problems.append(f'new file {src} missing')
                continue
            path_of(dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.builder / src, path_of(dst))
        status = 'ok ' if not problems else 'FAIL'
        print(f'{status} {name}')
        for line in problems:
            print('     ', line)
        failures += bool(problems)
    print(f'{len(names) - failures} of {len(names)} patches applied; work folder {work}')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
