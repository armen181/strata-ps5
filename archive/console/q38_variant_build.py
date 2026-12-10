#!/usr/bin/env python3
"""Build an engine variant beside the exact combohc rebuild (10 Nov 2026).

  q38_variant_build.py NAME PATCH [PATCH ...]      (patches: q38_variant_patches.PATCHES)

Copies the tune build folders of the exact rebuild (sources, include overlays, objects, commands) to
/data/build/q38-variants-20261110/NAME, rewrites their recorded commands to point at the copy, applies
the patches, recompiles only the objects whose sources changed, rebuilds the three replaced archives
and links NAME/v/t5/combohc-build/strata. The exact rebuild and the base build folder are not changed:
a patched base-tree source is compiled into NAME/base/ and replaces its member in the archive that
holds it. Writes NAME/variant.json.
"""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q38_variant_patches import PATCHES  # noqa: E402

HERE = Path(__file__).resolve().parent

BASE_SRC = Path('/data/build/Strata-q38-serve-20261104')
BASE_BUILD = BASE_SRC / 'build-hip-mmq-gfx1013'
ROOT = Path('/data/build/q38-variants-20261110')
# The 6 Nov binary. If the rebuild is equivalent but not bit-identical, set Q38_EXACT_SHA to its hash.
EXACT_SHA = os.environ.get('Q38_EXACT_SHA', '26ac3d4c57a5d877c2bd3a201c9468f9e735bb6b60e778c5f5a9739eef4ab572')
FOLDERS = {
    't5/tail-build': '/data/build/q38-iq3s-tune5-20261106/tail-build',
    't5/ecap-rank-build': '/data/build/q38-iq3s-tune5-20261106/ecap-rank-build',
    't5/df2-loan-build': '/data/build/q38-iq3s-tune5-20261106/df2-loan-build',
    't5/dense-build-bf16-1024': '/data/build/q38-iq3s-tune5-20261106/dense-build-bf16-1024',
    't5/mmq-down-build': '/data/build/q38-iq3s-tune5-20261106/mmq-down-build',
    't5/loan-chunk1024-build': '/data/build/q38-iq3s-tune5-20261106/loan-chunk1024-build',
    't5/combohc-build': '/data/build/q38-iq3s-tune5-20261106/combohc-build',
    't2/lm-build-v3': '/data/build/q38-iq3s-tune2-20261106/lm-build-v3',
    'i1/large-hot-build': '/data/build/q38-iq3s-20261106/large-hot-build',
    'c4/stager-build': '/data/build/q38-coder-tune4-20261106/stager-build',
}
COMPILES = {   # source file key -> (folder key, command index), as in engine-reconstruct/rebuild.md step 4
    'v/t2/lm-build-v3/prefill.cpp': ('t2/lm-build-v3', 0),
    'v/t5/tail-build/expert_source.cpp': ('t5/tail-build', 0),
    'v/t5/ecap-rank-build/q38-iq3s-tune5-ecap-rank.hip': ('t5/ecap-rank-build', 0),
    'v/t5/ecap-rank-build/verify.cpp': ('t5/ecap-rank-build', 2),
    'v/t5/df2-loan-build/dflash2.cpp': ('t5/df2-loan-build', 0),
    'v/t5/dense-build-bf16-1024/dense.hip': ('t5/dense-build-bf16-1024', 0),
    'v/t5/dense-build-bf16-1024/bf16.hip': ('t5/dense-build-bf16-1024', 1),
    'v/t5/dense-build-bf16-1024/gemm.cu': ('t5/dense-build-bf16-1024', 2),
    'v/t5/mmq-down-build/moe_mmq.cu': ('t5/mmq-down-build', 0),
    'v/t5/loan-chunk1024-build/generate.cpp': ('t5/loan-chunk1024-build', 0),
}
ARCHIVES = [('t5/df2-loan-build', 2), ('t5/df2-loan-build', 3), ('t5/dense-build-bf16-1024', 3),
            ('t5/dense-build-bf16-1024', 4), ('t5/mmq-down-build', 1), ('t5/mmq-down-build', 2)]
ARCHIVE_FILES = ['t5/df2-loan-build/libstrata_engine.a', 't5/dense-build-bf16-1024/libstrata_prefill.a',
                 't5/mmq-down-build/libstrata_mmq.a']
LINK = ('t5/combohc-build', 0)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def env():
    e = dict(os.environ, LD_LIBRARY_PATH='/home/ps5/compat:/home/ps5/opt/rocblas-gfx1013/lib:/opt/rocm/lib')
    e.pop('LD_PRELOAD', None)
    return e


def main():
    name, patch_names = sys.argv[1], sys.argv[2:]
    assert name.replace('-', '').replace('_', '').isalnum() and patch_names, __doc__
    exact = Path(FOLDERS['t5/combohc-build']) / 'strata'
    assert sha(exact) == EXACT_SHA, 'build and verify the exact combohc binary first'
    vr = ROOT / name
    assert not vr.exists(), f'{vr} exists'
    vr.mkdir(parents=True)
    vmap = {old: str(vr / 'v' / key) for key, old in FOLDERS.items()}

    def path_of(key):
        if key.startswith('v/'):
            return vr / key
        assert key.startswith('base/'), key
        return vr / key

    def rewrite(arg):
        for old, new in vmap.items():
            arg = arg.replace(old, new)
        return arg

    for key, old in FOLDERS.items():
        shutil.copytree(old, vr / 'v' / key, symlinks=True)
    commands = {key: [[rewrite(a) for a in c] for c in json.loads((vr / 'v' / key / 'commands.json').read_text())]
                for key in FOLDERS if (vr / 'v' / key / 'commands.json').exists()}
    record = dict(name=name, patches=patch_names, edited={}, commands=[])
    recompile, base_objects, extras = set(), {}, []
    for patch in patch_names:
        spec = PATCHES[patch]
        for key, edits in spec['edits']:
            target = path_of(key)
            if key.startswith('base/'):
                source = BASE_SRC / key[len('base/'):]
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                base_objects[key] = source
            text = target.read_text()
            for edit in edits:                      # (old, new) or (old, new, expected count)
                old, new = edit[0], edit[1]
                want = edit[2] if len(edit) > 2 else 1
                assert text.count(old) == want, f'{patch}: {key}: anchor found {text.count(old)} times, want {want}: {old[:80]!r}'
                text = text.replace(old, new)
            target.write_text(text)
            record['edited'][key] = sha(target)
            if key in COMPILES:
                recompile.add(key)
        for script, targets in spec.get('scripts', []):     # a patch script that edits files in place (anchors inside)
            subprocess.run([sys.executable, '-I', str(HERE / script)] + [str(path_of(t)) for t in targets], check=True)
            for t in targets:
                record['edited'][t] = sha(path_of(t))
                if t in COMPILES:
                    recompile.add(t)
        for src, dst in spec.get('add_files', []):              # new source files (e.g. a new GPU kernel)
            shutil.copy2(HERE / src, path_of(dst))
            record['edited'][dst] = sha(path_of(dst))
        extras.extend(spec.get('extra_objects', []))
        recompile.update(spec.get('objects', []))

    def run(cmd, what):
        print('run', what, flush=True)
        shell = isinstance(cmd, str)
        subprocess.run(cmd, cwd=BASE_BUILD, env=env(), check=True, shell=shell,
                       executable='/bin/bash' if shell else None)
        record['commands'].append(dict(what=what, cmd=cmd))

    # base-tree sources: compile into NAME/base and swap the member in the archive that holds it
    swaps, jobs, link_objects = {}, [], []
    for key, source in base_objects.items():
        rel = str(source.relative_to(BASE_SRC))
        targets = subprocess.run(['ninja', '-C', str(BASE_BUILD), '-t', 'targets', 'all'], capture_output=True,
                                 text=True, check=True).stdout.splitlines()
        objs = [t.split(':')[0] for t in targets if t.split(':')[0].endswith('/' + rel + '.o')]
        members = [o for o in objs if any(o == a for key2, i in ARCHIVES for a in commands[key2][i])]
        # strata-ps5 (1 Dec 2026): a source whose object sits in a base library the link reads directly
        # (libstrata_kernels.a, libstrata_core.a, e.g. src/kernels/cuda/iq_kernels.cu) is compiled into NAME/base
        # and put on the link line before the libraries. The library's own member is then never pulled: it is the
        # same source, so it defines the same symbols, and the linker takes an archive member only for a symbol
        # that is still undefined.
        direct = not members and len(objs) == 1
        assert direct or len(members) == 1, f'{rel}: objects {objs}, archive members {members}'
        obj = objs[0] if direct else members[0]
        lines = subprocess.run(['ninja', '-C', str(BASE_BUILD), '-t', 'commands', obj], capture_output=True,
                               text=True, check=True).stdout.strip().splitlines()
        cmd = lines[-1]
        assert str(source) in cmd and obj in cmd, cmd[:300]
        new_obj = str(vr / 'base' / obj)
        Path(new_obj).parent.mkdir(parents=True, exist_ok=True)
        compiler, rest = cmd.split(' ', 1)
        cmd = compiler + ' -iquote ' + shlex.quote(str(source.parent)) + ' ' + rest
        cmd = cmd.replace(str(source), str(path_of(key))).replace(obj, new_obj)
        jobs.append((cmd, f'compile {key}'))
        if direct:
            link_objects.append(new_obj)
        else:
            swaps[obj] = new_obj
    record['link_objects'] = link_objects
    for key in sorted(recompile):
        folder, index = COMPILES[key]
        cmd = commands[folder][index]
        assert any(str(path_of(key)) in a for a in cmd), f'{key} is not the source of {folder}[{index}]'
        jobs.append((cmd, f'compile {key}'))
    added = {}                                               # archive (folder, index) -> new objects appended to it
    for x in extras:
        obj = str(path_of(x['obj']))
        jobs.append(([a.format(src=str(path_of(x['src'])), obj=obj) for a in x['cmd']], f"compile {x['src']}"))
        added.setdefault(tuple(x['archive']), []).append(obj)
    with ThreadPoolExecutor(max_workers=8) as pool:     # the compiles are independent (05-toolchain: RAM is no limit)
        for future in [pool.submit(run, c, w) for c, w in jobs]:
            future.result()
    for a in ARCHIVE_FILES:
        (vr / 'v' / a).unlink()                     # "ar qc" appends: start each archive afresh
    (vr / 'v' / 't5/combohc-build/strata').unlink()
    for folder, index in ARCHIVES:
        cmd = [swaps.get(a, a) for a in commands[folder][index]] + added.get((folder, index), [])
        run(cmd, f'archive {folder}[{index}]')
    left = [o for o in swaps if not any(o == a for f, i in ARCHIVES for a in commands[f][i])]
    assert not left, left
    link = commands[LINK[0]][LINK[1]]
    if link_objects:                                         # right after the first object (generate.cpp.o)
        if isinstance(link, str):
            first = next(a for a in link.split() if a.endswith('.o'))
            link = link.replace(first, ' '.join([first] + [shlex.quote(o) for o in link_objects]), 1)
        else:
            at = next(i for i, a in enumerate(link) if a.endswith('.o')) + 1
            link = link[:at] + link_objects + link[at:]
    run(link, 'link')
    out = vr / 'v' / 't5/combohc-build/strata'
    record['binary'] = str(out)
    record['sha256'] = sha(out)
    (vr / 'variant.json').write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps(dict(binary=str(out), sha256=record['sha256'], edited=record['edited']), indent=1))


if __name__ == '__main__':
    main()
