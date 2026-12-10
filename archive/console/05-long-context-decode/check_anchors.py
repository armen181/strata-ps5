#!/usr/bin/env python3
"""Check that every anchor of long_ctx_patch.py matches exactly once (round-2 spec 05).

  python3 -I check_anchors.py [R9_DIR] [OUT_DIR]

R9_DIR defaults to ps5/engine-src/r9 (the sources of the running engine with the r9 patches applied); on the
console pass /data/build/q38-variants-20261110/r9 (the same keys). The check applies
`hot-fallback` from ps5/q38_variant_patches.py first (the hot-adapt anchors come from it), then this spec's patches in
both orders and alone, exactly as q38_variant_build.py does (str.count(old) == expected, then str.replace). With OUT_DIR
the fully patched verify.cpp and generate.cpp are written there for review. Exit 0 = all anchors match.
"""
import importlib.util
import itertools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# .../ps5 in the repository; the builder's folder on the console (q38_variant_patches.py next to this folder)
PS5 = next((p for p in HERE.parents if (p / 'q38_variant_patches.py').exists()), HERE.parents[2])
R9 = Path(sys.argv[1]) if len(sys.argv) > 1 else PS5 / 'engine-src/r9'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


base_patches = load(PS5 / 'q38_variant_patches.py', 'q38vp').PATCHES
mine = load(HERE / 'long_ctx_patch.py', 'long_ctx').PATCHES


def apply(texts, name, spec, log):
    for key, edits in spec['edits']:
        if key not in texts:
            texts[key] = (R9 / key).read_text()
        t = texts[key]
        for edit in edits:
            old, new = edit[0], edit[1]
            want = edit[2] if len(edit) > 2 else 1
            got = t.count(old)
            line = t[:t.find(old)].count('\n') + 1 if got else 0
            log.append(f'{name:10s} {key:40s} count {got} (want {want}) at line {line}: {old.strip().splitlines()[0][:70]!r}')
            if got != want:
                raise SystemExit('\n'.join(log) + f'\nFAIL: {name}: anchor found {got} times')
            t = t.replace(old, new)
        texts[key] = t
    for src, dst in spec.get('add_files', []):
        assert (HERE / Path(src).name).exists(), src


def run(order, keep=False):
    texts, log = {}, []
    apply(texts, 'hot-fallback', base_patches['hot-fallback'], log)
    for name in order:
        apply(texts, name, mine[name], log)
    return texts, log


def main():
    texts, log = run(['qsa-attn', 'kv-direct', 'hot-adapt'])
    print('\n'.join(log))
    for order in itertools.permutations(['qsa-attn', 'kv-direct', 'hot-adapt']):
        run(list(order))
    for one in ('qsa-attn', 'kv-direct', 'hot-adapt'):
        run([one])
    print('all orders and each patch alone: every anchor matched exactly once')
    # the new text must not contain an anchor of a later r10-r12 patch that it would break (logits-pos / logits-req)
    t2 = dict(texts)                      # logits-req needs logits-pos first (r10, r11)
    for name in ('logits-pos', 'logits-req'):
        try:
            apply(t2, name, base_patches[name], [])
        except SystemExit as e:
            print(f'note: {name} does not apply on top: {str(e).splitlines()[-1]}')
            break
        print(f'{name} still applies on top of these patches')
    if OUT:
        OUT.mkdir(parents=True, exist_ok=True)
        for key, t in texts.items():
            (OUT / Path(key).name).write_text(t)
        print('patched files written to', OUT)
    return 0


if __name__ == '__main__':
    sys.exit(main())
