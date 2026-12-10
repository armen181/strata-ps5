#!/usr/bin/env python3
"""Check the anchors of round-2 spec 06 (local, read-only; no GPU, no console).

  python3 check_anchors.py [--write OUT_DIR]          # in the repo: engine + server, every order
  python3 check_anchors.py --gen PATH/generate.cpp     # on the console: the engine anchors against that file

1. Engine: every old text of turns_patches.PATCHES occurs exactly once in the r9 generate.cpp, and still exactly
   once when the patches are applied in order (turn-fold, prefill-keep, turn-trace), alone or after the round-1
   patches that are not in r9 (hot-fallback; logits-pos + logits-req), as the console builder would apply them.
2. Server: every old text of serve_turns_patch.EDITS occurs exactly once in serve/server.py of commit ffa80d7.
3. --write OUT_DIR: writes the patched generate.cpp and server.py there (for review and a syntax check).

Exit 0 when every check passes.
"""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]                                  # <original-checkout>
R9_GEN = REPO / 'ps5/engine-src/r9/v/t5/loan-chunk1024-build/generate.cpp'
R9_GEN_SHA = 'b8f1a2ae825912afe031b6c852f7b9e74c23e2a683595aaf20f40165c2831095'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def apply(text, patches, names, key, label):
    ok = True
    for name in names:
        for file_key, edits in patches[name]['edits']:
            if file_key != key:
                continue
            for edit in edits:
                old, new = edit[0], edit[1]
                want = edit[2] if len(edit) > 2 else 1
                got = text.count(old)
                if got != want:
                    print(f'FAIL {label}: {name}: anchor found {got} times, want {want}: {old[:90]!r}')
                    ok = False
                    continue
                text = text.replace(old, new)
    return text, ok


def console(gen):
    """--gen PATH (on the console, without the repo): the engine anchors only, against that generate.cpp (the r9
    variant's: /data/build/q38-variants-20261110/r9/v/t5/loan-chunk1024-build/generate.cpp)."""
    tp = load(HERE / 'turns_patches.py', 'turns_patches')
    base = Path(gen).read_text()
    sha = hashlib.sha256(base.encode()).hexdigest()
    print(f'{gen}: sha256 {sha[:12]}... {"(r9)" if sha == R9_GEN_SHA else "(NOT the r9 file: check the order)"}')
    _text, ok = apply(base, tp.PATCHES, tp.ORDER, tp.GEN, 'spec06')
    print('ALL OK' if ok else 'SOME CHECKS FAILED')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--write', help='directory for the patched files')
    ap.add_argument('--gen', help='check the engine anchors against this generate.cpp only (console use)')
    args = ap.parse_args()
    if args.gen:
        return console(args.gen)
    ok = True
    tp = load(HERE / 'turns_patches.py', 'turns_patches')
    base = R9_GEN.read_text()
    sha = hashlib.sha256(base.encode()).hexdigest()
    print(f'r9 generate.cpp sha256 {sha[:12]}... {"(r9)" if sha == R9_GEN_SHA else "(NOT the r9 file)"}')
    ok &= sha == R9_GEN_SHA
    # 1a. each old text once in the untouched r9 file (the STARTUP anchor is shared: it is checked once)
    seen = set()
    for name in tp.ORDER:
        for _key, edits in tp.PATCHES[name]['edits']:
            for old, _new in edits:
                if old in seen:
                    continue
                seen.add(old)
                n = base.count(old)
                print(f'  r9 count {n}  {name:13} {old.strip().splitlines()[0][:80]}')
                ok &= n == 1
    # 1b. in order, alone and after the round-1 patches that are not in r9
    variants = load(REPO / 'ps5/q38_variant_patches.py', 'q38_variant_patches')
    for extra in ([], ['hot-fallback'], ['logits-pos', 'logits-req'], ['hot-fallback', 'logits-pos', 'logits-req']):
        text, good = apply(base, variants.PATCHES, extra, tp.GEN, 'round-1 ' + ','.join(extra))
        text, good2 = apply(text, tp.PATCHES, tp.ORDER, tp.GEN, 'spec06 after ' + (','.join(extra) or 'r9'))
        print(f'  apply after r9{"+" + "+".join(extra) if extra else ""}: {"ok" if good and good2 else "FAIL"}')
        ok &= good and good2
        if not extra:
            patched = text
    # each patch alone on r9 (opt-in patches must not depend on each other)
    for name in tp.ORDER:
        _text, good = apply(base, tp.PATCHES, [name], tp.GEN, name + ' alone')
        print(f'  {name} alone on r9: {"ok" if good else "FAIL"}')
        ok &= good
    # 2. server
    sp = load(HERE / 'serve_turns_patch.py', 'serve_turns_patch')
    server = subprocess.run(['git', '-C', str(REPO), 'show', 'ffa80d7:serve/server.py'], capture_output=True,
                            text=True, check=True).stdout
    for i, (old, _new) in enumerate(sp.EDITS):
        n = server.count(old)
        print(f'  ffa80d7 serve/server.py count {n}  edit {i}: {old.strip().splitlines()[0][:80]}')
        ok &= n == 1
    patched_server = sp.patch_text(server)
    if args.write:
        out = Path(args.write)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'generate.cpp').write_text(patched)
        (out / 'server.py').write_text(patched_server)
        print(f'  wrote {out}/generate.cpp and {out}/server.py')
    print('ALL OK' if ok else 'SOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
