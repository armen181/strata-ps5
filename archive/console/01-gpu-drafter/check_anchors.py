#!/usr/bin/env python3
"""Check the round-2 spec 01 patches against the r9 sources, as q38_variant_build.py would apply them.

  python3 -I check_anchors.py [R9_DIR] [PATCH ...]

R9_DIR defaults to ps5/engine-src/r9 (the sources with every r9 patch applied). PATCH defaults to the three patches in
order: mtp-nogate mtp-sl mtp-hcv2. For each edit it prints how often the old text occurs in the file as the earlier
edits left it, and fails unless that is the expected count (1, or the count the edit declares). Nothing is written.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
def _default_r9() -> Path:
    for p in (HERE.parent / 'engine-src/r9', HERE.parents[2] / 'engine-src/r9', HERE.parents[3] / 'engine-src/r9'):
        if p.exists():
            return p
    return HERE.parent / 'engine-src/r9'


R9 = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith('mtp-') else _default_r9()
if not R9.exists():
    sys.exit(f'check_anchors: {R9} does not exist')
names = [a for a in sys.argv[1:] if a.startswith('mtp-')] or ['mtp-nogate', 'mtp-sl', 'mtp-hcv2', 'mtp-depthgate']
for a in sys.argv[1:]:
    if not a.startswith('mtp-') and a not in (str(R9),):
        sys.exit(__doc__.strip().splitlines()[0] + f'\n\n  python3 -I -B check_anchors.py [R9_DIR] [{"|".join(names)} ...]')
EXPECT = {'base/src/core/mtp.cpp': '7b4fdba621cd56a3771a0a489c3d27cafdbc9ee72df58b5ccc0c3677903f21ed',
          'v/t5/loan-chunk1024-build/generate.cpp': 'b8f1a2ae825912afe031b6c852f7b9e74c23e2a683595aaf20f40165c2831095'}

spec = importlib.util.spec_from_file_location('mtp_draft_patch', str(HERE / 'mtp_draft_patch.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

texts = {}
ok = True
for key, want in EXPECT.items():
    raw = (R9 / key).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    print(f'{key}: sha256 {got[:16]}... {"(r9)" if got == want else "(NOT the r9 file)"}')
    ok &= got == want
    texts[key] = raw.decode()
for name in names:
    p = mod.PATCHES[name]
    for key, edits in p['edits']:
        text = texts[key]
        for e in edits:
            old, new = e[0], e[1]
            want = e[2] if len(e) > 2 else 1
            n = text.count(old)
            first = old.strip().splitlines()[0][:70]
            print(f'{name:11s} {key.split("/")[-1]:13s} count {n} (want {want})  {first!r}')
            ok &= n == want
            text = text.replace(old, new)
        texts[key] = text
    for src, dst in p.get('add_files', []):
        f = HERE / Path(src).name
        print(f'{name:11s} add_file {src} -> {dst}: {"present" if f.exists() else "MISSING"}')
        ok &= f.exists()
print('ALL ANCHORS OK' if ok else 'ANCHOR CHECK FAILED')
sys.exit(0 if ok else 1)
