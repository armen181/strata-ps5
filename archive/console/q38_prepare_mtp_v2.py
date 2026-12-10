#!/usr/bin/env python3
"""Rebuild the native MTP runtime pack after the M.2 loss (10 Nov 2026).

Same three steps as q38_prepare_mtp.py (4 Nov): verify the pinned 31-tensor
BF16 block (copied from this PC's ps5-native/mtp-bf16), pack the experts as
Q2_0, write the runtime directory. Uses the base worktree's tools and the
surviving ggml gguf-py. Never starts inference; refuses to overwrite.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/data/build/q38-mtp-prep-20261110')
TREE = Path(os.environ.get('STRATA_TREE', '/data/build/Strata-q38-serve-20261104'))
ASSETS = Path('/data/models/q38-spec-assets/native-mtp')
VOCAB = Path('/data/models/q38-speed-assets/dflash2/draft_vocab.bin')


def main():
    manifest = json.loads((ASSETS / 'mtp-manifest.json').read_text())
    assert len(manifest) == 31 and sum(t['bytes'] for t in manifest) == 5214301696, 'not the pinned 31-tensor block'
    assert not (ASSETS / 'rt').exists() and not (ASSETS / 'mtp-q2_0.gguf').exists(), 'never overwrite'
    assert VOCAB.exists(), 'copy ~/Strata-0210/data/draft_vocab.bin first'
    ROOT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(TMPDIR=str(ROOT), PYTHONUNBUFFERED='1',
               STRATA_GGUF_PY='/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/gguf-py')
    steps = [
        ('verify', ['mtp_fetch.py', 'verify', '--out', str(ASSETS)]),
        ('pack', ['mtp_pack.py', '--src', str(ASSETS), '--experts', 'q2_0', '--out', str(ASSETS / 'mtp-q2_0.gguf')]),
        ('runtime', ['mtp_rt.py', '--gguf', str(ASSETS / 'mtp-q2_0.gguf'), '--out', str(ASSETS / 'rt')]),
    ]
    for phase, args in steps:
        with (ROOT / f'mtp-{phase}.log').open('w') as log:
            print(f'{phase} ...', flush=True)
            subprocess.run([sys.executable, str(TREE / 'tools' / args[0]), *args[1:]], env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    (ASSETS / 'rt' / 'draft_vocab.bin').write_bytes(VOCAB.read_bytes())
    print(f'ready: {ASSETS / "rt"}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
