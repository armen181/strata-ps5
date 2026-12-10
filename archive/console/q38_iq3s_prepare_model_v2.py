#!/usr/bin/env python3
"""Rebuild the IQ3_S pack and contiguous expert pack after the M.2 was erased.

Same layout as q38_iq3s_prepare_model.py (6 Nov), without the lost
q38_stage_bench dependency. It refuses to finish unless experts.bin and the
expert layout text match the checksums recorded on 6 Nov
(results/q38-iq3s-2026-11-06 raw/model-preparation.json):
  experts.bin            50,292,326,400 bytes, sha256 ed9d0a87...
  native_experts.txt     sha256 d9ac2dfa...
Never overwrites an existing pack. Stop model engines first.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/data/build/q38-iq3s-prep-20261110')
MODEL = Path('/data/models/qwen38-iq3-s')
TREE = Path(os.environ.get('STRATA_TREE', '/data/build/Strata-q38-serve-20261104'))
GGUF = MODEL / 'IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf'
PACK = MODEL / 'pack'
OUT = MODEL / 'contiguous-pack'
EXPECT_BYTES = 50292326400
EXPECT_SHA = 'ed9d0a872b4d9fb992a05f3f5114107b0689767f0d95e2fb7e2ffe091000e67c'
EXPECT_LAYOUT_SHA = 'd9ac2dfa3ee63c55c9c6a6db26f72da0cec0ee41733f007e5cbbbba71617aa5d'


def available_bytes():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    return 0


for proc in Path('/proc').iterdir():
    if proc.name.isdigit():
        try:
            assert (proc / 'exe').resolve().name != 'strata', 'stop model engines before preparation'
        except OSError:
            pass
assert (MODEL / 'COMPLETE').exists(), 'download not verified yet (no COMPLETE marker)'
assert GGUF.stat().st_size == 54817524224
assert GGUF.with_name(GGUF.name.replace('00001-of', '00002-of')).stat().st_size == 28800138432
assert not OUT.exists(), 'never overwrite a prepared contiguous pack'
assert shutil.disk_usage('/data').free >= 65 * 2**30
ROOT.mkdir(parents=True, exist_ok=True)
if not PACK.exists():
    with (ROOT / 'pack.log').open('w') as log:
        subprocess.run([sys.executable, str(TREE / 'tools/iq_pack.py'), '--gguf', str(GGUF), '--out', str(PACK)],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
sys.path.insert(0, str(TREE / 'tools'))
import iq_pack as pack  # noqa: E402

model = pack.Model(GGUF)
layout, text, ne, total = pack.expert_layout(model, GGUF)
assert len(layout) == 48 and ne == 512 and total == EXPECT_BYTES, (len(layout), ne, total)
assert text == (PACK / 'native_experts.txt').read_text()
assert hashlib.sha256(text.encode()).hexdigest() == EXPECT_LAYOUT_SHA, 'expert layout differs from 6 Nov'
OUT.mkdir()
digest = hashlib.sha256()
checked, started, min_avail = 0, time.monotonic(), available_bytes()
with (OUT / 'experts.bin.part').open('x+b', buffering=0) as target:
    for layer, gt, dt, offset, blob, tensors in layout:
        assert target.tell() == offset
        parts = [model.bytes(t.name).reshape(ne, -1) for t in tensors]
        for expert in range(ne):
            if expert % 64 == 0:
                a = available_bytes()
                min_avail = min(min_avail, a)
                assert a >= 805306368, 'RAM guard'
            expected = b''.join(memoryview(part[expert]).tobytes() for part in parts)
            assert len(expected) == blob
            assert target.write(expected) == blob
            actual = os.pread(target.fileno(), blob, offset + expert * blob)
            assert actual == expected, (layer, expert)
            digest.update(actual)
            checked += 1
        os.fsync(target.fileno())
        print(f'IQ3_S layer {layer + 1}/48 byte-checked; {checked} experts; {time.monotonic() - started:.1f}s',
              flush=True)
assert checked == 48 * 512 and (OUT / 'experts.bin.part').stat().st_size == total
assert digest.hexdigest() == EXPECT_SHA, f'experts.bin sha256 {digest.hexdigest()} differs from 6 Nov'
(OUT / 'experts.bin.part').rename(OUT / 'experts.bin')
(OUT / 'experts.bin.src.json').write_text(json.dumps(pack.experts_source(model, text, total), indent=2) + '\n')
for path in PACK.iterdir():
    if path.name not in ('experts.bin', 'experts.bin.src.json', 'verified.json'):
        (OUT / path.name).symlink_to(path.absolute(), target_is_directory=path.is_dir())
verification = dict(source_gguf=str(GGUF), source_pack=str(PACK), output_pack=str(OUT), bytes=total,
                    sha256=digest.hexdigest(), matches_2026_11_06=True, experts_byte_compared=checked,
                    elapsed_seconds=time.monotonic() - started, min_available_bytes=min_avail)
(OUT / 'verified.json').write_text(json.dumps(verification, indent=2) + '\n')
(ROOT / 'model-preparation.json').write_text(json.dumps(verification, indent=2) + '\n')
print(json.dumps(verification, indent=2), flush=True)
