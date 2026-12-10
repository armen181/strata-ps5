#!/usr/bin/env python3
"""Build the IQ2_XS pack and contiguous expert pack (13 Nov 2026), from q38_iq3s_prepare_model_v2.py.

Same layout and checks as the IQ3_S build: every expert is written, read back and compared with the GGUF bytes. The
download (dl_qwen38_iq2xs.py) must have verified both shards' sha256 first. experts.bin must have the size of the
7 Nov IQ2_XS pack (35,454,976,000 bytes); its sha256 is recorded in verified.json.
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

ROOT = Path('/data/build/q38-iq2xs-prep-20261113')
MODEL = Path('/data/models/qwen38-iq2-xs')
TREE = Path(os.environ.get('STRATA_TREE', '/data/build/Strata-q38-serve-20261104'))
GGUF = MODEL / 'Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf'
PACK = MODEL / 'pack'
OUT = MODEL / 'contiguous-pack'
EXPECT_BYTES = 35454976000   # the 7 Nov IQ2_XS contiguous pack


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
dl = (MODEL / 'download.log').read_text()
assert dl.count('sha256 OK') == 2 and '== DONE' in dl, 'download not verified yet (download.log)'
assert GGUF.stat().st_size == 39225954592
assert GGUF.with_name(GGUF.name.replace('00001-of', '00002-of')).stat().st_size == 28800138432
assert not OUT.exists(), 'never overwrite a prepared contiguous pack'
assert shutil.disk_usage('/data').free >= 45 * 2**30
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
        print(f'IQ2_XS layer {layer + 1}/48 byte-checked; {checked} experts; {time.monotonic() - started:.1f}s',
              flush=True)
assert checked == 48 * 512 and (OUT / 'experts.bin.part').stat().st_size == total
(OUT / 'experts.bin.part').rename(OUT / 'experts.bin')
(OUT / 'experts.bin.src.json').write_text(json.dumps(pack.experts_source(model, text, total), indent=2) + '\n')
for path in PACK.iterdir():
    if path.name not in ('experts.bin', 'experts.bin.src.json', 'verified.json'):
        (OUT / path.name).symlink_to(path.absolute(), target_is_directory=path.is_dir())
verification = dict(source_gguf=str(GGUF), source_pack=str(PACK), output_pack=str(OUT), bytes=total,
                    sha256=digest.hexdigest(), layout_sha256=hashlib.sha256(text.encode()).hexdigest(), experts_byte_compared=checked,
                    elapsed_seconds=time.monotonic() - started, min_available_bytes=min_avail)
(OUT / 'verified.json').write_text(json.dumps(verification, indent=2) + '\n')
(ROOT / 'model-preparation.json').write_text(json.dumps(verification, indent=2) + '\n')
print(json.dumps(verification, indent=2), flush=True)
