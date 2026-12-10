#!/usr/bin/env python3
"""Prepare the downloaded IQ3_S model with bounded, exact expert copies."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/data/build/q38-iq3s-20261106')
MODEL = Path('/data/models/qwen38-iq3-s')
TREE = Path('/data/build/Strata-q38-serve-20261104')
GGUF = MODEL / 'IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf'
PACK = MODEL / 'pack'
OUT = MODEL / 'contiguous-pack'
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():
        continue
    try:
        exe = (proc / 'exe').resolve()
    except OSError:
        continue
    assert exe.name != 'strata', 'stop model engines before preparation'
assert GGUF.stat().st_size == 54817524224
assert GGUF.with_name(GGUF.name.replace('00001-of', '00002-of')).stat().st_size == 28800138432
assert not PACK.exists() and not OUT.exists(), 'never overwrite a prepared model'
assert shutil.disk_usage('/data').free >= 65 * 2**30
ROOT.mkdir(exist_ok=False)
shutil.copyfile(MODEL / 'download.status', ROOT / 'source-download-status.txt')
with (ROOT / 'pack.log').open('w') as log:
    subprocess.run([sys.executable, str(TREE / 'tools/iq_pack.py'),
                    '--gguf', str(GGUF), '--out', str(PACK)],
                   check=True, stdout=log, stderr=subprocess.STDOUT)
sys.path.insert(0, str(TREE / 'tools'))
sys.path.insert(0, '/data/build/q38-admit-20261104')
import iq_pack as pack
from q38_stage_bench import KernelJournal, snapshot
model = pack.Model(GGUF)
layout, text, ne, total = pack.expert_layout(model, GGUF)
assert len(layout) == 48 and ne == 512 and total == 50292326400
assert text == (PACK / 'native_experts.txt').read_text()
assert all(all(t.type_name != 'NVFP4' for t in row[5]) for row in layout)
OUT.mkdir()
digest = hashlib.sha256()
checked, started, samples = 0, time.monotonic(), []
journal = KernelJournal()
assert not journal.poll(), 'kernel fault before preparation'
journal.pressure_events.clear()
def guard():
    s = snapshot(); samples.append(s); journal.poll()
    assert s['gtt_bytes'] <= 6606028800, 'GTT guard'
    assert s['available_bytes'] >= 805306368, 'RAM guard'
    assert not journal.events and not journal.pressure_events, 'kernel journal guard'
with journal.follow(), (OUT / 'experts.bin.part').open('x+b', buffering=0) as target:
    for layer, gt, dt, offset, blob, tensors in layout:
        assert target.tell() == offset
        parts = [model.bytes(t.name).reshape(ne, -1) for t in tensors]
        for expert in range(ne):
            if expert % 64 == 0:
                guard()
            expected = b''.join(memoryview(part[expert]).tobytes() for part in parts)
            assert len(expected) == blob
            assert target.write(expected) == blob
            actual = os.pread(target.fileno(), blob, offset + expert * blob)
            assert actual == expected, (layer, expert)
            digest.update(actual); checked += 1
        os.fsync(target.fileno())
        print(f'IQ3_S layer {layer + 1}/48 byte-checked; {checked} experts; {time.monotonic() - started:.1f}s', flush=True)
guard()
assert checked == 48 * 512 and (OUT / 'experts.bin.part').stat().st_size == total
(OUT / 'experts.bin.part').rename(OUT / 'experts.bin')
(OUT / 'experts.bin.src.json').write_text(json.dumps(pack.experts_source(model, text, total), indent=2) + '\n')
for path in PACK.iterdir():
    if path.name not in ('experts.bin', 'experts.bin.src.json', 'verified.json'):
        (OUT / path.name).symlink_to(path.absolute(), target_is_directory=path.is_dir())
verification = dict(source_gguf=str(GGUF), source_pack=str(PACK), output_pack=str(OUT),
                    bytes=total, sha256=digest.hexdigest(), experts_byte_compared=checked,
                    elapsed_seconds=time.monotonic() - started, quantization_changed=False,
                    native_experts_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    max_gtt_bytes=max(s['gtt_bytes'] for s in samples),
                    min_available_bytes=min(s['available_bytes'] for s in samples),
                    kernel_faults=journal.events, kernel_pressure_events=journal.pressure_events)
(OUT / 'verified.json').write_text(json.dumps(verification, indent=2) + '\n')
(ROOT / 'prepare-samples.json').write_text(json.dumps(samples, indent=2) + '\n')
comparison = []
for name in ('tokenizer.json', 'vocab.json', 'merges.txt', 'token_type.json', 'chat_template.jinja'):
    own = hashlib.sha256((PACK / 'tokenizer' / name).read_bytes()).hexdigest()
    coder = hashlib.sha256((Path('/data/models/qwen38-coder-iq1-m/pack/tokenizer') / name).read_bytes()).hexdigest()
    comparison.append(dict(file=name, iq3s_sha256=own, coder_sha256=coder, equal=own == coder))
(ROOT / 'tokenizer-comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
assert all(row['equal'] for row in comparison), 'verify draft vocabulary before DFlash2 use'
(ROOT / 'model-preparation.json').write_text(json.dumps(verification, indent=2) + '\n')
print(json.dumps(verification, indent=2), flush=True)
