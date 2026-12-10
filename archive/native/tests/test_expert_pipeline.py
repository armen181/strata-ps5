#!/usr/bin/env python3
"""Synthetic split GGUFs; never reads or writes a model download."""
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

BINARY = Path(sys.argv.pop(1)).resolve()

def string(value):
    data = value.encode()
    return struct.pack('<Q', len(data)) + data

def make_shards(root, *, hidden=2560, intermediate=640, gu_type=17, down_type=20, wrong_shape=False, missing=False, cut=False):
    rng = random.Random(3817)
    experts = 3
    metadata = {'general.architecture': 'qwen4exp', 'qwen4exp.block_count': 1,
                'qwen4exp.embedding_length': hidden, 'qwen4exp.expert_feed_forward_length': intermediate,
                'qwen4exp.expert_count': experts, 'qwen4exp.expert_used_count': 2,
                'qwen4exp.attention.head_count': 24, 'qwen4exp.attention.head_count_kv': 2}
    roles = []
    for index, name in enumerate(('gate', 'up', 'down')):
        kind = gu_type if index < 2 else down_type
        elements,block = {16:(256,66),17:(256,74),22:(256,82),29:(256,56),42:(64,18),20:(32,18)}[kind]
        columns,rows = (hidden,intermediate) if index < 2 else (intermediate,hidden)
        count = columns // elements * rows * experts
        data = bytearray(rng.randbytes(count * block))
        for at in range(0, len(data), block):
            scale = 0x0c00 if index < 2 else 0x1000
            if kind != 29:
                struct.pack_into('<H', data, at, scale)  # finite, small scales
            else:
                for s in range(4):
                    sc=struct.unpack_from('<H',data,at+48+2*s)[0]
                    struct.pack_into('<H',data,at+48+2*s,(sc&0xfff)|(((scale>>(4*s))&15)<<12))
        shape = (columns, rows + (1 if wrong_shape and index == 0 else 0), experts)
        roles.append((f'blk.0.ffn_{name}_exps.weight', shape, kind, data))
    for shard in range(2):
        items = roles[:2] if shard == 0 else roles[2:]
        if missing and shard == 0:
            items = items[:1]
        meta = dict(metadata) if shard == 0 else {}
        meta.update({'split.count': 2, 'split.no': shard, 'split.tensors.count': 2 if missing else 3})
        header = struct.pack('<IIQQ', 0x46554747, 3, len(items), len(meta))
        for key, value in meta.items():
            header += string(key) + (struct.pack('<I', 8) + string(value) if isinstance(value, str) else struct.pack('<IQ', 10, value))
        payload = bytearray()
        for name, shape, kind, data in items:
            payload += bytes(-len(payload) % 32)
            header += string(name) + struct.pack('<I3QIQ', 3, *shape, kind, len(payload))
            payload += data
        header += bytes(-len(header) % 32)
        data = header + payload
        if cut and shard == 1:
            data = data[:-1]
        (root / f'synthetic-0000{shard+1}-of-00002.gguf').write_bytes(data)
    return root / 'synthetic-00001-of-00002.gguf'

class ExpertPipeline(unittest.TestCase):
    def run_fixture(self, success, **options):
        with tempfile.TemporaryDirectory(prefix='strata-native-expert-') as name:
            path = make_shards(Path(name), **options)
            result = subprocess.run([str(BINARY), str(path)], text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0 if success else 1, result.stdout + result.stderr)
            report = json.loads(result.stdout)
            if success:
                self.assertEqual(report['scalar_comparisons'], options.get('hidden', 2560) * 15)
                self.assertFalse(report['inference_available'])
                print(json.dumps(report), flush=True)
            return report

    def test_target_expert_dimensions(self):
        self.run_fixture(True)

    def test_small_expert_dimensions(self):
        self.run_fixture(True, hidden=256, intermediate=32)

    def test_pack_iq2_xxs_q2_0(self):
        self.run_fixture(True,gu_type=16,down_type=42)

    def test_pack_iq2_s_q2_0(self):
        self.run_fixture(True,gu_type=22,down_type=42)

    def test_pack_iq1_m_q2_0(self):
        self.run_fixture(True,gu_type=29,down_type=42)

    def test_refuses_wrong_shape(self):
        self.assertIn('shape or payload', self.run_fixture(False, wrong_shape=True)['error'])

    def test_refuses_missing_role(self):
        self.assertIn('missing', self.run_fixture(False, missing=True)['error'])

    def test_refuses_truncated_role(self):
        self.assertIn('shape or payload', self.run_fixture(False, cut=True)['error'])

if __name__ == '__main__':
    unittest.main()
