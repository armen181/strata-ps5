#!/usr/bin/env python3
"""Exercise the native bring-up reader on tiny, explicitly synthetic GGUFs."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

BINARY = Path(sys.argv.pop(1)).resolve()


def string(value):
    data = value.encode()
    return struct.pack('<Q', len(data)) + data


def gguf(tensors=(('probe.iq3_s', 256, 21, 0),), payload=bytes((i * 7 + 11) % 256 for i in range(110)), split=None):
    meta = string('general.architecture') + struct.pack('<I', 8) + string('qwen4exp')
    if split is not None:
        for key, value in zip(('split.count', 'split.no', 'split.tensors.count'), split):
            meta += string(key) + struct.pack('<IQ', 10, value)
    data = struct.pack('<IIQQ', 0x46554747, 3, len(tensors), 4 if split is not None else 1) + meta
    for name, elements, kind, offset in tensors:
        data += string(name) + struct.pack('<IQIQ', 1, elements, kind, offset)
    data += bytes(-len(data) % 32)
    return data + payload


class ModelCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_file(self, data, *, name='probe.gguf', success=True):
        path = self.root / name
        path.write_bytes(data)
        proc = subprocess.run([str(BINARY), str(path)], capture_output=True, text=True, timeout=5)
        self.assertEqual(proc.returncode, 0 if success else 1, proc.stdout + proc.stderr)
        result = json.loads(proc.stdout.split('STRATA_NATIVE_JSON_BEGIN')[1].split('STRATA_NATIVE_JSON_END')[0])
        self.assertEqual(result['status'], 'ok' if success else 'error')
        self.assertFalse(result['inference_available'])
        self.assertEqual(result['generated_tokens'], 0)
        return result

    def test_reads_iq3_s_payload_without_claiming_model_admission(self):
        report = self.run_file(gguf())['detail']
        self.assertEqual(report['validated_tensor_spans'], 1)
        self.assertEqual(report['iq3_s_tensors'], 1)
        self.assertEqual(report['sample_bytes'], 2)
        self.assertFalse(report['target_metadata_matches'])
        self.assertTrue(report['geometry_error'])
        expected = 14695981039346656037
        for byte in (11, (109 * 7 + 11) % 256):
            expected = ((expected ^ byte) * 1099511628211) % (1 << 64)
        self.assertEqual(report['sample_fnv1a64'], format(expected, 'x'))

    def test_rejects_cut_payload(self):
        self.assertIn('payload span', self.run_file(gguf()[:-1], success=False)['error'])

    def test_rejects_overlapping_tensors(self):
        data = gguf((('first', 256, 21, 0), ('second', 256, 21, 0)))
        self.assertIn('overlapping', self.run_file(data, success=False)['error'])

    def test_requires_every_shard(self):
        result = self.run_file(gguf(), name='model-00001-of-00002.gguf', success=False)
        self.assertIn('missing model shard', result['error'])

    def test_reads_both_shards(self):
        (self.root / 'model-00002-of-00002.gguf').write_bytes(gguf((('second', 256, 21, 0),), split=(2,1,2)))
        report = self.run_file(gguf(split=(2,0,2)), name='model-00001-of-00002.gguf')['detail']
        self.assertEqual(len(report['shards']), 2)
        self.assertEqual(report['validated_tensor_spans'], 2)
        self.assertTrue(report['split_metadata_validated'])

    def test_rejects_another_shards_split_keys(self):
        (self.root / 'model-00002-of-00002.gguf').write_bytes(gguf((('second',256,21,0),), split=(2,0,2)))
        report = self.run_file(gguf(split=(2,0,2)), name='model-00001-of-00002.gguf', success=False)
        self.assertIn('does not declare itself shard', report['error'])

    def test_bounds_counts_before_parser_allocation(self):
        header = struct.pack('<IIQQ', 0x46554747, 3, 2**60, 0)
        self.assertIn('limits exceeded', self.run_file(header, success=False)['error'])

    def test_bounds_split_count(self):
        self.assertIn('at most 16 shards', self.run_file(gguf(), name='model-00001-of-99999.gguf', success=False)['error'])

    def test_rejects_shape_overflow(self):
        self.assertIn('payload span', self.run_file(gguf((('overflow', 2**63, 0, 0),)), success=False)['error'])

    def test_reports_current_iq2_xs_target(self):
        result = self.run_file(gguf((('probe.iq2_xs', 256, 17, 0),), bytes(74)))['detail']
        self.assertEqual(result['target_quantization'], 'IQ2_XS')
        self.assertEqual(result['iq2_xs_tensors'], 1)
        self.assertEqual(result['iq3_s_tensors'], 0)
        self.assertFalse(result['target_metadata_matches'])  # deliberately incomplete synthetic geometry


if __name__ == '__main__':
    unittest.main()
