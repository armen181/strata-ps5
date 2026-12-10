#!/usr/bin/env python3
"""Scalar/AVX2 comparison for deterministic mixed expert formats; no model needed."""
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def string(value):
    b = value.encode()
    return struct.pack('<Q',len(b)) + b


def fixture(path):
    rng = random.Random(3817)
    kinds = {16:66,17:74,18:98,21:110,22:82,23:136,29:56}
    header = struct.pack('<IIQQ',0x46554747,3,len(kinds),1)
    header += string('general.architecture') + struct.pack('<I',8) + string('qwen4exp')
    payload = bytearray()
    for layer,(kind,block) in enumerate(kinds.items()):
        payload += bytes(-len(payload)%32)
        header += string(f'blk.{layer}.ffn_gate_exps.weight') + struct.pack('<I3QIQ',3,2560,13,2,kind,len(payload))
        rows = bytearray(rng.randbytes(10*13*2*block))
        for at in range(0,len(rows),block):
            if kind != 29:
                struct.pack_into('<H',rows,at,0x1400)
            else:
                for s in range(4):
                    sc = struct.unpack_from('<H',rows,at+48+2*s)[0]
                    struct.pack_into('<H',rows,at+48+2*s,(sc&0xfff)|(((0x1400>>(4*s))&15)<<12))
        payload += rows
    header += bytes(-len(header)%32)
    path.write_bytes(header+payload)


class RealCpuCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='strata-native-cpu-real-')
        cls.root = Path(cls.tmp.name)
        cls.model = cls.root/'mixed.gguf'
        fixture(cls.model)
        result = subprocess.run([sys.executable,str(ROOT/'tools/build_cpu_check.py'),'--host',
                                 '--model-shard',str(cls.model),'--output',str(cls.root/'build')],
                                text=True,capture_output=True,timeout=120)
        if result.returncode:
            raise RuntimeError(result.stdout+result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_check(self):
        r = subprocess.run([str(self.root/'build/cpu-iq2-check.elf')],text=True,capture_output=True,timeout=20)
        report = json.loads(r.stdout.split('STRATA_NATIVE_JSON_BEGIN')[1].split('STRATA_NATIVE_JSON_END')[0])
        return r,report

    def test_01_mixed_real_file_path(self):
        r,report=self.run_check()
        self.assertEqual(r.returncode,0,r.stdout+r.stderr)
        self.assertEqual(report['status'],'ok')
        self.assertEqual(report['real_weights']['sampled_tensors'],7)
        self.assertEqual(report['real_weights']['kernel_cases'],42)
        self.assertEqual(report['real_weights']['scalar_comparisons'],2366)
        self.assertEqual(report['real_weights']['failed_comparisons'],0)
        print(json.dumps(report),flush=True)

    def test_02_unreadable_input_fails_overall_status(self):
        self.model.unlink()
        r,report=self.run_check()
        self.assertNotEqual(r.returncode,0)
        self.assertEqual(report['status'],'error')
        self.assertEqual(report['real_weights']['status'],'error')


if __name__ == '__main__':
    unittest.main()
