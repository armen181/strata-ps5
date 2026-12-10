#!/usr/bin/env python3
"""Loopback checks for resumable fixed-file transfer and full file hashing."""
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('download_model', ROOT / 'tools/download_model.py')
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)


class ModelTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.data = [bytes((i * 7 + 19) % 256 for i in range(1000003)), b'abc']
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        cls.config = {'host': '127.0.0.1', 'port': port, 'key': '0' * 64}
        macros = {'SN_PORT': port, 'SN_KEY': cls.config['key'], 'SN_PEER': '127.0.0.1',
                  'SN_PARENT': str(cls.root / 'native'), 'SN_MODELS': str(cls.root / 'native/models'),
                  'SN_ROOT': str(cls.root / 'native/models/probe')}
        for i, data in enumerate(cls.data):
            macros.update({f'SN_FILE{i}': f'shard{i}.gguf', f'SN_SIZE{i}': len(data),
                           f'SN_HASH{i}': hashlib.sha256(data).hexdigest()})
        (cls.root / 'transfer_config.h').write_text(''.join(f'#define {k} {json.dumps(v) if isinstance(v,str) else str(v)+"ULL"}\n' for k,v in macros.items()))
        cls.binary = cls.root / 'receiver'
        subprocess.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-I', str(cls.root),
                        '-I', str(ROOT / 'include'), str(ROOT / 'src/native_model_receiver.c'), '-o', str(cls.binary)], check=True, timeout=30)
        cls.proc = subprocess.Popen([str(cls.binary)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        cls.proc.stdout.readline()
        ready = json.loads(cls.proc.stdout.readline())
        cls.proc.stdout.readline()
        if ready['status'] != 'ok':
            raise RuntimeError(f'receiver startup failed: {ready}')

    @classmethod
    def tearDownClass(cls):
        if cls.proc.poll() is None:
            relay.command(cls.config, 4)
            cls.proc.wait(5)
        cls.proc.stdout.close()
        cls.proc.stderr.close()
        cls.temp.cleanup()

    def test_01_status(self):
        self.assertEqual(relay.command(self.config, 1), {'status': 'ok', 'partial': 0, 'final': 0})

    def test_02_resume_after_interruption(self):
        data = self.data[0]
        with relay.connect(self.config, 2, 0, 0, len(data)) as sock:
            self.assertEqual(relay.line(sock)['status'], 'ready')
            sock.sendall(data[:12345])
            sock.shutdown(socket.SHUT_WR)
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                relay.line(sock)
        self.assertEqual(relay.command(self.config, 1)['partial'], 12345)
        with relay.connect(self.config, 2, 0, 12345, len(data)-12345) as sock:
            self.assertEqual(relay.line(sock)['status'], 'ready')
            sock.sendall(data[12345:])
            self.assertEqual(relay.line(sock)['status'], 'ok')

    def test_03_hash_and_publish(self):
        result = relay.command(self.config, 3)
        self.assertEqual(result['sha256'], hashlib.sha256(self.data[0]).hexdigest())
        self.assertEqual(result['verified_bytes'], len(self.data[0]))
        self.assertEqual((self.root / 'native/models/probe/shard0.gguf').read_bytes(), self.data[0])
        self.assertFalse((self.root / 'native/models/probe/shard0.gguf.part').exists())

    def test_04_preserve_existing_final(self):
        with relay.connect(self.config, 2, 0, 0, 1) as sock:
            with self.assertRaisesRegex(RuntimeError, 'existing final'):
                relay.line(sock)
        self.assertEqual((self.root / 'native/models/probe/shard0.gguf').read_bytes(), self.data[0])

    def test_05_bad_hash_is_not_published(self):
        with relay.connect(self.config, 2, 1, 0, 3) as sock:
            self.assertEqual(relay.line(sock)['status'], 'ready')
            sock.sendall(b'bad')
            self.assertEqual(relay.line(sock)['status'], 'ok')
        with self.assertRaisesRegex(RuntimeError, 'SHA256 mismatch'):
            relay.command(self.config, 3, 1)
        self.assertFalse((self.root / 'native/models/probe/shard1.gguf').exists())

    def test_06_sha256_abc_known_vector(self):
        # Replace only this local, deliberately corrupt test part.
        (self.root / 'native/models/probe/shard1.gguf.part').write_bytes(b'abc')
        result = relay.command(self.config, 3, 1)
        self.assertEqual(result['sha256'], 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')

    def test_07_invalid_offsets_are_refused(self):
        with relay.connect(self.config, 2, 0, 2**63, 1) as sock:
            with self.assertRaisesRegex(RuntimeError, 'invalid range'):
                relay.line(sock)


if __name__ == '__main__':
    unittest.main(verbosity=2)
