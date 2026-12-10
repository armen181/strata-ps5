#!/usr/bin/env python3
"""ELF transport tests against a loopback fixture, never a PS5."""
import importlib.util
import json
from pathlib import Path
import socket
import struct
import tempfile
import threading
import unittest

spec = importlib.util.spec_from_file_location("console", Path(__file__).resolve().parents[1] / "tools/console.py")
console = importlib.util.module_from_spec(spec)
spec.loader.exec_module(console)


class ConsoleTransport(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.elf = Path(self.temp.name) / "fixture.elf"
        data = bytearray(64)
        data[:7] = b"\x7fELF\x02\x01\x01"
        struct.pack_into("<HH", data, 16, 3, 62)
        self.elf.write_bytes(data)

    def exchange(self, response, timeout=2, max_output=131072, wait=False, max_payload=16 << 20):
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        received = bytearray()
        release = threading.Event()
        errors = []
        def serve():
            try:
                with server, server.accept()[0] as connection:
                    connection.settimeout(3)
                    while block := connection.recv(8192):
                        received.extend(block)
                    if wait:
                        release.wait(3)
                    else:
                        # Deliberately split both markers and JSON across recv calls.
                        for at in range(0, len(response), 7):
                            connection.sendall(response[at:at+7])
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:
                errors.append(error)
        worker = threading.Thread(target=serve)
        worker.start()
        try:
            result, raw = console.run_elf("127.0.0.1", server.getsockname()[1], self.elf, timeout, max_output, max_payload)
        finally:
            release.set()
            worker.join(4)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(received, self.elf.read_bytes())
        return result, raw

    def test_success(self):
        body = {"schema": "strata-native-info-v1", "status": "ok", "firmware": {"text": "test"}}
        response = b"loader log\n" + console.BEGIN + b"\n" + json.dumps(body).encode() + b"\n" + console.END + b"\n"
        result, raw = self.exchange(response)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["result"], body)
        self.assertTrue(result["payload_sent"])
        self.assertIn(console.END, raw)

    def test_open_port_is_not_success(self):
        result, _ = self.exchange(b"loader connected; no program output\n")
        self.assertEqual(result["status"], "error")
        self.assertIn("no complete", result["error"])

    def test_schema_validation(self):
        result, _ = self.exchange(console.BEGIN + b'\n{"status":"ok"}\n' + console.END)
        self.assertEqual(result["status"], "error")
        self.assertIn("schema", result["error"])

    def test_payload_failure_preserved(self):
        result, _ = self.exchange(console.BEGIN + b'\n{"schema":"strata-native-test","status":"error","reason":"read failed"}\n' + console.END)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["result"]["reason"], "read failed")

    def test_deadline(self):
        result, _ = self.exchange(b"", timeout=0.1, wait=True)
        self.assertEqual(result["status"], "error")
        self.assertLess(result["elapsed_seconds"], 2)

    def test_output_limit(self):
        result, _ = self.exchange(b"x" * 2048, max_output=128)
        self.assertEqual(result["status"], "error")
        self.assertIn("limit", result["error"])

    def test_non_elf_never_sent(self):
        self.elf.write_bytes(b"not a program")
        with self.assertRaisesRegex(ValueError, "ELF64"):
            console.run_elf("127.0.0.1", 1, self.elf)

    def test_large_installer_requires_explicit_size(self):
        with self.elf.open('r+b') as stream:
            stream.truncate((16 << 20) + 1)
        with self.assertRaisesRegex(ValueError, 'transport limit'):
            console.run_elf('127.0.0.1', 1, self.elf)
        response = console.BEGIN + b'\n{"schema":"strata-native-test","status":"ok"}\n' + console.END
        result, _ = self.exchange(response, max_payload=32 << 20)
        self.assertEqual(result['status'], 'ok')
        with self.assertRaisesRegex(ValueError, 'admission'):
            console.run_elf('127.0.0.1', 1, self.elf, max_payload=65 << 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
