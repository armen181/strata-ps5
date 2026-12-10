#!/usr/bin/env python3
"""Host-only integration checks. All payloads live in a temporary directory."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

EXECUTABLE = Path(sys.argv.pop(1)).resolve()
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_trace", ROOT / "tools/prepare_trace.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class StorageCLI(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = bytes((index * 37 + index // 4096) % 256 for index in range(65536))
        self.sources = [self.root / f"source{i}.bin" for i in range(2)]
        for source in self.sources:
            source.write_bytes(self.data)
        self.trace = self.root / "requests.tsv"
        self.trace.write_text("# origin=integration-fixture\nbatch key offset bytes fnv1a64\n" + "".join(
            f"{i // 4} key{i} {i * 4096} 4096 {prepare.fnv1a64(self.data[i*4096:(i+1)*4096])}\n"
            for i in range(16)))

    def run_replay(self, *extra, ok=True):
        result = subprocess.run([str(EXECUTABLE), "--trace", str(self.trace),
                                 "--source0", str(self.sources[0]), *map(str, extra)],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0 if ok else 2, result.stdout + result.stderr)
        parsed = json.loads(result.stdout)
        self.assertEqual(parsed["status"], "ok" if ok else "error")
        return parsed

    def test_balanced_accounting_and_read_only(self):
        report = self.run_replay("--source1", self.sources[1], "--placement", "balanced", "--verify")
        self.assertEqual(report["bytes"], 65536)
        self.assertEqual(report["verified_requests"], 16)
        self.assertEqual([s["bytes"] for s in report["sources"]], [32768, 32768])
        self.assertEqual(report["build_target"], "host-posix")
        self.assertTrue(report["same_filesystem"])
        self.assertFalse(report["same_file"])
        self.assertEqual(report["physical_drive_independence"], "not-established")
        self.assertTrue(report["verification_in_timed_region"])
        for source in self.sources:
            self.assertEqual(source.read_bytes(), self.data)

    def test_single_and_unverified(self):
        report = self.run_replay()
        self.assertEqual(report["workers"], [2, 0])
        self.assertEqual(report["verified_requests"], 0)
        self.assertFalse(report["verification_in_timed_region"])
        self.assertEqual(report["sources"][0]["bytes"], report["bytes"])

    def test_same_file_is_disclosed(self):
        report = self.run_replay("--source1", self.sources[0], "--placement", "balanced")
        self.assertTrue(report["same_file"])

    def test_corrupt_replica_fails_verification(self):
        self.sources[1].write_bytes(b"\0" * len(self.data))
        report = self.run_replay("--source1", self.sources[1], "--placement", "balanced", "--verify", ok=False)
        self.assertIn("checksum mismatch", report["error"])

    def test_range_and_missing_source(self):
        self.sources[0].write_bytes(self.data[:4096])
        self.assertIn("outside source", self.run_replay(ok=False)["error"])
        self.assertIn("requires source1", self.run_replay("--placement", "balanced", ok=False)["error"])

    def test_non_file_rejected_without_blocking(self):
        self.sources[0].unlink()
        os.mkfifo(self.sources[0])
        self.assertIn("regular file", self.run_replay(ok=False)["error"])

    def test_options_and_json(self):
        self.assertIn("workers", self.run_replay("--workers", "0", ok=False)["error"])
        self.assertIn("weights", self.run_replay("--weights", "nan,1", ok=False)["error"])
        self.assertIn("duplicate", self.run_replay("--verify", "--verify", ok=False)["error"])
        label = 'quoted"\\\n café'
        self.assertEqual(self.run_replay("--label", label)["label"], label)

    def test_direct_aligned_read(self):
        # OS/filesystem support is conditional; successful host direct reads are
        # still not proof of a cold media read or native PS5 behavior.
        result = subprocess.run([str(EXECUTABLE), "--trace", str(self.trace), "--source0",
                                 str(self.sources[0]), "--direct", "--verify"],
                                capture_output=True, text=True, timeout=10)
        report = json.loads(result.stdout)
        if result.returncode:
            if any(s in report["error"] for s in ["unavailable", "Invalid argument", "not supported"]):
                self.skipTest(report["error"])
            self.fail(report["error"])
        self.assertEqual(report["verified_requests"], 16)
        self.assertTrue(report["sources"][0]["direct_requested"])

    def test_unaligned_direct_request_verified_and_accounted(self):
        self.trace.write_text("batch key offset bytes fnv1a64\n0 a 1 4096 " +
                              prepare.fnv1a64(self.data[1:4097]) + "\n")
        result = subprocess.run([str(EXECUTABLE), "--trace", str(self.trace), "--source0",
                                 str(self.sources[0]), "--direct", "--verify"],
                                capture_output=True, text=True, timeout=10)
        report = json.loads(result.stdout)
        if result.returncode and any(s in report["error"] for s in ["unavailable", "Invalid argument", "not supported"]):
            self.skipTest(report["error"])
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(report["bytes"], 4096)
        self.assertEqual(report["read_bytes"], 8192)
        self.assertEqual(report["verified_requests"], 1)

    def test_direct_padding_cannot_read_past_file(self):
        self.sources[0].write_bytes(self.data[:65535])
        self.trace.write_text("batch key offset bytes fnv1a64\n0 a 61440 4095 -\n")
        report = self.run_replay("--direct", ok=False)
        self.assertTrue(any(s in report["error"] for s in ["outside source", "unavailable", "Invalid argument", "not supported"]))

    def test_synthetic_generator(self):
        directory = self.root / "generated"
        args = argparse.Namespace(directory=directory, mib=1, batches=2, requests_per_batch=4, piece_kib=4)
        report = prepare.synthetic(args)
        self.assertFalse(report["inference_measurement"])
        self.assertEqual((directory / "source0.bin").read_bytes(), (directory / "source1.bin").read_bytes())
        result = subprocess.run([str(EXECUTABLE), "--trace", str(directory / "requests.tsv"),
                                 "--source0", str(directory / "source0.bin"), "--verify"],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(json.loads(result.stdout)["verified_requests"], 8)
        with self.assertRaises(FileExistsError):
            prepare.synthetic(args)
        args.mib, args.piece_kib = 128, 65540
        with self.assertRaisesRegex(ValueError, "65536"):
            prepare.synthetic(args)

    def test_route_conversion_and_malformed_input(self):
        layout = self.root / "native_experts.txt"
        layout.write_text("# strata native experts v3: (n_expert 4, total 32768)\n"
                          "0 18 20 0 4096 100 200 300\n1 18 20 16384 4096 400 500 600\n")
        routing = self.root / "routing.bin"
        def record(layer, ids):
            return struct.pack("<ii", layer, len(ids)) + struct.pack(f"<{len(ids)}i", *ids) + b"\0" * (4 * len(ids))
        routing.write_bytes(record(0, [0, 2]) + record(0, [2, 3]) + record(1, [1, 2]))
        output = self.root / "converted.tsv"
        args = argparse.Namespace(routing_bin=routing, native_experts=layout, output=output, max_batches=None)
        manifest = prepare.routes(args)
        self.assertEqual((manifest["requests"], manifest["batches"], manifest["logical_read_bytes"]), (5, 2, 20480))
        self.assertFalse(manifest["cache_simulated"])
        lines = [s.split() for s in output.read_text().splitlines() if s and not s.startswith("#")][1:]
        self.assertEqual([int(s[2]) for s in lines], [0, 8192, 12288, 20480, 24576])
        self.assertTrue(all(s[4] == "-" for s in lines))
        with self.assertRaises(ValueError):
            prepare.routes(args)
        self.assertTrue(output.exists())
        output.unlink()
        routing.write_bytes(record(0, [0, 2])[:-1])
        with self.assertRaisesRegex(ValueError, "truncated"):
            prepare.routes(args)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob("*.part")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
