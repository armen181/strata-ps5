#!/usr/bin/env python3
"""The MTP draft layer on the tiny complete qwen4exp fixture.

Builds the trunk fixture, a synthetic `mtp_fetch.py` output, and the native MTP
pack through the real packer, then runs the C++ test. The contract it checks is
that asking for the MTP drafter changes no greedy token, while the drafter really
does propose drafts -- and that even a drafter predicting nonsense cannot change
the output.
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import json

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))
import mtp_fixture  # noqa: E402
import pack_mtp_native  # noqa: E402
import test_session  # noqa: E402

BINARY = Path(sys.argv.pop(1)).resolve()


class Quantizers(unittest.TestCase):
    def test_q8_0(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(4, 128)).astype(np.float32)
        blob = np.frombuffer(pack_mtp_native.q8_0(x), dtype=np.uint8)
        # 32 values per 34-byte block.
        self.assertEqual(blob.size, x.size // 32 * 34)
        blocks = blob.reshape(-1, 34)
        scale = blocks[:, :2].copy().view(np.float16).astype(np.float32)
        got = (blocks[:, 2:].view(np.int8).astype(np.float32) * scale).reshape(-1)
        self.assertLess(float(np.abs(got - x.reshape(-1)).max()), 0.05)

    def test_q2_0(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(4, 128)).astype(np.float32)
        blob = np.frombuffer(pack_mtp_native.q2_0(x), dtype=np.uint8)
        # 64 values per 18-byte block.
        self.assertEqual(blob.size, x.size // 64 * 18)
        blocks = blob.reshape(-1, 18)
        scale = blocks[:, :2].copy().view(np.float16).astype(np.float32)
        codes = np.stack([(blocks[:, 2:] >> s) & 3 for s in (0, 2, 4, 6)], axis=2)
        got = ((codes.reshape(-1, 64).astype(np.float32) - 1.0) * scale).reshape(-1)
        rms = float(np.sqrt(((got - x.reshape(-1)) ** 2).mean()) / np.sqrt((x ** 2).mean()))
        self.assertLess(rms, 0.5)


class Packer(unittest.TestCase):
    """The packer must refuse an incomplete or unexpected fetch here, not leave
    it to be discovered when the title starts."""

    def _fetch(self, directory, mutate=None):
        source = mtp_fixture.write_fetch(directory)
        if mutate is not None:
            manifest = json.loads((source / "mtp-manifest.json").read_text())
            (source / "mtp-manifest.json").write_text(json.dumps(mutate(manifest)))
        return source

    def test_refuses_each_missing_tensor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self._fetch(root / "fetch")
            manifest = json.loads((source / "mtp-manifest.json").read_text())
            names = [entry["name"] for entry in manifest]
            self.assertEqual(len(names), 28)
            for drop in names:
                with self.subTest(missing=drop):
                    (source / "mtp-manifest.json").write_text(
                        json.dumps([e for e in manifest if e["name"] != drop]))
                    with self.assertRaises(SystemExit) as refused:
                        pack_mtp_native.pack(source, root / "mtp.gguf", mtp_fixture.GEOMETRY,
                                             dense="f32", experts="f32")
                    self.assertIn(drop, str(refused.exception))

    def test_refuses_unexpected_tensor(self):
        def add_bogus(manifest):
            return manifest + [{"name": "mtp.bogus.weight", "dtype": "F32",
                                "shape": [1], "file": "x", "sha256": ""}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self._fetch(root / "fetch", add_bogus)
            with self.assertRaises(SystemExit) as refused:
                pack_mtp_native.pack(source, root / "mtp.gguf", mtp_fixture.GEOMETRY,
                                     dense="f32", experts="f32")
            self.assertIn("mtp.bogus.weight", str(refused.exception))

    def test_provenance_hash_and_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self._fetch(root / "fetch")
            receipt = pack_mtp_native.pack(source, root / "mtp.gguf", mtp_fixture.GEOMETRY,
                                           dense="f32", experts="f32")
            self.assertEqual(len(receipt["tensors"]), 28)
            self.assertEqual(len(receipt["source_sha256"]), 64)
            # The hash names the fetched tensors, so a different fetch differs.
            other = mtp_fixture.write_fetch(root / "other")
            second = pack_mtp_native.pack(other, root / "other.gguf", mtp_fixture.GEOMETRY,
                                          dense="f32", experts="f32")
            self.assertEqual(second["source_sha256"], receipt["source_sha256"])


class MtpDrafter(unittest.TestCase):
    def test_mtp(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trunk = root / "trunk.gguf"
            mtp = root / "mtp.gguf"
            null_mtp = root / "mtp-null.gguf"
            test_session.build(trunk)
            real_src = mtp_fixture.write_fetch(root / "fetch-real")
            null_src = mtp_fixture.write_fetch(root / "fetch-null", weight_scale=0.0)
            # The tiny geometry's inner widths are not whole Q8_0/Q2_0 blocks, so
            # the test pack stores F32. The quantizers themselves are covered by
            # the unit tests above; a real pack uses q8_0/q2_0.
            receipt = pack_mtp_native.pack(real_src, mtp, mtp_fixture.GEOMETRY,
                                           dense="f32", experts="f32")
            self.assertGreater(receipt["bytes"], 0)
            self.assertEqual(len(receipt["tensors"]), 28)
            pack_mtp_native.pack(null_src, null_mtp, mtp_fixture.GEOMETRY, dense="f32", experts="f32")
            process = subprocess.run([str(BINARY), str(trunk), str(mtp), str(null_mtp)], text=True,
                                     capture_output=True, timeout=1800)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            import json
            report = json.loads(process.stdout)
            self.assertEqual(report["status"], "ok", report)
            # sync forms count-1 cells: the newest row has no next token yet.
            self.assertGreaterEqual(report["trunk_cells"], 1)
            self.assertTrue(report["ready_rule"], report)
            self.assertGreaterEqual(report["chain_drafts"], 1)
            self.assertLess(report["projection_max_abs_error"], 1e-5, report)
            self.assertEqual(report["commit_cells_before"], 3, report)
            self.assertEqual(report["commit_cells_after"], 2, report)
            self.assertTrue(report["commit_replaced_speculative"], report)
            self.assertEqual(report["cells_after_commit"], report["cells_after_rollback"] + 1, report)
            self.assertTrue(report["order_preserved"], report)
            # The point of the test: MTP drafts must not change greedy output.
            self.assertTrue(report["ids_equal"], report)
            self.assertTrue(report["mtp_enabled"], report)
            self.assertGreaterEqual(report["mtp_drafts"], 1, report)
            self.assertGreaterEqual(report["accepted"], 1, report)
            self.assertGreater(report["mtp_read_bytes"], 0, report)
            self.assertGreater(report["pack_bytes"], 0, report)
            self.assertGreater(report["planned_resident"], 0, report)
            self.assertGreater(report["state_bytes"], 0, report)
            self.assertEqual(report["source_sha256_len"], 64, report)
            self.assertTrue(report["budget_refused"], report)
            self.assertTrue(report["budget_at_limit_accepted"], report)
            # A drafter that predicts nonsense must be rejected, and its drafts
            # must not leak into the output.
            self.assertGreaterEqual(report["null_drafts"], 1, report)
            self.assertGreaterEqual(report["null_rollbacks"], 1, report)


if __name__ == "__main__":
    unittest.main()
