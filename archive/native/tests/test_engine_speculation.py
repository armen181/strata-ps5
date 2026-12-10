#!/usr/bin/env python3
"""Build the tiny complete qwen4exp fixture and check suffix speculation."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_session  # noqa: E402

BINARY = Path(sys.argv.pop(1)).resolve()


class EngineSpeculation(unittest.TestCase):
    def test_greedy_equivalence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.gguf"
            test_session.build(path)
            process = subprocess.run([str(BINARY), str(path)], text=True,
                                     capture_output=True, timeout=600)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            report = json.loads(process.stdout)
            self.assertEqual(report["status"], "ok")
            self.assertGreater(report["steps"], 0, "repeated prompt produced no draft")
            self.assertEqual(
                report["accepted"] + report["rejected"], report["drafts"],
                "draft accounting does not add up")


if __name__ == "__main__":
    unittest.main()
