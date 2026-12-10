#!/usr/bin/env python3
"""End-to-end generation accounting on the tiny complete qwen4exp fixture.

Checks the three defects from the second completion audit: an accepted draft
prefix that is committed but not reported, a replayed prefix that hides an
evaluated position, and drafting that ignores the remaining context.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_session  # noqa: E402

BINARY = Path(sys.argv.pop(1)).resolve()


class EngineAccounting(unittest.TestCase):
    def test_accounting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.gguf"
            test_session.build(path)
            process = subprocess.run([str(BINARY), str(path)], text=True,
                                     capture_output=True, timeout=900)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            report = json.loads(process.stdout)
            self.assertEqual(report["status"], "ok", report)
            self.assertGreaterEqual(report["full_accept"], 1)
            self.assertGreaterEqual(report["partial"], 1)
            self.assertGreaterEqual(report["forced_reject"], 1)
            self.assertGreaterEqual(report["boundary"], 1)
            self.assertGreaterEqual(report.get("profiled", 0), 1, report)
            self.assertGreaterEqual(report["context"], 16)


if __name__ == "__main__":
    unittest.main()
