#!/usr/bin/env python3
"""Host check for the qualification receipt tool using the HTTP stub."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BINARY = Path(sys.argv.pop(1)).resolve()
TOOL = Path(__file__).resolve().parent.parent / "tools" / "qualify_native.py"


class Qualify(unittest.TestCase):
    def test_receipt(self):
        server = subprocess.Popen([str(BINARY)], stdout=subprocess.PIPE, text=True)
        try:
            report = json.loads(server.stdout.readline())
            self.assertEqual(report["status"], "ok")
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "receipt.json"
                result = subprocess.run([
                    sys.executable, str(TOOL),
                    "--base-url", f"http://127.0.0.1:{report['port']}",
                    "--prompt", "qualification probe",
                    "--label", "host-stub",
                    "--runs", "1",
                    "--max-tokens", "2",
                    "--expect-min-prompt-tokens", "0",
                    "--expect-route-policy", "full",
                    "--profile", "phases",
                    "--route-trace", "8",
                    "--allow-short",
                    "--output", str(output),
                ], capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                receipt = json.loads(output.read_text())
                self.assertEqual(receipt["schema"], "strata-native-qualification-v1")
                self.assertEqual(receipt["status"], "ok")
                self.assertEqual(receipt["label"], "host-stub")
                self.assertEqual(receipt["health"]["build"], "native-dev")
                run = receipt["runs"][0]
                self.assertEqual(run["token_ids"], [11, 22])
                self.assertEqual(run["completion_tokens"], 2)
                self.assertEqual(run["build"], "native-dev")
                self.assertIn("response_sha256", run)
                self.assertIn("token_ids_sha256", run)
                # R14/R17 receipt fields: the quality mode is named, the profile
                # explains the request, and an unsupported GPU timestamp is
                # reported with a reason rather than as zero shader time.
                self.assertEqual(run["route_policy"], "full")
                self.assertEqual(run["route_approximate_dropped"], 0)
                self.assertIsInstance(run["profile"], dict)
                self.assertEqual(run["profile"]["level"], "phases")
                self.assertIn("request.total", run["profile"]["intervals"])
                self.assertFalse(run["gpu_timestamps"]["supported"])
                self.assertTrue(run["gpu_timestamps"]["unavailable"])
                self.assertEqual(run["problems"], [])
        finally:
            server.terminate()
            server.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
