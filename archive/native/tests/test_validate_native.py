#!/usr/bin/env python3
"""The console validation tool, run against the HTTP stub.

It must pass the sections the stub can satisfy and report `not_applicable`
(never a false pass) for the features the stub does not provide.
"""
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

BINARY = Path(sys.argv.pop(1)).resolve()
ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "validate_native.py"


def wait_health(base):
    for _ in range(100):
        try:
            with urllib.request.urlopen(base + "/health", timeout=1) as response:
                return json.loads(response.read())
        except Exception:
            time.sleep(0.05)
    raise AssertionError("stub server did not answer /health")


def run(mtp):
    args = [str(BINARY)] + (["--mtp"] if mtp else [])
    server = subprocess.Popen(args, stdout=subprocess.PIPE, text=True)
    try:
        report = json.loads(server.stdout.readline())
        base = f"http://127.0.0.1:{report['port']}"
        wait_health(base)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "receipt"
            process = subprocess.run(
                [sys.executable, str(TOOL), "--base-url", base, "--out", str(out),
                 "--skip-qualification"], text=True, capture_output=True, timeout=180)
            summary = json.loads((out / "summary.json").read_text())
            return process.returncode, summary
    finally:
        server.terminate()
        server.wait(timeout=5)


def main():
    # Without a pack the MTP section must be not_applicable, not a pass.
    code, summary = run(False)
    assert code == 0, summary
    sections = summary["sections"]
    assert sections["health"] == "pass", sections
    assert sections["greedy"] == "pass", sections
    assert sections["streaming"] == "pass", sections
    assert sections["mtp"] == "not_applicable", sections
    assert sections["prefix_cache"] == "not_applicable", sections
    assert sections["route_trace"] == "not_applicable", sections
    assert summary["status"] == "pass", summary

    # With a pack the stub answers the MTP requests, so the section must run and
    # pass on identical IDs plus a non-zero draft count.
    code, summary = run(True)
    assert code == 0, summary
    assert summary["sections"]["mtp"] == "pass", summary["sections"]
    checks = {c["check"]: c for c in summary["checks"]}
    assert checks["mtp-ids-identical"]["status"] == "pass", checks
    assert checks["mtp-proposals"]["status"] == "pass", checks
    print(json.dumps({"status": "ok", "sections": summary["sections"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
