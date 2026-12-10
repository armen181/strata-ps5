#!/usr/bin/env python3
"""Launch the fixed staged bring-up title and collect its bounded outbound report.

This does not deploy, register, stop another title or retry a launch.
"""
import argparse
import concurrent.futures
import json
from pathlib import Path
import shutil
import socket
import threading
import time
from console import run_elf
from setup_title_tools import digest


def run(args):
    manifest = json.loads((args.title_build / "build.json").read_text())
    deploy = json.loads((args.launcher.parent / "build.json").read_text())
    if (deploy["title_build_sha256"] != digest(args.title_build / "build.json") or
            digest(args.launcher) != deploy["launcher"]["sha256"]):
        raise ValueError("launcher and title build receipt do not match")
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.launcher, args.output / "launch.elf")
    shutil.copyfile(args.title_build / "build.json", args.output / "title-build.json")
    stop = threading.Event()
    report = {"schema": "strata-native-title-run-v1", "title_id": manifest["title_id"],
              "build_id": manifest["build_id"], "status": "error", "title_execution_confirmed": False,
              "shutdown_confirmed": False, "inference_available": False}
    deadline = time.monotonic() + args.timeout
    with socket.socket() as listener:
        # Listen only on the exact workstation address compiled into this title.
        listener.bind((manifest["callback_ip"], manifest["callback_port"]))
        listener.listen(2)
        listener.settimeout(0.5)

        def receive():
            while not stop.is_set() and time.monotonic() < deadline:
                try:
                    connection, peer = listener.accept()
                except socket.timeout:
                    continue
                with connection:
                    if peer[0] != args.host:
                        continue
                    raw = bytearray()
                    while b"\n" not in raw:
                        connection.settimeout(max(0.01, deadline - time.monotonic()))
                        block = connection.recv(min(1024, 4097 - len(raw)))
                        if not block:
                            break
                        raw.extend(block)
                        if len(raw) > 4096:
                            raise ValueError("title callback exceeds limit")
                    (args.output / "title-report.bin").write_bytes(raw)
                    data = json.loads(raw)
                    if (data.get("schema") != "strata-native-title-admission-v1" or
                            data.get("title_id") != manifest["title_id"] or
                            data.get("build_id") != manifest["build_id"] or
                            data.get("execution_context") != "native-title"):
                        raise ValueError("title callback identity mismatch")
                    return data
            raise TimeoutError("no title callback; title execution and shutdown are unconfirmed")

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(receive)
            launch, raw = run_elf(args.host, args.port, args.output / "launch.elf", timeout=min(args.timeout, 15))
            (args.output / "launch-stdout.bin").write_bytes(raw)
            (args.output / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
            report["launch_result"] = launch.get("result")
            if launch["status"] != "ok":
                stop.set()
            try:
                data = future.result(timeout=max(1, deadline - time.monotonic() + 1))
                report["title_report"] = data
                report["title_execution_confirmed"] = True
                if data.get("status") == "memory_component_passed":
                    report["status"] = "ok"
                    if manifest.get("gpu_check") and data.get("gpu_check", {}).get("status") != "ok":
                        report["status"] = "error"
                        report["error"] = "native title ran but GPU component checks did not pass"
                else:
                    report["error"] = "native title ran but memory admission failed"
            except (OSError, ValueError, TimeoutError) as error:
                report["error"] = str(error)
                if launch["status"] != "ok":
                    report["error"] = "launch request failed; " + report["error"]
            finally:
                stop.set()
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "ok" else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=9021)
    parser.add_argument("--title-build", required=True, type=Path)
    parser.add_argument("--launcher", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.timeout <= 60:
        parser.error("port must be in 1..65535 and timeout in 1..60 seconds")
    raise SystemExit(run(args))
