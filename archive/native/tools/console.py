#!/usr/bin/env python3
"""Run an explicitly selected project payload through an existing ELF loader.

The transport does not scan, install services, retry or reboot. The selected ELF
executes once and may create its documented fixture files. Local results preserve
incomplete/failed runs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import struct
import time

BEGIN = b"STRATA_NATIVE_JSON_BEGIN"
END = b"STRATA_NATIVE_JSON_END"


def run_elf(host, port, elf, timeout=15, max_output=131072, max_payload=16 << 20):
    data = elf.read_bytes()
    if len(data) < 64 or data[:7] != b"\x7fELF\x02\x01\x01" or struct.unpack_from("<H", data, 18)[0] != 62:
        raise ValueError("expected x86-64 ELF64 little-endian payload")
    if not 0 < max_payload <= 64 << 20:
        raise ValueError("payload admission must be in (0,64 MiB]")
    if len(data) > max_payload:
        raise ValueError("payload exceeds configured transport limit")
    started = time.monotonic()
    output = bytearray()
    metadata = {"host": host, "port": port, "elf_sha256": hashlib.sha256(data).hexdigest(),
                "elf_bytes": len(data), "payload_sent": False, "status": "error"}
    try:
        with socket.create_connection((host, port), timeout=min(timeout, 5)) as sock:
            sock.settimeout(timeout)
            sock.sendall(data)
            metadata["payload_sent"] = True
            sock.shutdown(socket.SHUT_WR)
            while END not in output:
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("payload result deadline exceeded; remote termination is not implied")
                sock.settimeout(remaining)
                block = sock.recv(min(8192, max_output + 1 - len(output)))
                if not block:
                    break
                output.extend(block)
                if len(output) > max_output:
                    raise ValueError("payload output limit exceeded")
        start = output.find(BEGIN)
        end = output.find(END, max(start, 0))
        if start < 0 or end < 0:
            raise ValueError("no complete project JSON result received")
        result = json.loads(output[start + len(BEGIN):end].strip())
        if not isinstance(result, dict) or not str(result.get("schema", "")).startswith("strata-native-"):
            raise ValueError("unexpected project result schema")
        metadata["result"] = result
        if result.get("status") != "ok":
            raise ValueError("payload reported failure")
        metadata["status"] = "ok"
    except (OSError, ValueError) as error:
        metadata["error"] = str(error)
    metadata["elapsed_seconds"] = time.monotonic() - started
    return metadata, bytes(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=9021)
    parser.add_argument("--elf", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=15)
    parser.add_argument("--output", type=Path, required=True, help="new local evidence directory")
    parser.add_argument("--summary", action="store_true", help="print metadata; keep full result in evidence")
    parser.add_argument("--max-payload-mib", type=int, choices=[16, 32, 64], default=16,
                        help="explicit payload admission for large embedded title installers; default 16 MiB")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 0 < args.timeout <= 60:
        parser.error("port must be 1..65535 and timeout in (0,60]")
    payload = args.elf.read_bytes()
    args.output.mkdir(parents=True, exist_ok=False)
    retained = args.output / "payload.elf"
    retained.write_bytes(payload)
    result, output = run_elf(args.host, args.port, retained, args.timeout, max_payload=args.max_payload_mib << 20)
    result["source_elf"] = str(args.elf)
    result["retained_elf"] = "payload.elf"
    (args.output / "stdout.bin").write_bytes(output)
    (args.output / "stdout.txt").write_text(output.decode("utf-8", errors="replace"))
    (args.output / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    display = {k: v for k, v in result.items() if k != "result"} if args.summary else result
    print(json.dumps(display, indent=2))
    raise SystemExit(0 if result["status"] == "ok" else 2)


if __name__ == "__main__":
    main()
