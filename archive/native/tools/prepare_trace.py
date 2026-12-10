#!/usr/bin/env python3
"""Create local fixtures or convert Strata routing records to storage requests.

Route conversion describes ALL unique demands in each layer batch, without a
cache simulation. It is not a capture of actual SSD misses or committed tokens.
Offsets refer to a packed experts.bin, never the original GGUF tensor offsets.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tempfile


def fnv1a64(data):
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return f"{value:016x}"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def synthetic(args):
    if not 1 <= args.mib <= 256 or not 1 <= args.batches <= 10000:
        raise ValueError("mib must be 1..256 and batches 1..10000")
    if not 1 <= args.requests_per_batch <= 256:
        raise ValueError("requests-per-batch must be 1..256")
    if not 1 <= args.piece_kib <= min(args.mib * 1024, 65536) or args.piece_kib % 4:
        raise ValueError("piece-kib must be a multiple of 4, fit the fixture and be at most 65536")
    if args.batches * args.requests_per_batch > 1000000:
        raise ValueError("maximum 1000000 requests")
    args.directory.mkdir(parents=True, exist_ok=False)
    size = args.mib << 20
    first = args.directory / "source0.bin"
    with first.open("xb") as stream:
        for index in range(size // 4096):
            block = hashlib.sha256(f"strata-native-fixture:{index}".encode()).digest() * 128
            stream.write(block)
    second = args.directory / "source1.bin"
    with first.open("rb") as source, second.open("xb") as target:
        for block in iter(lambda: source.read(1 << 20), b""):
            target.write(block)
    piece = args.piece_kib << 10
    slots = (size - piece) // 4096 + 1
    hashes = {}
    with first.open("rb") as source, (args.directory / "requests.tsv").open("x") as trace:
        trace.write("# origin=synthetic-host-fixture\n")
        trace.write("batch key offset bytes fnv1a64\n")
        for batch in range(args.batches):
            for request in range(args.requests_per_batch):
                # Stable integer mixing; each aligned range has different bytes.
                key = batch * args.requests_per_batch + request
                offset = ((key * 2654435761) % slots) * 4096
                if offset not in hashes:
                    source.seek(offset)
                    hashes[offset] = fnv1a64(source.read(piece))
                trace.write(f"{batch} synthetic:{key} {offset} {piece} {hashes[offset]}\n")
    manifest = {
        "origin": "synthetic-host-fixture",
        "inference_measurement": False,
        "source_bytes": size,
        "source_sha256": sha256_file(first),
        "trace_sha256": sha256_file(args.directory / "requests.tsv"),
        "same_host_filesystem": first.stat().st_dev == second.stat().st_dev,
        "limits": "Two replica files in one directory; does not establish dual-drive bandwidth.",
    }
    (args.directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_layout(path):
    lines = path.read_text().splitlines()
    if not lines or not lines[0].startswith("# strata native experts v"):
        raise ValueError("expected Strata native_experts.txt layout")
    count_match = re.search(r"n_expert\s+(\d+)", lines[0])
    if count_match is None or not 1 <= int(count_match[1]) <= 65536:
        raise ValueError("layout must declare n_expert")
    count = int(count_match[1])
    layers = {}
    ranges = []
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 8:
            raise ValueError("incomplete native expert layout row")
        layer, offset, size = int(fields[0]), int(fields[3]), int(fields[4])
        if layer in layers or layer < 0 or offset < 0 or not 1 <= size <= 64 << 20:
            raise ValueError("invalid or duplicate layer")
        layers[layer] = (offset, size)
        ranges.append((offset, offset + count * size))
    if not layers:
        raise ValueError("layout has no layers")
    ranges.sort()
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("overlapping packed expert layer ranges")
    return count, layers


def route_rows(routing_path, layout, max_batches):
    count, layers = layout
    batch = -1
    previous_layer = None
    seen = set()
    with routing_path.open("rb") as stream:
        while True:
            header = stream.read(8)
            if not header:
                return
            if len(header) != 8:
                raise ValueError("truncated routing record header")
            layer, width = struct.unpack("<ii", header)
            if layer not in layers or not 1 <= width <= count:
                raise ValueError("invalid routing layer or width")
            payload = stream.read(width * 8)  # int32 ids followed by float32 weights
            if len(payload) != width * 8:
                raise ValueError("truncated routing record payload")
            ids = struct.unpack_from(f"<{width}i", payload)
            if len(set(ids)) != width or any(not 0 <= expert < count for expert in ids):
                raise ValueError("invalid or duplicate routed expert")
            if layer != previous_layer:
                batch += 1
                if max_batches is not None and batch >= max_batches:
                    return
                seen.clear()
                previous_layer = layer
            base, size = layers[layer]
            for expert in ids:
                if expert not in seen:
                    seen.add(expert)
                    yield batch, f"{layer}:{expert}", base + expert * size, size


def routes(args):
    if args.max_batches is not None and args.max_batches < 1:
        raise ValueError("max-batches must be positive")
    layout = load_layout(args.native_experts)
    # Convert into a temporary sibling, so malformed input leaves no usable trace.
    if args.output.exists():
        raise ValueError("output already exists")
    descriptor, name = tempfile.mkstemp(prefix=args.output.name + ".", suffix=".part", dir=args.output.parent)
    temporary = Path(name)
    rows = total = batches = 0
    try:
        with os.fdopen(descriptor, "w") as out:
            out.write("# origin=strata-routing-all-demands-no-cache\n")
            out.write("# offsets=packed-experts.bin-replicas; not original GGUF offsets\n")
            out.write("batch key offset bytes fnv1a64\n")
            for batch, key, offset, size in route_rows(args.routing_bin, layout, args.max_batches):
                rows += 1
                if rows > 1000000:
                    raise ValueError("trace exceeds 1000000 requests; use max-batches")
                total += size
                batches = batch + 1
                out.write(f"{batch} {key} {offset} {size} -\n")
            if not rows:
                raise ValueError("routing trace contains no requests")
        # Hard-link publication refuses to replace an output created concurrently.
        os.link(temporary, args.output)
    finally:
        if temporary.exists():
            temporary.unlink()
    manifest = {
        "origin": "strata-routing-all-demands-no-cache",
        "routing_sha256": sha256_file(args.routing_bin),
        "layout_sha256": sha256_file(args.native_experts),
        "output_sha256": sha256_file(args.output),
        "requests": rows,
        "batches": batches,
        "logical_read_bytes": total,
        "cache_simulated": False,
        "payload_checksums_available": False,
        "limits": "All unique layer demands, including hits. No exact SSD-miss or output-token correspondence. "
                  "Use only packed experts.bin replicas matching this layout, not GGUF files.",
    }
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("synthetic", help="write a new local fixture directory")
    fixture.add_argument("--directory", type=Path, required=True)
    fixture.add_argument("--mib", type=int, default=8)
    fixture.add_argument("--batches", type=int, default=8)
    fixture.add_argument("--requests-per-batch", type=int, default=8)
    fixture.add_argument("--piece-kib", type=int, default=64)
    fixture.set_defaults(run=synthetic)
    convert = commands.add_parser("routes", help="convert routing.bin + native_experts.txt")
    convert.add_argument("--routing-bin", type=Path, required=True)
    convert.add_argument("--native-experts", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)
    convert.add_argument("--max-batches", type=int)
    convert.set_defaults(run=routes)
    args = parser.parse_args()
    try:
        print(json.dumps(args.run(args), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
