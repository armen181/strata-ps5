"""ps5-native/tools/pack_mtp_native.py - the MTP draft layer as a native pack.

The linux engine reads the MTP block from `tools/mtp_rt.py` output, which is a
CUDA-specific layout (one blob per expert in the CPU expert kernel's order). The
native PS5 engine has its own kernels, so it reads the same checkpoint tensors
in a plain GGUF instead:

    python ps5-native/tools/pack_mtp_native.py --src DIR --out mtp-native.gguf

`--src` is the directory `tools/mtp_fetch.py fetch` wrote: raw tensor files plus
`mtp-manifest.json` (dtype, shape, sha256). Nothing here downloads anything.
The two steps, in order:

    python tools/mtp_fetch.py fetch --out mtp-bf16
    python ps5-native/tools/pack_mtp_native.py --src mtp-bf16 --out mtp-native.gguf

Layout choices, and why:

  * names are the checkpoint's own (`mtp.*`), so the loader can be checked
    against the checkpoint rather than against a private naming scheme;
  * rows are GGUF rows: dim 0 is the input axis, so a projection is
    [in_features, out_features] and the expert tensors are
    [in, out, experts]. The checkpoint stores them transposed; this tool
    reverses the shape and keeps the row-major bytes, which is the same thing;
  * the dense projections are Q8_0 and the hyper-connection matrices and router
    BF16, as the linux engine's runtime files are, so the trunk's quantized-row
    kernels read them unchanged;
  * the 1-D norm tensors stay F32 and RAW: the native loader adds the
    GemmaRMSNorm +1 itself, because the checkpoint stores w rather than 1+w.
    `mlp.shared_expert_gate.weight` is a projection, not a norm, and is written
    as stored;
  * the routed experts go to Q2_0, the same format as the main model's routed
    experts, so the native expert kernels and the streamed reader serve them
    unchanged. `gate_up_proj` keeps the checkpoint's fused layout; the loader
    addresses gate and up halves through `ExpertSpan::stride`;
  * the indexer's three tensors are not written: the native attention is dense
    over the cells the layer has seen, so they would never be read;
  * `--dense f32 --experts f32` exists only for the test's tiny geometry, whose
    inner widths are not whole Q8_0/Q2_0 blocks.

This file does not run a model. Every shape is checked against the manifest and
against the trunk geometry passed on the command line, and the tensor list is
printed so an install can be compared with another.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

GGUF_MAGIC = 0x46554747
ALIGNMENT = 32
TYPE_IDS = {"F32": 0, "F16": 1, "Q8_0": 8, "BF16": 30, "Q2_0": 42}
META_IDS = {"u8": 0, "i8": 1, "u16": 2, "i16": 3, "u32": 4, "i32": 5, "f32": 6,
            "bool": 7, "string": 8, "array": 9, "u64": 10, "i64": 11, "f64": 12}
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4}

# The trunk geometry the draft layer is defined against. These are the model's
# own values; a pack written for another geometry is refused by the loader, and
# this tool refuses to write one against a different trunk.
TRUNK = dict(hidden=2560, streams=4, rank=320, heads=24, kv_heads=2, head_dim=256,
             intermediate=640, experts=512, top_k=10)

# Big 2-D projections: Q8_0, like the linux engine's runtime files.
Q8 = {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight",
      "mtp.layers.0.self_attn.q_proj.weight", "mtp.layers.0.self_attn.k_proj.weight",
      "mtp.layers.0.self_attn.v_proj.weight", "mtp.layers.0.self_attn.o_proj.weight",
      "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
      "mtp.layers.0.mlp.shared_expert.up_proj.weight",
      "mtp.layers.0.mlp.shared_expert.down_proj.weight"}
# 1-D weights: F32, stored as the checkpoint has them (the loader applies +1 to
# the norms; shared_expert_gate is a projection and must not be adjusted).
F32 = {"mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight",
       "mtp.layers.0.self_attn.q_norm.weight", "mtp.layers.0.self_attn.k_norm.weight",
       "mtp.layers.0.mlp.shared_expert_gate.weight"}
EXPERTS = ("mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj")
# The router is BF16 in the linux runtime files. It is read by the dense
# row kernels, so it does not need to be quantized to fit.
ROUTER = {"mtp.layers.0.mlp.gate.weight"}
# The hyper-connection tensors keep the checkpoint's names; the loader reads
# them by prefix, so they are enumerated here for the completeness check.
HC_PREFIXES = ("mtp.layers.0.attn_hyper_connection.",
               "mtp.layers.0.mlp_hyper_connection.",
               "mtp.hyper_connection_mixer.")
HC_SUFFIXES = ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")
HC_INJECT_SUFFIX = "block_inject_weight.weight"
# The only tensors a complete fetch may carry and this pack may drop: the MTP
# attention is dense over the cells it has seen, so the indexer is never read.
SKIP = frozenset({
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
})


def expected_names():
    """Every tensor the native loader reads. The packer refuses a fetch that
    lacks any of them and refuses a fetch that carries anything else outside
    SKIP, so an incomplete or renamed fetch fails here and not at title start."""
    names = set(Q8) | set(F32) | set(EXPERTS) | set(ROUTER)
    for prefix in HC_PREFIXES:
        names |= {prefix + suffix for suffix in HC_SUFFIXES}
        if prefix != "mtp.hyper_connection_mixer.":
            names.add(prefix + HC_INJECT_SUFFIX)
    return frozenset(names)


EXPECTED = expected_names()


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref: 32-value blocks, fp16 d = amax / 127."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    d = np.abs(b).max(axis=1) / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    q = np.rint(b * inv[:, None]).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def q2_0(x: np.ndarray) -> bytes:
    """Q2_0: 64-value blocks, fp16 scale, 16 bytes of 2-bit codes (code - 1)."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 64)
    amax = np.abs(b).max(axis=1, keepdims=True)
    best_err = np.full((b.shape[0], 1), np.inf, dtype=np.float32)
    best_d = np.zeros_like(amax)
    # Candidate scales span amax/2 (the +2 level reaches the max) to amax (the
    # ggml reference); 17 steps, the same search tools/mtp_pack.py uses.
    for f in np.linspace(0.5, 1.0, 17, dtype=np.float32):
        d = amax * f
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        q = np.clip(np.rint(b * inv), -1, 2)
        err = ((q * d - b) ** 2).sum(axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better, d, best_d)
    d16 = best_d.astype(np.float16)
    d = d16.astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    codes = (np.clip(np.rint(b * inv), -1, 2) + 1).astype(np.uint8)
    c = codes.reshape(-1, 16, 4)
    packed = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def decode_chunk(chunk: bytes, dtype: str) -> np.ndarray:
    """One expert's raw checkpoint bytes as float32 (see load_tensor's dtypes)."""
    if dtype == "BF16":
        return (np.frombuffer(chunk, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    if dtype == "F16":
        return np.frombuffer(chunk, dtype="<f2").astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(chunk, dtype="<f4").astype(np.float32)
    raise SystemExit(f"unsupported dtype {dtype}")


def quantize_expert_tensor(src: Path, entry: dict, fn, block: int) -> bytes:
    """Quantize a [experts][rows][cols] checkpoint tensor one expert at a time.

    Each row is `cols` wide and `cols` is always a whole number of blocks, so
    quantizing per expert produces exactly the bytes a whole-tensor pass would
    (a block never crosses a row or an expert). It keeps peak memory at one
    expert instead of the whole 3 GB tensor."""
    dtype, shape = entry["dtype"], tuple(int(n) for n in entry["shape"])
    if len(shape) != 3 or shape[-1] % block:
        raise SystemExit(f"{entry['name']}: unexpected expert shape {shape}")
    experts, rows, cols = shape
    width = DTYPE_BYTES[dtype]
    per_expert = rows * cols * width
    size = (src / entry["file"]).stat().st_size
    if size != experts * per_expert:
        raise SystemExit(f"{entry['name']}: {size} bytes, expected {experts * per_expert}")
    with open(src / entry["file"], "rb") as handle:
        parts = []
        for expert in range(experts):
            chunk = handle.read(per_expert)
            if len(chunk) != per_expert:
                raise SystemExit(f"{entry['name']}: expert {expert} is short")
            parts.append(fn(decode_chunk(chunk, dtype).reshape(rows, cols)))
        return b"".join(parts)


def load_tensor(src: Path, entry: dict) -> np.ndarray:
    """One checkpoint tensor as float32, in HF (row-major) order."""
    dtype = entry["dtype"]
    if dtype not in DTYPE_BYTES:
        raise SystemExit(f"{entry['name']}: unsupported dtype {dtype}")
    raw = np.fromfile(src / entry["file"], dtype="<u2" if DTYPE_BYTES[dtype] == 2 else "<f4")
    shape = tuple(int(n) for n in entry["shape"])
    if raw.size != int(np.prod(shape)):
        raise SystemExit(f"{entry['name']}: {raw.size} values, expected {shape}")
    if dtype == "BF16":
        raw = (raw.astype(np.uint32) << 16).view(np.float32)
    elif dtype == "F16":
        raw = raw.astype(np.float16).astype(np.float32)
    return raw.astype(np.float32).reshape(shape)


class Writer:
    def __init__(self) -> None:
        self.meta: list[tuple[str, object]] = []
        self.tensors: list[tuple[str, list[int], str, bytes]] = []

    def add(self, key: str, value) -> None:
        self.meta.append((key, value))

    def tensor(self, name: str, hf: np.ndarray, kind: str) -> None:
        """`hf` is the checkpoint's row-major array; GGUF reverses the shape."""
        shape = [int(n) for n in hf.shape][::-1]
        # A leading 1 in the checkpoint (e.g. shared_expert_gate, [1][hidden])
        # becomes a trailing 1 in GGUF order and is dropped: the loader reads the
        # constant as one flat row.
        while len(shape) > 1 and shape[-1] == 1:
            shape.pop()
        if kind == "F32":
            data = np.ascontiguousarray(hf, dtype="<f4").tobytes()
        elif kind == "BF16":
            bits = (np.ascontiguousarray(hf, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
            data = bits.tobytes()
        elif kind == "Q8_0":
            if hf.shape[-1] % 32:
                raise SystemExit(f"{name}: last axis {hf.shape[-1]} is not a multiple of 32")
            data = q8_0(hf.reshape(-1, hf.shape[-1]))
        elif kind == "Q2_0":
            if hf.shape[-1] % 64:
                raise SystemExit(f"{name}: last axis {hf.shape[-1]} is not a multiple of 64")
            data = q2_0(hf.reshape(-1, hf.shape[-1]))
        else:
            raise SystemExit(f"{name}: unknown kind {kind}")
        self.tensors.append((name, shape, kind, data))

    def tensor_raw(self, name: str, gguf_shape, kind: str, data: bytes) -> None:
        """A tensor whose quantized bytes were already produced (expert tensors
        are quantized one expert at a time to bound memory)."""
        self.tensors.append((name, [int(n) for n in gguf_shape], kind, bytes(data)))

    def write(self, path: Path) -> None:
        body = bytearray()
        body += struct.pack("<IIQQ", GGUF_MAGIC, 3, len(self.tensors), len(self.meta))
        for key, value in self.meta:
            body += _kv(key, value)
        offset = 0
        directory = bytearray()
        for name, shape, kind, data in self.tensors:
            directory += _string(name)
            directory += struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
            directory += struct.pack("<IQ", TYPE_IDS[kind], offset)
            offset += len(data)
            offset = (offset + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        body += directory
        body += b"\0" * ((-len(body)) % ALIGNMENT)
        for _, _, _, data in self.tensors:
            body += data
            body += b"\0" * ((-len(data)) % ALIGNMENT)
        path.write_bytes(bytes(body))


def _string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv(key: str, value) -> bytes:
    out = _string(key)
    if isinstance(value, str):
        return out + struct.pack("<I", META_IDS["string"]) + _string(value)
    if isinstance(value, bool):
        return out + struct.pack("<I", META_IDS["bool"]) + struct.pack("<?", value)
    if isinstance(value, int):
        return out + struct.pack("<I", META_IDS["i64"]) + struct.pack("<q", value)
    if isinstance(value, float):
        return out + struct.pack("<I", META_IDS["f64"]) + struct.pack("<d", value)
    raise TypeError(f"{key}: unsupported metadata type {type(value)}")


def pack(src, out, geometry=None, dense="q8_0", experts="q2_0"):
    """Write the draft layer from a `tools/mtp_fetch.py fetch` directory.

    `geometry` defaults to the model's own (TRUNK); a smaller geometry exists so
    the test can build a pack the tiny trunk fixture can load. `dense` and
    `experts` select storage: q8_0/q2_0 for a real pack, f32 where a dimension is
    not a whole quantized block (only the test's tiny geometry).
    """
    g = dict(TRUNK if geometry is None else geometry)
    src, out = Path(src), Path(out)
    manifest = json.loads((src / "mtp-manifest.json").read_text())
    by_name = {entry["name"]: entry for entry in manifest}
    missing = sorted(name for name in EXPECTED if name not in by_name)
    if missing:
        raise SystemExit("the fetch is incomplete; missing: " + ", ".join(missing))
    unknown = sorted(name for name in by_name if name not in EXPECTED and name not in SKIP)
    if unknown:
        raise SystemExit("the fetch carries tensors the drafter does not read and that are not on "
                         "the indexer skip list: " + ", ".join(unknown))

    hidden, streams, rank = g["hidden"], g["streams"], g["rank"]
    heads, kv_heads, head_dim = g["heads"], g["kv_heads"], g["head_dim"]
    intermediate, experts_count = g["intermediate"], g["experts"]

    writer = Writer()
    writer.add("general.architecture", "qwen4exp-mtp")
    writer.add("strata.mtp.trunk.hidden", hidden)
    writer.add("strata.mtp.trunk.streams", streams)
    writer.add("strata.mtp.trunk.rank", rank)
    writer.add("strata.mtp.expert_format", experts)
    # The provenance of the pack: a hash of the fetched tensors' own SHA-256
    # values, the same convention tools/mtp_pack.py uses. The title publishes it
    # so a receipt names the exact checkpoint tensors behind a pack. An empty
    # value means the fetch manifest carried no hashes.
    hashes = {entry["name"]: entry.get("sha256", "") for entry in manifest}
    if all(hashes.get(name) for name in EXPECTED):
        source_sha256 = hashlib.sha256(
            json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    else:
        source_sha256 = ""
    writer.add("strata.mtp.source_sha256", source_sha256)
    # Checkpoint shape order (experts first); the writer reverses it for GGUF.
    expected = {
        "mtp.fc_embedding.weight": (hidden, hidden),
        "mtp.fc_hidden.weight": (hidden, hidden),
        "mtp.layers.0.self_attn.q_proj.weight": (2 * heads * head_dim, hidden),
        "mtp.layers.0.self_attn.k_proj.weight": (kv_heads * head_dim, hidden),
        "mtp.layers.0.self_attn.v_proj.weight": (kv_heads * head_dim, hidden),
        "mtp.layers.0.self_attn.o_proj.weight": (hidden, heads * head_dim),
        "mtp.layers.0.mlp.gate.weight": (experts_count, hidden),
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight": (intermediate, hidden),
        "mtp.layers.0.mlp.shared_expert.up_proj.weight": (intermediate, hidden),
        "mtp.layers.0.mlp.shared_expert.down_proj.weight": (hidden, intermediate),
        "mtp.layers.0.mlp.experts.gate_up_proj": (experts_count, 2 * intermediate, hidden),
        "mtp.layers.0.mlp.experts.down_proj": (experts_count, hidden, intermediate),
        # [1][hidden] in the checkpoint; flat in the pack.
        "mtp.layers.0.mlp.shared_expert_gate.weight": (1, hidden),
        # 1-D norms, stored raw (the loader adds the GemmaRMSNorm +1).
        "mtp.pre_fc_norm_embedding.weight": (hidden,),
        "mtp.pre_fc_norm_hidden.weight": (streams * hidden,),
        "mtp.layers.0.self_attn.q_norm.weight": (head_dim,),
        "mtp.layers.0.self_attn.k_norm.weight": (head_dim,),
    }
    hc = streams * hidden
    for prefix in HC_PREFIXES:
        expected[prefix + "hc_norm.weight"] = (hc,)
        expected[prefix + "input_mix_weight_down.weight"] = (rank, hc)
        expected[prefix + "input_mix_weight_up.weight"] = (hc, rank)
        if prefix != "mtp.hyper_connection_mixer.":
            expected[prefix + "block_inject_weight.weight"] = (streams, hc)
    receipt = []
    for name in sorted(by_name):
        entry = by_name[name]
        if name.startswith(("mtp.layers.0.attn_hyper_connection.", "mtp.layers.0.mlp_hyper_connection.",
                            "mtp.hyper_connection_mixer.")):
            kind = "F32" if name.endswith("hc_norm.weight") else ("BF16" if dense != "f32" else "F32")
        elif name in EXPERTS:
            kind = "F32" if experts == "f32" else "Q2_0"
        elif name in ROUTER:
            kind = "F32" if dense == "f32" else "BF16"
        elif name in F32:
            kind = "F32"
        elif name in Q8:
            kind = "F32" if dense == "f32" else "Q8_0"
        elif name in SKIP:
            continue          # the indexer tensors: dense attention does not read them
        else:                 # unreachable: the completeness check rejects it above
            raise SystemExit("internal: unclassified tensor " + name)
        if name in EXPERTS:
            shape = tuple(int(n) for n in entry["shape"])
            if name in expected and shape != expected[name]:
                raise SystemExit(f"{name}: checkpoint shape {shape}, the draft layer needs {expected[name]}")
            block = 64 if kind == "Q2_0" else 1
            emit = q2_0 if kind == "Q2_0" else (
                (lambda x: np.ascontiguousarray(x, dtype="<f4").tobytes()) if kind == "F32"
                else (lambda x: (np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) >> 16)
                      .astype(np.uint16).tobytes()))
            data = quantize_expert_tensor(src, entry, emit, block)
            writer.tensor_raw(name, [shape[2], shape[1], shape[0]], kind, data)
            values = shape[0] * shape[1] * shape[2]
        else:
            array = load_tensor(src, entry)
            if name in expected and tuple(array.shape) != expected[name]:
                raise SystemExit(f"{name}: checkpoint shape {array.shape}, the draft layer needs {expected[name]}")
            writer.tensor(name, array, kind)
            values = int(array.size)
        receipt.append({"tensor": name, "format": kind, "values": values,
                        "bytes": len(writer.tensors[-1][3])})
    if len(receipt) != len(EXPECTED):
        raise SystemExit(f"packed {len(receipt)} tensors, expected {len(EXPECTED)}")
    writer.write(out)
    return {"schema": "strata-native-mtp-pack-v1", "output": str(out),
            "bytes": out.stat().st_size, "tensor_bytes": sum(r["bytes"] for r in receipt),
            "dense_format": dense, "expert_format": experts,
            "source_sha256": source_sha256, "tensors": receipt}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="directory written by tools/mtp_fetch.py fetch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dense", choices=["q8_0", "f32"], default="q8_0",
                    help="dense projection storage; f32 is for the tiny test fixture")
    ap.add_argument("--experts", choices=["q2_0", "f32"], default="q2_0",
                    help="routed-expert storage; f32 is for the tiny test fixture")
    ap.add_argument("--json", action="store_true", help="print a one-line receipt")
    args = ap.parse_args()
    receipt = pack(Path(args.src), Path(args.out), None, args.dense, args.experts)
    if args.json:
        print(json.dumps(receipt))
    else:
        print(f"wrote {receipt['output']}: {receipt['bytes'] / 1e6:.1f} MB, "
              f"{len(receipt['tensors'])} tensors")
        for row in receipt["tensors"]:
            print(f"  {row['tensor']:58s} {row['format']:5s} {row['bytes'] / 1e6:8.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
