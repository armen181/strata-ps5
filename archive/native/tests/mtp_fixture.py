#!/usr/bin/env python3
"""A synthetic `tools/mtp_fetch.py` output for the tiny MTP pack test.

Writes one raw F32 file per checkpoint tensor plus `mtp-manifest.json`, in the
checkpoint's own dtype/shape order, at the tiny fixture's dimensions (hidden 16,
4 streams, 8 experts, 640 feed-forward, 24 heads of 256). `pack_mtp_native.pack`
then turns that directory into the native GGUF the drafter reads, so the test
covers the real packer rather than a hand-written file.

It is not a numerical reference: weights are small constants chosen so the whole
graph runs in a few milliseconds.
"""
import hashlib
import json
import math
import struct

import test_session as trunk

HIDDEN = trunk.HIDDEN
STREAMS = trunk.STREAMS
RANK = trunk.HC_RANK
FF = trunk.FF
EXPERTS = trunk.EXPERTS
HEADS = 24
HEAD_DIM = 256
HC = HIDDEN * STREAMS

# The trunk geometry this pack is written against, in the packer's own terms.
GEOMETRY = dict(hidden=HIDDEN, streams=STREAMS, rank=RANK, heads=HEADS, kv_heads=2,
                head_dim=HEAD_DIM, intermediate=FF, experts=EXPERTS, top_k=2)


def _shapes():
    """name -> (checkpoint shape, constant value). Norms are stored RAW: the
    loader adds the GemmaRMSNorm +1, so 0.0 becomes a unit scale."""
    shapes = {
        "mtp.fc_embedding.weight": ((HIDDEN, HIDDEN), 0.02),
        "mtp.fc_hidden.weight": ((HIDDEN, HIDDEN), 0.02),
        "mtp.pre_fc_norm_embedding.weight": ((HIDDEN,), 0.0),
        "mtp.pre_fc_norm_hidden.weight": ((HC,), 0.0),
        "mtp.layers.0.self_attn.q_norm.weight": ((HEAD_DIM,), 0.0),
        "mtp.layers.0.self_attn.k_norm.weight": ((HEAD_DIM,), 0.0),
        "mtp.layers.0.self_attn.q_proj.weight": ((2 * HEADS * HEAD_DIM, HIDDEN), 0.01),
        "mtp.layers.0.self_attn.k_proj.weight": ((2 * HEAD_DIM, HIDDEN), 0.01),
        "mtp.layers.0.self_attn.v_proj.weight": ((2 * HEAD_DIM, HIDDEN), 0.01),
        "mtp.layers.0.self_attn.o_proj.weight": ((HIDDEN, HEADS * HEAD_DIM), 0.01),
        # Router, shared expert, and the sigmoid gate on the shared output.
        "mtp.layers.0.mlp.gate.weight": ((EXPERTS, HIDDEN), 0.01),
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight": ((FF, HIDDEN), 0.01),
        "mtp.layers.0.mlp.shared_expert.up_proj.weight": ((FF, HIDDEN), 0.01),
        "mtp.layers.0.mlp.shared_expert.down_proj.weight": ((HIDDEN, FF), 0.01),
        "mtp.layers.0.mlp.shared_expert_gate.weight": ((1, HIDDEN), 0.0),
        # The routed experts keep the checkpoint's fused layout: [experts][2*ff]
        # [hidden], with gate rows first inside each expert.
        "mtp.layers.0.mlp.experts.gate_up_proj": ((EXPERTS, 2 * FF, HIDDEN), 0.01),
        "mtp.layers.0.mlp.experts.down_proj": ((EXPERTS, HIDDEN, FF), 0.01),
    }
    for prefix in ("mtp.layers.0.attn_hyper_connection.",
                   "mtp.layers.0.mlp_hyper_connection.",
                   "mtp.hyper_connection_mixer."):
        shapes[prefix + "hc_norm.weight"] = ((HC,), 0.0)
        shapes[prefix + "input_mix_weight_down.weight"] = ((RANK, HC), 0.02)
        shapes[prefix + "input_mix_weight_up.weight"] = ((HC, RANK), 0.02)
        if prefix != "mtp.hyper_connection_mixer.":
            shapes[prefix + "block_inject_weight.weight"] = ((STREAMS, HC), 0.0)
    return shapes


def write_fetch(directory, weight_scale=1.0):
    """`weight_scale` 0 writes an all-zero draft layer: it still runs, but its
    predictions are meaningless, which is how the test exercises a drafter that
    is rejected rather than accepted."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, (name, (shape, value)) in enumerate(sorted(_shapes().items())):
        count = 1
        for n in shape:
            count *= n
        if callable(value):
            data = [value(i) * weight_scale for i in range(count)]
        else:
            data = [value * weight_scale] * count
        filename = f"tensor-{index:03d}.f32"
        raw = struct.pack("<" + "f" * count, *data)
        (directory / filename).write_bytes(raw)
        manifest.append({"name": name, "dtype": "F32", "shape": list(shape),
                         "file": filename, "sha256": hashlib.sha256(raw).hexdigest()})
    (directory / "mtp-manifest.json").write_text(json.dumps(manifest, indent=1))
    return directory
