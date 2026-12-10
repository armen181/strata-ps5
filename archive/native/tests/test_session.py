#!/usr/bin/env python3
"""A tiny complete qwen4exp GGUF for the session smoke test.

The geometry is small but every tensor the trunk reads is present: embeddings,
four layers (three GDN, one QSA), PLE on layer 0, HC on every mixer, the routed
and shared MoE experts, the final HC mixer and the output head. It proves the
session runs the whole ordering; it is not a numerical reference for the model.
"""
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BINARY = None


def set_binary():
    global BINARY
    BINARY = Path(sys.argv.pop(1)).resolve()
HIDDEN = 16
STREAMS = 4
EXPERTS = 8
EXPERTS_USED = 2
FF = 640
HC_DIM = HIDDEN * STREAMS
HC_RANK = 8


def byte_tokens():
    """GPT-2 byte-to-unicode symbols so the fixture has a usable BPE base."""
    values = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
             list(range(ord("®"), ord("ÿ") + 1))
    symbols = values[:]
    extra = 0
    for byte in range(256):
        if byte not in values:
            values.append(byte)
            symbols.append(256 + extra)
            extra += 1
    return [chr(value) for value in symbols]


BYTE_TOKENS = byte_tokens()
TOKENS = BYTE_TOKENS + [f"t{i}" for i in range(8)]
MERGES = [f"t {i}" for i in range(8)]
VOCAB = len(TOKENS)


def string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def values(count, scale=0.01, offset=0.0):
    return [offset + scale * math.sin(i * 0.37) for i in range(count)]


def tensor(name, shape, data):
    return (name, shape, 0, struct.pack("<" + "f" * len(data), *data))


def constant(name, shape, value):
    count = 1
    for n in shape:
        count *= n
    return tensor(name, shape, [value] * count)


def build(path):
    metadata = {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 4,
        "qwen4exp.embedding_length": HIDDEN,
        "qwen4exp.expert_feed_forward_length": FF,
        "qwen4exp.expert_shared_feed_forward_length": FF,
        "qwen4exp.expert_count": EXPERTS,
        "qwen4exp.expert_used_count": EXPERTS_USED,
        "qwen4exp.attention.head_count": 24,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.attention.value_length": 256,
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.ssm.state_size": 128,
        "qwen4exp.ssm.group_count": 16,
        "qwen4exp.ssm.time_step_rank": 48,
        "qwen4exp.ssm.inner_size": 6144,
        "qwen4exp.full_attention_interval": 4,
        "qwen4exp.rope.dimension_count": 64,
        "qwen4exp.rope.freq_base": 10000.0,
        "qwen4exp.hyper_connection.count": STREAMS,
        "qwen4exp.hyper_connection.low_rank": HC_RANK,
        "qwen4exp.attention.indexer.head_count": 4,
        "qwen4exp.attention.indexer.key_length": 128,
        "qwen4exp.attention.indexer.top_k": 2048,
        "qwen4exp.attention.compress_ratios": [0, 0, 0, 4],
        "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen4exp.ple.layers": [0],
        "qwen4exp.ple.ngram_size": 3,
        "qwen4exp.ple.heads_per_ngram": 2,
        "qwen4exp.ple.conv_kernel": 4,
        "qwen4exp.ple.eos_token_id": VOCAB - 1,
        "qwen4exp.embedding_length_per_layer_input": 4,
        "qwen4exp.ple.layer_multipliers": [2**64 - 19, 0xFEDCBA9876543211, 8052911324071],
        "qwen4exp.ple.head_offsets": [0, 11, 22, 33],
        "qwen4exp.ple.head_vocab_sizes": [11, 11, 11, 11],
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen35",
        "tokenizer.ggml.tokens": TOKENS,
        "tokenizer.ggml.merges": MERGES,
        "tokenizer.ggml.eos_token_id": VOCAB - 1,
    }
    tensors = [
        tensor("token_embd.weight", (HIDDEN, VOCAB), values(HIDDEN * VOCAB, 0.05)),
        tensor("output.weight", (HIDDEN, VOCAB), values(HIDDEN * VOCAB, 0.03)),
        constant("output_hc_norm.weight", (HC_DIM,), 1.0),
        constant("output_hc_down.weight", (HC_DIM, HC_RANK), 0.02),
        constant("output_hc_up.weight", (HC_RANK, HC_DIM), 0.02),
    ]
    for layer in range(4):
        p = f"blk.{layer}."
        for family in ("hc_attn", "hc_ffn"):
            tensors += [
                constant(p + family + "_norm.weight", (HIDDEN, STREAMS), 1.0),
                constant(p + family + "_down.weight", (HC_DIM, HC_RANK), 0.02),
                constant(p + family + "_up.weight", (HC_RANK, HC_DIM), 0.02),
                constant(p + family + "_inject.weight", (HC_DIM, STREAMS), 0.0),
            ]
        tensors += [
            constant(p + "ffn_gate_inp.weight", (HIDDEN, EXPERTS), 0.01),
            constant(p + "ffn_gate_inp_shexp.weight", (HIDDEN,), 0.0),
            constant(p + "ffn_gate_shexp.weight", (HIDDEN, FF), 0.01),
            constant(p + "ffn_up_shexp.weight", (HIDDEN, FF), 0.01),
            constant(p + "ffn_down_shexp.weight", (FF, HIDDEN), 0.01),
            tensor(p + "ffn_gate_exps.weight", (HIDDEN, FF, EXPERTS), values(HIDDEN * FF * EXPERTS, 0.005)),
            tensor(p + "ffn_up_exps.weight", (HIDDEN, FF, EXPERTS), values(HIDDEN * FF * EXPERTS, 0.005)),
            tensor(p + "ffn_down_exps.weight", (FF, HIDDEN, EXPERTS), values(FF * HIDDEN * EXPERTS, 0.005)),
        ]
        if layer == 3:
            tensors += [
                constant(p + "attn_q.weight", (HIDDEN, 2 * 24 * 256), 0.01),
                constant(p + "attn_k.weight", (HIDDEN, 2 * 256), 0.01),
                constant(p + "attn_v.weight", (HIDDEN, 2 * 256), 0.01),
                constant(p + "attn_output.weight", (24 * 256, HIDDEN), 0.01),
                constant(p + "indexer.q_proj.weight", (HIDDEN, 4 * 128), 0.01),
                constant(p + "indexer.k_proj.weight", (HIDDEN, 128), 0.01),
                constant(p + "attn_q_norm.weight", (256,), 1.0),
                constant(p + "attn_k_norm.weight", (256,), 1.0),
                constant(p + "indexer.q_norm.weight", (128,), 1.0),
                constant(p + "indexer.k_norm.weight", (128,), 1.0),
            ]
        else:
            tensors += [
                constant(p + "attn_qkv.weight", (HIDDEN, 10240), 0.01),
                constant(p + "attn_gate.weight", (HIDDEN, 6144), 0.01),
                constant(p + "ssm_alpha.weight", (HIDDEN, 48), 0.01),
                constant(p + "ssm_beta.weight", (HIDDEN, 48), 0.01),
                constant(p + "ssm_out.weight", (6144, HIDDEN), 0.01),
                constant(p + "ssm_conv1d.weight", (4, 10240), 0.01),
                constant(p + "ssm_dt.bias", (48,), 0.01),
                constant(p + "ssm_a", (48,), -0.5),
                constant(p + "ssm_norm.weight", (128,), 1.0),
            ]
        if layer == 0:
            tensors += [
                constant(p + "ple_norm_key.weight", (HIDDEN, STREAMS), 1.0),
                constant(p + "ple_norm_query.weight", (HIDDEN, STREAMS), 1.0),
                constant(p + "ple_norm_conv.weight", (HIDDEN, STREAMS), 1.0),
                constant(p + "ple_conv1d.weight", (4, HC_DIM), 0.01),
                constant(p + "ple_key.weight", (HIDDEN, HC_DIM), 0.01),
                constant(p + "ple_value.weight", (HIDDEN, HIDDEN), 0.01),
                tensor("per_layer_token_embd.weight", (4, 44), values(4 * 44, 0.01)),
            ]
    header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(metadata))
    for key, value in metadata.items():
        header += string(key)
        if isinstance(value, str):
            header += struct.pack("<I", 8) + string(value)
        elif isinstance(value, list) and value and isinstance(value[0], str):
            header += struct.pack("<IIQ", 9, 8, len(value))
            for item in value:
                header += string(item)
        elif isinstance(value, list):
            header += struct.pack("<IIQ", 9, 10, len(value)) + struct.pack("<" + "Q" * len(value), *value)
        elif isinstance(value, float):
            header += struct.pack("<If", 6, value)
        else:
            header += struct.pack("<IQ", 10, value)
    payload = bytearray()
    for name, shape, dtype, data in tensors:
        payload += bytes(-len(payload) % 32)
        header += string(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape), *shape)
        header += struct.pack("<IQ", dtype, len(payload))
        payload += data
    header += bytes(-len(header) % 32)
    path.write_bytes(header + payload)


class Session(unittest.TestCase):
    def test_full_trunk(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.gguf"
            build(path)
            process = subprocess.run([str(BINARY), str(path), "73"], text=True, capture_output=True, timeout=600)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertIn("layer-major prefill:", process.stderr, "layer-major prefill case did not run")
            self.assertIn("grouped experts: logits identical", process.stderr, "grouped-experts case did not run")
            self.assertIn("cpu workers: logits identical", process.stderr, "cpu-workers case did not run")
            self.assertIn("expert prefetch: logits identical", process.stderr, "prefetch case did not run")
            report = json.loads(process.stdout)
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["vocab"], VOCAB)
            self.assertEqual(report["layers"], 4)
            self.assertGreaterEqual(report["max_abs"], 0.0)
            self.assertLessEqual(report["max_abs"], 2e-3)
            self.assertLessEqual(report["max_rel"], 1e-3)
            self.assertEqual(report["head_evals"], 1)


if __name__ == "__main__":
    set_binary()
    unittest.main()
