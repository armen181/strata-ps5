#!/usr/bin/env python3
"""Independent small GGUF fixtures for actual F32/F16/BF16 constants."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

BINARY = Path(sys.argv.pop(1)).resolve()


def string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def fixture(path, kind=0, *, nan=False, positive=False, wrong_shape=False, rank3=False, cut=False,
            hc_flat=False, hc_bad=False, shared_nan=False, moe_bad=False, gdn_projection_bad=False,
            qsa_norm_bad=False, qsa_shape_bad=False, rope_scaled=False,
            ple_range_bad=False, ple_mult_short=False, ple_norm_bad=False, ple_conv_bad=False,
            ple_table_short=False, ple_shape_bad=False, ple_multiple=False, ple_zero_vocab=False):
    metadata = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 4,
                "qwen4exp.embedding_length": 16, "qwen4exp.expert_feed_forward_length": 640,
                "qwen4exp.hyper_connection.low_rank": 8,
                "qwen4exp.expert_count": 8, "qwen4exp.expert_used_count": 2,
                "qwen4exp.attention.head_count": 24, "qwen4exp.attention.head_count_kv": 2}
    metadata['qwen4exp.rope.freq_base'] = 10000
    metadata.update({'qwen4exp.ple.layers': [0, 1] if ple_multiple else [0],
                     'qwen4exp.ple.ngram_size': 3, 'qwen4exp.ple.heads_per_ngram': 2,
                     'qwen4exp.ple.conv_kernel': 4, 'qwen4exp.ple.eos_token_id': 7,
                     'qwen4exp.embedding_length_per_layer_input': 4,
                     'qwen4exp.ple.layer_multipliers': [2**64 - 19, 0xfedcba9876543211] + ([] if ple_mult_short else [8052911324071]),
                     'qwen4exp.ple.head_offsets': [0, 11, 22, 2**63 if ple_range_bad else 33],
                     'qwen4exp.ple.head_vocab_sizes': [11, 11, 11, 0 if ple_zero_vocab else 11]})
    if rope_scaled: metadata['qwen4exp.rope.scaling.type'] = 'yarn'
    tensors = []
    for name, shape, count, value in (
        ("ssm_conv1d.weight", (4, 10240), 40960, .25),
        ("ssm_dt.bias", (47 if wrong_shape else 48,), 48, .125),
        ("ssm_a", (48,), 48, .5 if positive else -.5),
        ("ssm_norm.weight", (128,), 128, float("nan") if nan else 1.25),
    ):
        block = struct.pack("<f" if kind == 0 else "<e", value) if kind != 30 else struct.pack("<f", value)[2:]
        tensors.append(("blk.0." + name, shape, kind, block * count))
    tensors.append(("probe.dense", (256, 3, 1) if rank3 else (256, 3), 0, bytes(3072)))
    def constant(name, shape, value):
        count = 1
        for n in shape: count *= n
        block = struct.pack("<f" if kind == 0 else "<e", value) if kind != 30 else struct.pack("<f", value)[2:]
        tensors.append((name, shape, kind, block * count))
    for prefix in ("blk.0.hc_attn", "output_hc"):
        constant(prefix + "_norm.weight", (64,) if hc_flat else (8, 8) if hc_bad else (16, 4), .75)
        constant(prefix + "_down.weight", (64, 8), .125)
        constant(prefix + "_up.weight", (8, 64), -.125)
        if prefix != "output_hc": constant(prefix + "_inject.weight", (64, 4), .125)
    for name, shape in (("gate_inp", (16, 8)), ("gate_shexp", (16, 640)),
                        ("up_shexp", (16, 640)), ("down_shexp", (640, 17 if moe_bad else 16))):
        constant("blk.0.ffn_" + name + ".weight", shape, .125)
    constant("blk.0.ffn_gate_inp_shexp.weight", (16,), float("nan") if shared_nan else -.25)
    for name, shape in (("attn_qkv", (16, 10240)), ("attn_gate", (16, 6144)),
                        ("ssm_alpha", (16, 48)), ("ssm_beta", (16, 48)),
                        ("ssm_out", (6144, 17 if gdn_projection_bad else 16))):
        constant("blk.0." + name + ".weight", shape, .125)
    for name, shape in (("attn_q", (16, 12288)), ("attn_k", (16, 512)), ("attn_v", (16, 512)),
                        ("attn_output", (6144, 17 if qsa_shape_bad else 16)),
                        ("indexer.q_proj", (16, 512)), ("indexer.k_proj", (16, 128))):
        constant("blk.3." + name + ".weight", shape, .125)
    for name, count in (("attn_q_norm", 256), ("attn_k_norm", 256),
                        ("indexer.q_norm", 128), ("indexer.k_norm", 127 if qsa_norm_bad else 128)):
        constant("blk.3." + name + ".weight", (count,), .75)
    for name in ('key', 'query', 'conv'):
        constant('blk.0.ple_norm_' + name + '.weight', (63,) if ple_norm_bad else (16, 4), .75)
    constant('blk.0.ple_conv1d.weight', (3 if ple_conv_bad else 4, 64), -.125)
    constant('blk.0.ple_key.weight', (16, 65 if ple_shape_bad else 64), .125)
    constant('blk.0.ple_value.weight', (16, 16), -.125)
    constant('per_layer_token_embd.weight', (4, 43 if ple_table_short else 44), .25)
    header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(metadata))
    for key, value in metadata.items():
        header += string(key)
        if isinstance(value, str): header += struct.pack('<I', 8) + string(value)
        elif isinstance(value, list): header += struct.pack('<IIQ', 9, 10, len(value)) + struct.pack('<' + 'Q' * len(value), *value)
        else: header += struct.pack('<IQ', 10, value)
    payload = bytearray()
    for name, shape, dtype, data in tensors:
        payload += bytes(-len(payload) % 32)
        header += string(name) + struct.pack("<I", len(shape)) + struct.pack("<" + "Q" * len(shape), *shape)
        header += struct.pack("<IQ", dtype, len(payload))
        payload += data
    header += bytes(-len(header) % 32)
    data = header + payload
    path.write_bytes(data[:-1] if cut else data)


class ModelWeights(unittest.TestCase):
    def run_case(self, success=True, **options):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.gguf"
            fixture(path, **options)
            process = subprocess.run([str(BINARY), str(path)], text=True, capture_output=True, timeout=10)
            self.assertEqual(process.returncode, 0 if success else 1, process.stdout + process.stderr)
            report = json.loads(process.stdout)
            self.assertEqual(report["status"], "ok" if success else "error")
            if success:
                self.assertEqual(report["gdn_values"], 41184)

    def test_f32(self): self.run_case()
    def test_f16(self): self.run_case(kind=1)
    def test_bf16(self): self.run_case(kind=30)
    def test_nonfinite_f32(self): self.run_case(False, nan=True)
    def test_nonfinite_f16(self): self.run_case(False, kind=1, nan=True)
    def test_nonfinite_bf16(self): self.run_case(False, kind=30, nan=True)
    def test_positive_decay(self): self.run_case(False, positive=True)
    def test_wrong_shape(self): self.run_case(False, wrong_shape=True)
    def test_dense_rank_three(self): self.run_case(False, rank3=True)
    def test_truncated_dense_payload(self): self.run_case(False, cut=True)
    def test_flat_hc_norm(self): self.run_case(hc_flat=True)
    def test_wrong_hc_norm_axes(self): self.run_case(False, hc_bad=True)
    def test_nonfinite_shared_gate(self): self.run_case(False, shared_nan=True)
    def test_wrong_moe_shape(self): self.run_case(False, moe_bad=True)
    def test_wrong_gdn_projection(self): self.run_case(False, gdn_projection_bad=True)
    def test_wrong_qsa_projection(self): self.run_case(False, qsa_shape_bad=True)
    def test_wrong_qsa_norm(self): self.run_case(False, qsa_norm_bad=True)
    def test_refuses_unimplemented_rope_scaling(self): self.run_case(False, rope_scaled=True)
    def test_ple_range_overflow(self): self.run_case(False, ple_range_bad=True)
    def test_ple_short_multipliers(self): self.run_case(False, ple_mult_short=True)
    def test_ple_norm_shape(self): self.run_case(False, ple_norm_bad=True)
    def test_ple_conv_shape(self): self.run_case(False, ple_conv_bad=True)
    def test_ple_table_too_small(self): self.run_case(False, ple_table_short=True)
    def test_ple_projection_shape(self): self.run_case(False, ple_shape_bad=True)
    def test_ple_multiple_modules(self): self.run_case(False, ple_multiple=True)
    def test_ple_zero_head_vocab(self): self.run_case(False, ple_zero_vocab=True)


if __name__ == "__main__":
    unittest.main()
