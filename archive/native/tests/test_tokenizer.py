#!/usr/bin/env python3
"""A tiny byte-level BPE GGUF for the tokenizer round-trip test."""
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BINARY = Path(sys.argv.pop(1)).resolve()


def string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def build(path):
    tokens = ["a", "b", "c", "ab", "abc", "<|im_start|>", "<|im_end|>", "\u0120"]
    merges = ["a b", "ab c"]
    types = [1, 1, 1, 1, 1, 3, 3, 1]
    metadata = {
        "general.architecture": "qwen4exp",
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen35",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": merges,
        "tokenizer.ggml.token_type": types,
        "tokenizer.chat_template": "<|im_start|>",
        "tokenizer.ggml.eos_token_id": 5,
    }
    header = struct.pack("<IIQQ", 0x46554747, 3, 0, len(metadata))
    for key, value in metadata.items():
        header += string(key)
        if isinstance(value, str):
            header += struct.pack("<I", 8) + string(value)
        elif key == "tokenizer.ggml.token_type":
            header += struct.pack("<IIQ", 9, 4, len(value)) + struct.pack("<" + "I" * len(value), *value)
        elif isinstance(value, int):
            header += struct.pack("<IQ", 10, value)
        else:
            header += struct.pack("<IIQ", 9, 8, len(value))
            for item in value:
                header += string(item)
    header += bytes(-len(header) % 32)
    path.write_bytes(header)


class Tokenizer(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.gguf"
            build(path)
            process = subprocess.run([str(BINARY), str(path)], text=True, capture_output=True, timeout=30)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            report = json.loads(process.stdout)
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["abc"], 4)


if __name__ == "__main__":
    unittest.main()
