#!/usr/bin/env python3
"""Independent NumPy oracle: uint64 hash/EOS semantics and full-history PLE."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import numpy as np


def run(binary, real=False, ngram=3, kernel=4, extreme=False):
    per = 8 if real else 2
    dim = 160 if real else 8
    heads = (ngram - 1) * per
    hidden, streams, nt = heads * dim, 4 if real else 3, 29
    eos, vocabulary = 7, 200000
    epsilon = np.float32(1e-6)
    mult = [2**64 - 19, 0xfedcba9876543211, 8052911324071, 1234567890123456789][:ngram]
    offsets = [h * 1000 for h in range(heads)]
    sizes = [997 - h * 2 for h in range(heads)]
    rng = np.random.default_rng(54813 + ngram + kernel)
    kn, qn, cn = [rng.uniform(.3, 1.4, (streams, hidden)).astype('f4') for _ in range(3)]
    conv = rng.uniform(-.3, .3, (streams, hidden, kernel)).astype('f4')
    x = rng.uniform(-2, 2, (nt, streams, hidden)).astype('f4')
    key = rng.uniform(-2, 2, x.shape).astype('f4')
    value = rng.uniform(-2, 2, (nt, hidden)).astype('f4')
    x[4] = 0
    key[4] = 0
    value[10] = 0
    tokens = [5, 6, eos, 8, 9, 10, eos, eos] + [19 * i + 21 for i in range(nt - 8)]
    if extreme:
        qn[0] = 300
        qn[1] = -300
        key[:] = x
    payload = struct.pack('<9IfI', 0x504c4531, hidden, streams, dim, ngram, per, kernel, eos, vocabulary,
                          epsilon, nt)
    payload += struct.pack('<' + 'Q' * ngram, *mult)
    payload += struct.pack('<' + 'I' * heads * 2, *offsets, *sizes)
    for array in (kn, qn, cn, conv): payload += array.astype('<f4').tobytes()
    for t in range(nt):
        payload += struct.pack('<i', tokens[t])
        for a in (x[t], key[t], value[t]): payload += a.astype('<f4').tobytes()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'ple.bin'
        path.write_bytes(payload)
        proc = subprocess.run([binary, str(path)], capture_output=True, text=True, timeout=20)
        if proc.returncode: raise RuntimeError(proc.stderr + proc.stdout)
        got = json.loads(proc.stdout)['steps']
    # Double-precision arrays and full append-only history, independent of the
    # C++ FP32 intermediates and circular-buffer implementation.
    def norm(a, gamma):
        a = a.astype('f8')
        return a / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + epsilon) * gamma
    history, worst, comparisons = [], 0., 0
    for t in range(nt):
        context, cut = [tokens[t]], False
        for lag in range(1, ngram):
            old = tokens[t - lag] if t >= lag else -1
            cut = cut or old < 0 or old == eos
            context.append(eos if cut else old)
        expected_rows = []
        for n in range(2, ngram + 1):
            hashed = 0
            for j in range(n): hashed ^= (context[j] * mult[j]) & (2**64 - 1)
            for h in range((n-2)*per, (n-1)*per): expected_rows.append(hashed % sizes[h] + offsets[h])
        if got[t]['rows'] != expected_rows: raise AssertionError((t, got[t]['rows'], expected_rows))
        score = np.sum(norm(key[t], kn) * norm(x[t], qn), axis=-1) / np.sqrt(hidden)
        signed = np.sign(score) * np.sqrt(np.maximum(np.abs(score), 1e-6))
        gate = np.exp(-np.logaddexp(0, -signed))
        gated = value[t].astype('f8')[None, :] * gate[:, None]
        history.append(norm(gated, cn))
        conv_out = np.zeros((streams, hidden), dtype='f8')
        for k in range(kernel):
            lag = (kernel - 1 - k) * ngram
            if lag <= t: conv_out += history[t - lag] * conv[:, :, k]
        output = x[t].astype('f8') + gated + conv_out * np.exp(-np.logaddexp(0, -conv_out))
        actual = np.array(got[t]['output']).reshape(streams, hidden)
        err = np.abs(actual - output) / np.maximum(1, np.abs(output))
        worst = max(worst, float(err.max()))
        comparisons += output.size + heads
        if not np.all(np.isfinite(actual)) or np.any(err > 2e-5): raise AssertionError((t, err.max()))
    print(json.dumps({'schema': 'strata-native-ple-numpy-reference-v1', 'status': 'ok', 'full_geometry': real,
                      'ngram': ngram, 'kernel': kernel, 'extreme_gates': extreme, 'tokens': nt,
                      'comparisons': comparisons, 'worst_scaled_error': worst, 'rows_exact': True,
                      'execution': 'CPU', 'generated_tokens': 0}))


if __name__ == '__main__':
    run(sys.argv[1])
    run(sys.argv[1], real=True)
    run(sys.argv[1], ngram=4, kernel=3)
    run(sys.argv[1], kernel=1)
    run(sys.argv[1], extreme=True)
