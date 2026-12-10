#!/usr/bin/env python3
"""Independent NumPy oracle for causal text QSA; all tensors are synthetic."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import numpy as np

BINARY = Path(sys.argv.pop(1)).resolve()


def normalize(x, gamma, epsilon):
    x = x.astype(np.float64)
    return (x * gamma / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + epsilon)).astype(np.float32)


def rotate(x, position, config):
    out = x.copy()
    half = config['rotated']//2
    angle = position * config['rope_base']**(-2*np.arange(half)/config['rotated'])
    cosine, sine = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    a, b = x[..., :half], x[..., half:2*half]
    out[..., :half], out[..., half:2*half] = a*cosine-b*sine, a*sine+b*cosine
    return out


def oracle(config, norms, projections):
    h, kh, d = config['heads'], config['kv_heads'], config['dimension']
    ih, dim, block = config['index_heads'], config['index_dimension'], config['block']
    epsilon = config['epsilon']
    keys, values, raw_keys, results = [], [], [], []
    for t, (full, key, value, iq, raw) in enumerate(projections):
        n = t+1
        full = full.reshape(h, 2, d)
        query = rotate(normalize(full[:, 0], norms[0], epsilon), config['base']+t, config)
        keys.append(rotate(normalize(key.reshape(kh, d), norms[1], epsilon), config['base']+t, config))
        values.append(value.reshape(kh, d))
        idx_query = rotate(normalize(iq.reshape(ih, dim), norms[2], epsilon), config['base']+t, config)
        raw_keys.append(raw)
        complete = n//block
        pooled = []
        for b in range(complete):
            mean = np.asarray(raw_keys[b*block:(b+1)*block], dtype=np.float64).mean(axis=0)
            pooled.append(rotate(normalize(mean, norms[3], epsilon), config['base']+b*block, config))
        spare = normalize(raw_keys[0], norms[3], epsilon)  # rotates at zero, even with a nonzero base
        block_keys = pooled + ([spare] if n % block else [])
        block_scores = np.maximum(np.asarray(block_keys, dtype=np.float64) @ idx_query.astype(np.float64).T, 0).sum(axis=1).astype(np.float32)
        if n % block:
            block_scores[-1] += np.float32(1e9)
        scores = block_scores[np.arange(n)//block]
        selected = np.sort(np.lexsort((np.arange(n), -scores))[:min(n, config['top_k']+block-1)])
        output = []
        for head in range(h):
            mapped = head//(h//kh)
            k = np.asarray(keys, dtype=np.float64)[selected, mapped]
            v = np.asarray(values, dtype=np.float64)[selected, mapped]
            attention = k @ query[head].astype(np.float64)
            attention *= config['attention_scale'] or 1/np.sqrt(d)
            probability = np.exp(attention-attention.max())
            attended = (probability @ v / probability.sum()).astype(np.float32)
            gate = full[head, 1].astype(np.float64)
            sigmoid = np.empty_like(gate)
            positive = gate >= 0
            sigmoid[positive] = 1/(1+np.exp(-gate[positive]))
            ex = np.exp(gate[~positive]); sigmoid[~positive] = ex/(1+ex)
            output.extend(attended * sigmoid.astype(np.float32))
        results.append({'output': output, 'selected': selected, 'scores': scores,
                        'pooled': np.asarray(pooled).reshape(-1), 'key': keys[-1].reshape(-1),
                        'value': values[-1].reshape(-1)})
    return results


class QsaReference(unittest.TestCase):
    def case(self, *, full=False, base=0, block=4, top_k=4, scale=0, zero_index=False):
        config = dict(heads=24 if full else 6, kv_heads=2, dimension=256 if full else 8,
                      index_heads=4 if full else 3, index_dimension=128 if full else 6,
                      rotated=64 if full else 4, block=block, top_k=top_k,
                      context=48, tokens=12 if full else 33, base=base,
                      epsilon=float(np.float32(1e-6)), attention_scale=float(np.float32(scale)), rope_base=1e7)
        rng = np.random.default_rng(382704)
        norms = [(1+rng.uniform(-.4, .4, size=n)).astype(np.float32) for n in
                 [config['dimension']]*2 + [config['index_dimension']]*2]
        sizes = [2*config['heads']*config['dimension'], config['kv_heads']*config['dimension'],
                 config['kv_heads']*config['dimension'], config['index_heads']*config['index_dimension'], config['index_dimension']]
        projections = [[rng.uniform(-1, 1, size=n).astype(np.float32) for n in sizes] for _ in range(config['tokens'])]
        if zero_index:
            for p in projections: p[3].fill(0)
        # Different raw-key magnitudes distinguish pool-before-norm from averaging normalized keys.
        for t, p in enumerate(projections): p[4] *= [1, 7, .1, 3][t % 4]
        projections[0][0].reshape(config['heads'], 2, config['dimension'])[:, 1, 0] = 1000
        projections[-1][0].reshape(config['heads'], 2, config['dimension'])[:, 1, 0] = -1000
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'qsa.bin'
            integers = [config[k] for k in ('heads','kv_heads','dimension','index_heads','index_dimension','rotated','block','top_k','context','tokens','base')]
            data = struct.pack('<12I2fd', 0x53515341, *integers, config['epsilon'], config['attention_scale'], config['rope_base'])
            data += b''.join(v.astype('<f4').tobytes() for v in norms)
            data += b''.join(v.astype('<f4').tobytes() for p in projections for v in p)
            path.write_bytes(data)
            process = subprocess.run([str(BINARY), str(path)], capture_output=True, text=True, timeout=15)
            self.assertEqual(process.returncode, 0, process.stdout+process.stderr)
            got = json.loads(process.stdout)['steps']
        expected = oracle(config, norms, projections)
        worst, comparisons = 0, 0
        for actual, reference in zip(got, expected, strict=True):
            np.testing.assert_array_equal(actual['selected'], reference['selected'])
            for field in ('output', 'scores', 'pooled', 'key', 'value'):
                a, b = np.asarray(actual[field]), np.asarray(reference[field])
                error = np.abs(a-b)/np.maximum(1, np.abs(b))
                if error.size: worst = max(worst, float(error.max()))
                comparisons += error.size
                np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5, err_msg=field)
        print(json.dumps({'schema':'strata-native-qsa-numpy-reference-v1','status':'ok','full_geometry':full,
                          'position_base':base,'block':block,'top_k':top_k,'comparisons':comparisons,
                          'worst_scaled_error':worst,'execution':'CPU','generated_tokens':0}), flush=True)

    def test_sparse_sequence(self): self.case()
    def test_nonzero_absolute_positions(self): self.case(base=101)
    def test_real_head_geometry(self): self.case(full=True, base=37, top_k=4)
    def test_other_block_and_attention_scale(self): self.case(block=3, top_k=5, scale=.37)
    def test_indexer_ties(self): self.case(zero_index=True)


if __name__ == '__main__': unittest.main()
