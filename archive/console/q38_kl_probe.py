#!/usr/bin/env python3
"""Numerical fidelity probe for kernel variants of the PS5 IQ3_S server (10 Nov 2026).

The engine writes the logits of each request's first decode window when its config has
STRATA_DUMP_FIRST_LOGITS=<prefix> (files <prefix>.<n>, raw float32 x vocab). With thinking on, the
chat template ends in "<think>\\n", so that row is the distribution of the first thinking token:
it depends on every prompt token read by the prompt path, and on one decode step.

  q38_kl_probe.py prepare                 # write the fixed prompt set (needs the tokenizer; no server)
  q38_kl_probe.py run LABEL               # server already started with STRATA_DUMP_FIRST_LOGITS=KL/LABEL/first
  q38_kl_probe.py compare REF LABEL ...   # KL(REF || LABEL) per prompt, and the summary

Prompts: three long ones (the 8K records + game fixture, ~6K tokens of docs/DETAILS.md with a
question, ~4K tokens of C++ source with a question) and five short reasoning items. Requests ask for
one token. KL is in nats, at temperature 1 over the whole vocabulary ("kl"), and at the app's
sampling temperature 0.6 over the reference's top 40 tokens, renormalized ("kl_app").
"""
import json
from pathlib import Path
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
KL = Path('/data/build/q38-iq3s-rebuild-20261110/kl')
TREE = Path('/data/build/Strata-q38-serve-20261104')
URL = 'http://127.0.0.1:8080'
SHORT = {
    'bolts': 'A workshop gets 17 boxes of 24 bolts on Monday and 23 boxes of 18 bolts on Tuesday. It uses 47 bolts '
             'for each of 13 repairs. How many bolts are left? Explain briefly.',
    'tank': 'Pipe A fills a tank in 12 hours and pipe B in 24 hours. Both run together. How many hours until the '
            'tank is full? Explain briefly.',
    'story': 'Write a four-sentence story about a lighthouse keeper who finds a message in a bottle.',
    'code': 'Write a Python function first_index(xs, target) that returns the first index of target in the sorted '
            'list xs, or -1, in O(log n) time. Give only the code.',
    'plan': 'I have 3 hours on Saturday to clean a two-room flat, cook lunch for four and do one load of laundry. '
            'Give me a simple schedule.',
}


def cut_to_tokens(tok, text, n):
    """The longest prefix of text (whole lines) with at most n tokens."""
    lines = text.split('\n')
    lo, hi = 1, len(lines)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(tok.encode('\n'.join(lines[:mid]), parse_special=False)) <= n:
            lo = mid
        else:
            hi = mid - 1
    return '\n'.join(lines[:lo])


def prepare():
    sys.path.insert(0, str(HERE))
    import q38_quick_check as Q
    tok, template = Q.tokenizer()
    prompts = []
    content, n = Q.fixture('p8k', tok, template)
    prompts.append(dict(name='game8k', content=content))
    doc = (TREE / 'docs/DETAILS.md').read_text(errors='replace')
    prompts.append(dict(name='doc6k', content='Here is part of a technical document.\n\n' + cut_to_tokens(tok, doc, 6000) +
                        '\n\nEnd of the document. Which three settings matter most for speed, and why? Answer briefly.'))
    src = (TREE / 'src/core/expert_cache.cpp').read_text(errors='replace')
    prompts.append(dict(name='src4k', content='Here is part of a C++ source file.\n\n' + cut_to_tokens(tok, src, 4000) +
                        '\n\nEnd of the file part. Explain in a few sentences what this code does and name one risk.'))
    for name, text in SHORT.items():
        prompts.append(dict(name=name, content=text))
    for p in prompts:
        text = template.render([{'role': 'system', 'content': Q.SYSTEM}, {'role': 'user', 'content': p['content']}],
                               tools=None, add_generation_prompt=True, reasoning_effort='medium')
        p['tokens'] = len(tok.encode(text, parse_special=True))
    KL.mkdir(parents=True, exist_ok=True)
    (KL / 'prompts.json').write_text(json.dumps(dict(system=Q.SYSTEM, prompts=prompts), indent=1) + '\n')
    print(json.dumps({p['name']: p['tokens'] for p in prompts}))


def run(label):
    spec = json.loads((KL / 'prompts.json').read_text())
    out = KL / label
    assert out.is_dir(), f'{out} must exist before the server starts (the engine writes {out}/first.<n>)'
    rows = []
    for i, p in enumerate(spec['prompts']):
        payload = dict(model='qwen3.8-flash-next-iq3_s-ps5', max_tokens=1, stream=False, temperature=0,
                       reasoning_effort='medium',
                       messages=[{'role': 'system', 'content': spec['system']}, {'role': 'user', 'content': p['content']}])
        t0 = time.monotonic()
        req = urllib.request.Request(URL + '/v1/chat/completions', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=400) as reply:
            data = json.loads(reply.read())
        t = data.get('timings') or {}
        rows.append(dict(name=p['name'], prompt_tokens=(data.get('usage') or {}).get('prompt_tokens'),
                         cached=t.get('cache_n'), prefill_tps=t.get('prompt_per_second'),
                         seconds=round(time.monotonic() - t0, 1)))
        f = out / f'first.{i}'
        assert f.exists() and f.stat().st_size > 0, f'{f} was not written'
    (out / 'run.json').write_text(json.dumps(rows, indent=1) + '\n')
    print(label, ' '.join(f"{r['name']}:{r['prefill_tps']}" for r in rows))


def load(label):
    import numpy as np
    spec = json.loads((KL / 'prompts.json').read_text())
    return [np.fromfile(KL / label / f'first.{i}', dtype=np.float32).astype(np.float64)
            for i in range(len(spec['prompts']))], [p['name'] for p in spec['prompts']]


def compare(ref, labels):
    import numpy as np

    def logsoftmax(x):
        x = x - x.max()
        return x - np.log(np.exp(x).sum())

    R, names = load(ref)
    print(f'reference {ref}; cells: dlogit/kl; dlogit = RMS logit difference over the reference top 100 (shift removed); '
          f'KL in nats (T 1, full vocabulary); kl_app = T 0.6 over the reference top 40; * = another top-1')
    print('reference top-1 probability: ' + '  '.join(f'{n} {float(np.exp(logsoftmax(r).max())):.3f}' for r, n in zip(R, names)))
    for label in labels:
        V, _ = load(label)
        kls, kapps, agree, cells, sig = [], [], 0, [], []
        for r, v, name in zip(R, V, names):
            assert r.shape == v.shape
            lr, lv = logsoftmax(r), logsoftmax(v)
            kl = float((np.exp(lr) * (lr - lv)).sum())
            top = np.argsort(r)[-40:]
            ar, av = logsoftmax(r[top] / 0.6), logsoftmax(v[top] / 0.6)
            kapp = float((np.exp(ar) * (ar - av)).sum())
            # dlogit: RMS difference of the logits of the reference's top 100 tokens, after removing the common shift
            # (softmax ignores a shift). It does not depend on how peaked the distribution is.
            t100 = np.argsort(r)[-100:]
            d = v[t100] - r[t100]
            d = d - d.mean()
            sigma = float(np.sqrt((d * d).mean()))
            same = int(r.argmax() == v.argmax())
            agree += same
            kls.append(kl)
            kapps.append(kapp)
            sig.append(sigma)
            cells.append(f'{name} {sigma:.3f}/{kl:.1e}{"" if same else "*"}')
        long_sig = [x for x, n in zip(sig, names) if n in ('game8k', 'doc6k', 'src4k')]
        print(f'{label:>14}: dlogit mean {np.mean(sig):.4f} (long prompts {np.mean(long_sig):.4f}) max {np.max(sig):.4f} | '
              f'kl mean {np.mean(kls):.2e} max {np.max(kls):.2e} | kl_app mean {np.mean(kapps):.2e} | top-1 same {agree}/{len(R)}')
        print('                ' + '  '.join(cells))


if __name__ == '__main__':
    if len(sys.argv) >= 2 and sys.argv[1] == 'prepare':
        prepare()
    elif len(sys.argv) == 3 and sys.argv[1] == 'run':
        run(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == 'compare':
        compare(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(__doc__)
