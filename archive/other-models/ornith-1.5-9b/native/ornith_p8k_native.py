#!/usr/bin/env python3
"""The q38_quick_check.py p8k request, sent to a llama-server: the app system prompt, the archive records and the
Snake-game task, sized to TARGET prompt tokens with this model's own tokenizer and chat template (thinking on),
then MAX tokens with the app sampling (temperature 0.6, top_p 0.95, top_k 40, repeat 1.05). Prompt cache off.

  ornith_p8k.py LABEL [--url http://127.0.0.1:8090] [--target 8192] [--tokens 1000] [--seed 7] [--out DIR]

Prints one line: prompt tokens, prefill t/s, generated tokens, decode t/s (llama-server's own timings),
drafted/accepted tokens when speculative decoding is on, and the sha256 of the reasoning + answer."""
import argparse, hashlib, json, os, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('label')
ap.add_argument('--url', default='http://127.0.0.1:8090')
ap.add_argument('--target', type=int, default=8192)
ap.add_argument('--tokens', type=int, default=1000)
ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--temperature', type=float, default=0.6)
ap.add_argument('--rp', type=float, default=1.05)
ap.add_argument('--top-k', type=int, default=40)
ap.add_argument('--samplers', default='')
ap.add_argument('--min-p', type=float, default=None)
ap.add_argument('--out', default='/data/build/ornith/checks')
a = ap.parse_args()

SYSTEM = ('You are Strata, a local inference assistant running entirely on this computer.\n'
          'Answer plainly and briefly. Use only tools actually offered to you. Ask for file content when no file tool is available.\n'
          'Say when you do not know. Never claim to have done something you have not done.')
TASK = ('Write a complete, playable Snake game in a single HTML file. Use a canvas, arrow-key/WASD '
        'controls, food, score, game-over and restart. No external libraries, no build step. Output the '
        'full HTML/CSS/JS code.')


def post(path, body, timeout=1800):
    req = urllib.request.Request(a.url + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def msgs(content):
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': content}]


def count(content):
    prompt = post('/apply-template', {'messages': msgs(content)})['prompt']
    return len(post('/tokenize', {'content': prompt, 'add_special': True, 'parse_special': True})['tokens'])


content = TASK
got = count(content)
if a.target > 0:
    records = a.target // 8 + 200
    body = ''.join(f'Record {i}: shelf {i % 97}; the box label is unchanged and the archive remains in order.\n'
                   for i in range(records))
    ids = post('/tokenize', {'content': body, 'add_special': False, 'parse_special': False})['tokens']
    n = a.target
    for _ in range(40):
        content = ('The archive marker is AMBER-9174. Reference records follow.\n' +
                   post('/detokenize', {'tokens': ids[:n]})['content'] + '\nEnd of reference records. Your task:\n' + TASK)
        got = count(content)
        if a.target <= got <= a.target + 8:
            break
        n += a.target - got
    else:
        raise SystemExit(f'prompt did not converge ({got} tokens)')

t0 = time.time()
req = dict(messages=msgs(content), max_tokens=a.tokens, temperature=a.temperature, top_p=0.95, top_k=a.top_k,
           repeat_penalty=a.rp, seed=a.seed, cache_prompt=False, stream=False)
if a.samplers:
    req['samplers'] = a.samplers.split(';')
if a.min_p is not None:
    req['min_p'] = a.min_p
r = post('/v1/chat/completions', req)
wall = time.time() - t0
t = r.get('timings', {})
m = r['choices'][0]['message']
text = (m.get('reasoning_content') or '') + '\n----\n' + (m.get('content') or '')
sha = hashlib.sha256(text.encode()).hexdigest()
res = dict(label=a.label, prompt_tokens=got, prompt_n=t.get('prompt_n'), prefill_tps=round(t.get('prompt_per_second', 0), 1),
           gen_tokens=t.get('predicted_n'), decode_tps=round(t.get('predicted_per_second', 0), 2),
           draft_n=t.get('draft_n'), draft_accepted=t.get('draft_n_accepted'), wall_s=round(wall, 1),
           finish=r['choices'][0].get('finish_reason'), think_chars=len(m.get('reasoning_content') or ''),
           answer_chars=len(m.get('content') or ''), sha=sha[:8], seed=a.seed, rp=a.rp, min_p=a.min_p, samplers=a.samplers or 'default')
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, a.label + '.json'), 'w') as f:
    json.dump(dict(result=res, timings=t, usage=r.get('usage'), reasoning=m.get('reasoning_content'), content=m.get('content')), f, indent=1)
print(' '.join(f'{k} {v}' for k, v in res.items()), flush=True)
