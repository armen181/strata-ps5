#!/usr/bin/env python3
"""Short app-default speed check for the PS5 IQ3_S server (10 Nov 2026 rebuild).

The request is the 8 Nov app shape (q38_iq3s_jsgame_bench.py, profile
app-medium): the app's system prompt, the short Snake-game request
(sha256 3eba01c8..., 146 tokens), temperature 0.6 / top_p 0.95 / top_k 40 /
repeat 1.05, reasoning_effort medium (thinking on). Long fixtures (p2k ... p32k)
put the same task after a reference block, for prefill checks.

  q38_quick_check.py LABEL [--fixture short|reason|p2k|p4k|p8k|p16k|p32k|p64k|p100k|p120k] [--tokens 2000] [--timeout 150]

Writes OUT/LABEL.json and prints one summary. Decode MB/token is the NVMe
bytes read from the first output token to the end, per output token (the
8 Nov "decode" figure); total MB/token includes the prefill reads.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.request

TREE = Path('/data/build/Strata-q38-serve-20261104')
MODEL = Path('/data/models/qwen38-iq3-s/pack/tokenizer')
OUT = Path('/data/build/q38-iq3s-rebuild-20261110/checks')
LOGDIR = Path('/data/models/q38-iq3s-tune6-server')
URL = 'http://127.0.0.1:8080'
API_KEY = ''                     # --api-key / $STRATA_API_KEY: sent as Authorization: Bearer
SERVE = Path(__file__).resolve().with_name('q38_serve_v2.py')

SYSTEM = ('You are Strata, a local inference assistant running entirely on this computer.\n'
          'Answer plainly and briefly. Use only tools actually offered to you. Ask for file content when no file tool is available.\n'
          'Say when you do not know. Never claim to have done something you have not done.')
TASK = ('Write a complete, playable Snake game in a single HTML file. Use a canvas, arrow-key/WASD '
        'controls, food, score, game-over and restart. No external libraries, no build step. Output the '
        'full HTML/CSS/JS code.')
SHORT = ('I need a small browser game for a demo. ' + TASK + ' Keep it in one file and make it work offline.')
SHORT_SHA = '3eba01c8d3a8656c48adce24609ea38dc747b323f922fb4d7b2071d718cd5280'
APP_SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=40, repeat_penalty=1.05, seed=-1,
                    experimental_speed_projection=True)
SIZES = dict(p2k=2048, p4k=4096, p8k=8192, p16k=16384, p32k=32768, p64k=65536, p100k=100000, p120k=120000)
# A reasoning-heavy request (tune6 bench.py 'reason' task): most of a short check is spent in the
# thinking phase, which is where the long app runs are slowest (15-18 t/s).
REASON = ('A workshop packs 17 boxes of 24 bolts on Monday, 23 boxes of 18 bolts on Tuesday, '
          'and uses 47 bolts for each of 13 repairs. Calculate the bolts left and give a general '
          'inventory checking method. Explain each step, independently verify it, and discuss '
          'five realistic bookkeeping mistakes with examples. Write at least 600 words.')


def tokenizer():
    sys.path.insert(0, str(TREE / 'tools'))
    sys.path.insert(0, str(TREE / 'serve'))
    import strata_tokenizer as ST
    from frontend import ChatTemplate
    cfg = json.loads((MODEL / 'tokenizer.json').read_text())
    vocab = json.loads((MODEL / 'vocab.json').read_text())
    tokens = [None] * len(vocab)
    for text, index in vocab.items():
        tokens[index] = text
    tok = ST.Tokenizer(tokens, (MODEL / 'merges.txt').read_text().split('\n'),
                       json.loads((MODEL / 'token_type.json').read_text()), cfg['pre'], cfg['special_ids'])
    return tok, ChatTemplate(MODEL / 'chat_template.jinja')


def fixture(name, tok, template):
    """The user content for a fixture and its rendered token count (medium effort)."""
    def count(content):
        text = template.render([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': content}],
                               tools=None, add_generation_prompt=True, reasoning_effort='medium')
        return len(tok.encode(text, parse_special=True))
    if name == 'short':
        assert hashlib.sha256(SHORT.encode()).hexdigest() == SHORT_SHA
        return SHORT, count(SHORT)
    if name == 'reason':
        return REASON, count(REASON)
    target = SIZES[name]
    body = ''.join(f'Record {i}: shelf {i % 97}; the box label is unchanged and the archive remains in order.\n'
                   for i in range(40000))
    body_ids = tok.encode(body, parse_special=False)
    n = target
    for _ in range(40):
        content = ('The archive marker is AMBER-9174. Reference records follow.\n' + tok.decode(body_ids[:n]) +
                   '\nEnd of reference records. Your task:\n' + TASK)
        got = count(content)
        if target <= got <= target + 8:
            return content, got
        n += target - got
    raise RuntimeError(f'fixture {name} did not converge')


def snapshot():
    s = dict(t=time.monotonic(), gtt_used=0, gtt_total=0, vram_used=0)
    for card in Path('/sys/class/drm').glob('card*/device'):
        for key, name in (('gtt_used', 'mem_info_gtt_used'), ('gtt_total', 'mem_info_gtt_total'),
                          ('vram_used', 'mem_info_vram_used')):
            try:
                s[key] += int((card / name).read_text())
            except (OSError, ValueError):
                pass
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        if key in ('MemAvailable', 'MemFree', 'Cached', 'AnonPages', 'SwapFree', 'Mlocked', 'Unevictable'):
            s[key] = int(value.split()[0]) * 1024
    try:
        full = Path('/proc/pressure/memory').read_text().splitlines()[1]
        s['mem_full_stall_us'] = int(full.rsplit('total=', 1)[1])
    except (OSError, IndexError, ValueError):
        pass
    try:
        s['nvme_read_bytes'] = int(Path('/sys/block/nvme0n1/stat').read_text().split()[2]) * 512
    except (OSError, IndexError, ValueError):
        pass
    return s


def at(samples, t):
    """The last sample taken at or before time t (or the first one)."""
    best = samples[0]
    for s in samples:
        if s['t'] <= t:
            best = s
    return best


def game_check(content, finish):
    low = content.lower()
    checks = dict(finish=finish, eos=finish == 'stop', doctype=bool(re.search(r'<!doctype\s+html', content, re.I)),
                  html_close='</html>' in low, canvas='<canvas' in low,
                  script=low.count('<script') == low.count('</script>') > 0, score='score' in low,
                  game_over=('game over' in low or 'gameover' in low), restart='restart' in low,
                  keys=('keydown' in low or 'keyup' in low))
    checks['valid'] = all(checks[k] for k in ('eos', 'doctype', 'html_close', 'canvas', 'script', 'score',
                                              'game_over', 'restart', 'keys'))
    return checks


def engine_lines(text):
    keep = ('strata serve:', 'FileExpertSource', 'lookahead stats', 'OVERFLOW', 'error', 'Error', 'fault')
    return [line for line in text.splitlines() if any(k in line for k in keep)][-60:]


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / (args.label + '.json')
    assert not target.exists(), f'{target} exists'
    tok, template = tokenizer()
    content, prompt_tokens = fixture(args.fixture, tok, template)
    offsets = {}
    for name in ('engine', 'server'):
        path = LOGDIR / (name + '.log')
        offsets[name] = path.stat().st_size if path.exists() else 0
    sampling = dict(temperature=0) if args.greedy else APP_SAMPLING   # greedy = 8 Nov profile app-greedy-medium
    payload = dict(model='qwen3.8-flash-next-iq3_s-ps5', max_tokens=args.tokens, stream=True,
                   stream_options=dict(include_usage=True), reasoning_effort='medium',
                   messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': content}],
                   **sampling)
    if args.seed is not None and not args.greedy:
        payload['seed'] = args.seed           # fixed seed: the same text for A/B runs of output-neutral changes
    if args.extra:
        payload.update(json.loads(args.extra))
    samples, guard = [snapshot()], {}
    done = threading.Event()

    def watch():
        while not done.wait(0.5):
            s = snapshot()
            samples.append(s)
            reason = None
            if s.get('MemAvailable', 1 << 40) < args.min_available_mib * 2**20:
                reason = f"MemAvailable {s['MemAvailable']}"
            if s['gtt_total'] and s['gtt_used'] > s['gtt_total'] - args.gtt_margin_mib * 2**20:
                reason = f"GTT {s['gtt_used']}/{s['gtt_total']}"
            if reason and not guard:
                guard['reason'] = reason
                subprocess.run([sys.executable, str(SERVE), 'stop'], check=False)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    result = dict(label=args.label, fixture=args.fixture, prompt_sha256=hashlib.sha256(content.encode()).hexdigest(),
                  prompt_tokens_local=prompt_tokens, budget=args.tokens, sampling=sampling,
                  reasoning_effort='medium', seed=payload.get('seed'), extra=args.extra, error=None, events=[])
    reasoning, text = [], []
    started = time.monotonic()
    first = first_reason = first_content = last = None
    finish = None
    try:
        headers = {'Content-Type': 'application/json'}
        if API_KEY:
            headers['Authorization'] = 'Bearer ' + API_KEY
        req = urllib.request.Request(URL + '/v1/chat/completions', data=json.dumps(payload).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=args.timeout) as response:
            for raw in response:
                now = time.monotonic()
                if now - started > args.timeout:
                    result['error'] = f'timeout {args.timeout} s (request closed)'
                    break
                if not raw.startswith(b'data: '):
                    continue
                data = raw[6:].strip()
                if data == b'[DONE]':
                    break
                item = json.loads(data)
                if 'error' in item:
                    raise RuntimeError(str(item['error']))
                for choice in item.get('choices', []):
                    delta = choice.get('delta', {})
                    c, r = delta.get('content') or '', delta.get('reasoning_content') or ''
                    if choice.get('finish_reason'):
                        finish = choice['finish_reason']
                    if c or r:
                        first = first or now
                        last = now
                        if r and first_reason is None:
                            first_reason = now
                        if c and first_content is None:
                            first_content = now
                    text.append(c)
                    reasoning.append(r)
                if item.get('usage'):
                    result['usage'] = item['usage']
                if item.get('timings'):
                    result['timings'] = item['timings']
    except Exception as exc:                                   # noqa: BLE001 - recorded in the result
        result['error'] = repr(exc)
    done.set()
    watcher.join(timeout=2)
    samples.append(snapshot())
    ended = time.monotonic()
    result['guard'] = guard or None
    result['finish_reason'] = finish
    result['content'] = ''.join(text)
    result['reasoning'] = ''.join(reasoning)
    result['answer_sha256'] = hashlib.sha256((result['reasoning'] + result['content']).encode()).hexdigest()
    result['content_sha256'] = hashlib.sha256(result['content'].encode()).hexdigest()
    rt = len(tok.encode(result['reasoning'], parse_special=True)) if result['reasoning'] else 0
    ct = len(tok.encode(result['content'], parse_special=True)) if result['content'] else 0
    out_tokens = (result.get('usage') or {}).get('completion_tokens') or (rt + ct)
    summary = dict(out=out_tokens, reasoning_tokens=rt, content_tokens=ct,
                   ttft=round(first - started, 2) if first else None,
                   wall=round(ended - started, 1))
    if first and last and last > first:
        summary['decode_tps'] = round((out_tokens - 1) / (last - first), 2)
    if first_reason and first_content and first_content > first_reason:
        summary['reasoning_tps'] = round(rt / (first_content - first_reason), 2)
    if first_content and last and last > first_content:
        summary['code_tps'] = round(ct / (last - first_content), 2)
    t = result.get('timings') or {}
    summary.update(prefill_tps=t.get('prompt_per_second'), engine_decode_tps=t.get('predicted_per_second'),
                   drafts=f"{t.get('draft_n_accepted')}/{t.get('draft_n')}" if t.get('draft_n') else None)
    if t.get('draft_n'):
        summary['draft_rate'] = round(t['draft_n_accepted'] / t['draft_n'], 3)
    b, e = samples[0], samples[-1]
    if 'nvme_read_bytes' in b and first:
        f = at(samples, first)
        summary['prefill_read_mb'] = round((f['nvme_read_bytes'] - b['nvme_read_bytes']) / 1e6, 1)
        if out_tokens > 1:
            dec = e['nvme_read_bytes'] - f['nvme_read_bytes']
            summary['decode_mb_per_tok'] = round(dec / (out_tokens - 1) / 1e6, 1)
            summary['total_mb_per_tok'] = round((e['nvme_read_bytes'] - b['nvme_read_bytes']) / out_tokens / 1e6, 1)
            if last and last > first:
                summary['decode_read_gbs'] = round(dec / (last - first) / 1e9, 2)
    summary['peak_gtt'] = max(s['gtt_used'] for s in samples)
    summary['min_available'] = min(s.get('MemAvailable', 0) for s in samples)
    summary['game'] = game_check(result['content'], finish)['valid']
    summary['answer_sha256'] = result['answer_sha256']
    result['summary'] = summary
    result['game'] = game_check(result['content'], finish)
    result['samples'] = samples
    for name in ('engine', 'server'):
        path = LOGDIR / (name + '.log')
        if path.exists():
            with path.open('rb') as log:
                log.seek(offsets[name])
                chunk = log.read().decode(errors='replace')
            (OUT / f'{args.label}.{name}.log').write_text(chunk)
            if name == 'engine':
                result['engine_lines'] = engine_lines(chunk)
                result['kv_overflow'] = 'OVERFLOW (too few resident cells)' in chunk
    target.write_text(json.dumps(result, indent=1) + '\n')
    (OUT / f'{args.label}.content.txt').write_text(result['reasoning'] + '\n=====\n' + result['content'])
    print(json.dumps(dict(label=args.label, fixture=args.fixture, prompt_tokens=prompt_tokens,
                          error=result['error'], guard=result['guard'], finish=finish, **summary), indent=1))
    return 1 if result['error'] or result['guard'] else 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('label')
    ap.add_argument('--fixture', choices=['short', 'reason', *SIZES], default='short')
    ap.add_argument('--tokens', type=int, default=2000)
    ap.add_argument('--timeout', type=int, default=150)
    ap.add_argument('--greedy', action='store_true', help='temperature 0 only (the 8 Nov app-greedy-medium profile)')
    ap.add_argument('--seed', type=int, help='fixed sampling seed (default: the app\'s -1, a new seed per request)')
    ap.add_argument('--extra', help='JSON merged into the request (e.g. a strata_tune field)')
    ap.add_argument('--min-available-mib', type=int, default=512)
    ap.add_argument('--gtt-margin-mib', type=int, default=512)
    ap.add_argument('--api-key', default=os.environ.get('STRATA_API_KEY', ''),
                    help='key for /v1/* when the server was started with one (or $STRATA_API_KEY)')
    _args = ap.parse_args()
    API_KEY = _args.api_key or ''
    sys.exit(run(_args))
