#!/usr/bin/env python3
"""Follow-up turns: time to first token and reused prompt tokens per turn (round-2 spec 06, 11 Nov 2026).

A chat of N turns (default 3) against http://127.0.0.1:8080, sent the way the server's web page sends it: the
history goes back with each assistant turn's content only (no reasoning_content, serve/web/app.js:1069-1080), the
app sampling of q38_quick_check.py, thinking on (reasoning_effort medium by default). Turn 1 is an archive of
records of the size of a quick_check fixture (p2k ... p32k) with a short question; turns 2.. ask short questions
about it. Between turns the script waits --think-s seconds (a person reading the answer; the turn close of spec 06
runs then).

  q38_turns_check.py LABEL [--fixture p8k] [--turns 3] [--think-s 20] [--tokens 1000] [--seed 7]
                           [--effort medium] [--history web|reasoning] [--system app|none] [--regenerate] [--greedy]
  q38_turns_check.py LABEL --replay EARLIER.json --replay-turn 2    # that turn's request alone (a cold reference)

Per turn it records: the client's time to first token (first reasoning or content delta), the server's timings
(cache_n = prompt tokens the engine reused, prompt_n = read, prompt_ms), the finish, the answer check, NVMe MB read
before the first token, the RAM floor, and the engine and server log lines of the turn and of the idle time
before it (the turn close, the 'strata turn:' lines of STRATA_PS5_TURN_TRACE=1, the 'strata trace:' lines of
STRATA_TRACE=1). With the tokenizer tree present it also renders every turn locally and prints what the engine can
reuse at best: today (the turn checkpoint of the previous prompt), with STRATA_PS5_TURN_FOLD=1 (its end), and with
the turn close (the whole rendered history).

Writes OUT/turns/LABEL.json (OUT of q38_quick_check.py) and prints one summary. Exit 1 on an error or a guard stop.
Run it with the server started (best6 or a spec-06 config) and the bench lock held:
  flock -w 900 /data/bench/bench.lock python3 q38_turns_check.py T06-BASE --fixture p8k
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

HERE = Path(__file__).resolve().parent
for where in (HERE, Path('/data/build/q38-iq3s-rebuild-20261110')):
    if (where / 'q38_quick_check.py').exists():
        sys.path.insert(0, str(where))
        break
import q38_quick_check as Q  # noqa: E402  (fixtures, sampling, system prompt, snapshots, tokenizer)

OUT = Q.OUT / 'turns'
URL = Q.URL
MODEL = 'qwen3.8-flash-next-iq3_s-ps5'
MARKER = 'AMBER-9174'
# turn k asks QUESTIONS[k - 1]; each answer must contain the strings in EXPECT[k - 1] (record i is on shelf i % 97)
QUESTIONS = [
    'Your task: in one or two sentences, give the archive marker and the shelf of record 42.',
    'Which shelf holds record 77? Answer in one sentence.',
    'And record 5: which shelf is it on? Answer in one sentence.',
    'How many shelves do the records use at most, judging by the shelf numbers? Answer in one sentence.',
    'Repeat the archive marker. Answer with the marker only.',
]
EXPECT = [[MARKER, '42'], ['77'], ['5'], [], [MARKER]]
NONE_BODY = ('The archive marker is AMBER-9174. Record 5 is on shelf 5. Record 42 is on shelf 42. '
             'Record 77 is on shelf 77.\n')


def turn1_content(name, tok, template, system, effort):
    """The first user message: the quick_check archive cut to the fixture size (rendered tokens), then QUESTIONS[0]."""
    question = QUESTIONS[0]
    if name == 'none':
        return NONE_BODY + question
    target = Q.SIZES[name]
    body = ''.join(f'Record {i}: shelf {i % 97}; the box label is unchanged and the archive remains in order.\n'
                   for i in range(40000))
    if tok is None:                                   # no tokenizer: about 21.5 characters per token (p8k: ~176 KB)
        return f'The archive marker is {MARKER}. Reference records follow.\n' + body[:int(target * 21.5)] + \
            '\nEnd of reference records. ' + question
    body_ids = tok.encode(body, parse_special=False)
    n = target
    for _ in range(40):
        content = (f'The archive marker is {MARKER}. Reference records follow.\n' + tok.decode(body_ids[:n]) +
                   '\nEnd of reference records. ' + question)
        got = len(render_ids(tok, template, system, [{'role': 'user', 'content': content}], effort, True))
        if target <= got <= target + 8:
            return content
        n += target - got
    raise RuntimeError(f'fixture {name} did not converge')


def render_ids(tok, template, system, messages, effort, gen_prompt):
    msgs = ([{'role': 'system', 'content': system}] if system else []) + messages
    kw = {} if effort is None else ({'enable_thinking': False} if effort == 'none' else
                                    {'reasoning_effort': {'high': 'xhigh'}.get(effort, effort)})
    text = template.render(msgs, tools=None, add_generation_prompt=gen_prompt, **kw)
    return tok.encode(text, parse_special=True)


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def log_chunk(name, start):
    path = Q.LOGDIR / (name + '.log')
    if not path.exists():
        return '', 0
    with path.open('rb') as f:
        f.seek(start)
        data = f.read()
    return data.decode(errors='replace'), start + len(data)


def log_size(name):
    path = Q.LOGDIR / (name + '.log')
    return path.stat().st_size if path.exists() else 0


KEEP = ('strata serve: prompt', 'strata prefill timing:', 'strata prefill: layer-major', 'strata turn:',
        'strata trace: read', 'strata trace: checkpoint', 'strata trace: refilled', 'strata trace: turn fold',
        'strata trace: r0', 'strata trace: request', 'strata trace: prompt', 'PS5 prompt workspace',
        'PS5 mapped hot extension', 'strata PS5', 'conversation cache', 'restored', '[strata] turn close',
        '[strata] keep reasoning', '[strata] done:', 'ERR', 'error', 'Error')


def keep_lines(text):
    return [line for line in text.splitlines() if any(k in line for k in KEEP)][-80:]


def one_turn(args, messages, seed, label):
    """One streamed request; returns its record (ttft, timings, texts, samples)."""
    sampling = dict(temperature=0) if args.greedy else dict(Q.APP_SAMPLING)
    payload = dict(model=MODEL, max_tokens=args.tokens, stream=True, stream_options=dict(include_usage=True),
                   messages=messages, **sampling)
    if args.effort == 'none':
        payload['reasoning_effort'] = 'none'
    else:
        payload['reasoning_effort'] = args.effort
    if not args.greedy and seed is not None:
        payload['seed'] = seed
    samples, guard, done = [Q.snapshot()], {}, threading.Event()

    def watch():
        while not done.wait(0.5):
            s = Q.snapshot()
            samples.append(s)
            reason = None
            if s.get('MemAvailable', 1 << 40) < args.min_available_mib * 2**20:
                reason = f"MemAvailable {s['MemAvailable']}"
            if s['gtt_total'] and s['gtt_used'] > s['gtt_total'] - args.gtt_margin_mib * 2**20:
                reason = f"GTT {s['gtt_used']}/{s['gtt_total']}"
            if reason and not guard:
                guard['reason'] = reason
                subprocess.run([sys.executable, str(Q.SERVE), 'stop'], check=False)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    rec = dict(label=label, seed=payload.get('seed'), error=None)
    reasoning, text = [], []
    started = time.monotonic()
    first = first_content = last = None
    finish = None
    try:
        req = urllib.request.Request(URL + '/v1/chat/completions', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=args.timeout) as response:
            for raw in response:
                now = time.monotonic()
                if now - started > args.timeout:
                    rec['error'] = f'timeout {args.timeout} s (request closed)'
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
                        if c and first_content is None:
                            first_content = now
                    text.append(c)
                    reasoning.append(r)
                if item.get('usage'):
                    rec['usage'] = item['usage']
                if item.get('timings'):
                    rec['timings'] = item['timings']
    except Exception as exc:                                   # noqa: BLE001 - recorded in the result
        rec['error'] = repr(exc)
    done.set()
    watcher.join(timeout=2)
    samples.append(Q.snapshot())
    rec.update(guard=guard or None, finish=finish, content=''.join(text), reasoning=''.join(reasoning),
               answer_sha256=hashlib.sha256((''.join(reasoning) + ''.join(text)).encode()).hexdigest(),
               ttft=round(first - started, 3) if first else None,
               first_content_s=round(first_content - started, 3) if first_content else None,
               wall=round(time.monotonic() - started, 2))
    t = rec.get('timings') or {}
    rec['cache_n'], rec['prompt_n'], rec['prompt_ms'] = t.get('cache_n'), t.get('prompt_n'), t.get('prompt_ms')
    rec['decode_tps'] = t.get('predicted_per_second')
    b, e = samples[0], samples[-1]
    if 'nvme_read_bytes' in b and first:
        f = Q.at(samples, first)
        rec['prompt_read_mb'] = round((f['nvme_read_bytes'] - b['nvme_read_bytes']) / 1e6, 1)
        rec['turn_read_mb'] = round((e['nvme_read_bytes'] - b['nvme_read_bytes']) / 1e6, 1)
    rec['min_available'] = min(s.get('MemAvailable', 0) for s in samples)
    rec['peak_gtt'] = max(s['gtt_used'] for s in samples)
    rec['samples'] = samples
    return rec


def replay(args):
    """--replay FILE --replay-turn K: turn K's request of an earlier run, alone (a cold read on a fresh server: the
    reference for the follow-up fidelity check, spec 06 section 7.2)."""
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / (args.label + '.json')
    assert not target.exists(), f'{target} exists'
    src = Path(args.replay) if Path(args.replay).is_absolute() else OUT / args.replay
    old = json.loads(src.read_text())
    for key in ('effort', 'greedy', 'tokens'):            # the request exactly as the earlier run sent it
        setattr(args, key, old['args'][key])
    turn = next(t for t in old['turns'] if t['turn'] == args.replay_turn and not t['regenerate'])
    rec = one_turn(args, turn['messages'], turn['seed'], f'{args.label}-replay-t{args.replay_turn}')
    rec.update(turn=args.replay_turn, regenerate=False, replay_of=str(src), messages=turn['messages'])
    target.write_text(json.dumps(dict(label=args.label, replay=str(src), turns=[rec]), indent=1) + '\n')
    print(json.dumps(dict(label=args.label, replay_turn=args.replay_turn, ttft=rec['ttft'], cache_n=rec['cache_n'],
                          prompt_n=rec['prompt_n'], same_content=rec['content'] == turn['content'],
                          error=rec['error']), indent=1))
    return 1 if rec['error'] or rec['guard'] else 0


def run(args):
    if args.replay:
        return replay(args)
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / (args.label + '.json')
    assert not target.exists(), f'{target} exists'
    assert 1 <= args.turns <= len(QUESTIONS), f'--turns 1..{len(QUESTIONS)}'
    try:
        tok, template = Q.tokenizer()
    except Exception as exc:                                   # noqa: BLE001 - the local analysis is optional
        print(f'no local tokenizer ({exc!r}): the reuse expectations are skipped', file=sys.stderr)
        tok = template = None
    system = Q.SYSTEM if args.system == 'app' else None
    effort = args.effort
    content1 = turn1_content(args.fixture, tok, template, system, effort)
    result = dict(label=args.label, fixture=args.fixture, turns=[], idle=[], args=vars(args),
                  content1_sha256=hashlib.sha256(content1.encode()).hexdigest())
    history = [{'role': 'user', 'content': content1}]
    offsets = {name: log_size(name) for name in ('engine', 'server')}
    prev_ids = None
    plan = [(k, QUESTIONS[k - 1]) for k in range(1, args.turns + 1)]
    if args.regenerate:
        plan.append((args.turns, None))                    # the last turn's request again (a regenerate)
    failed = False
    for i, (k, question) in enumerate(plan):
        if i > 0:
            time.sleep(args.think_s)
        idle = {name: log_chunk(name, offsets[name]) for name in ('engine', 'server')}
        offsets = {name: idle[name][1] for name in idle}
        result['idle'].append(dict(before_turn=i + 1, engine=keep_lines(idle['engine'][0]),
                                   server=keep_lines(idle['server'][0])))
        if question is not None and k > 1:
            history.append({'role': 'user', 'content': question})
        if question is None:                               # a regenerate: the last request again, as it was sent
            history = list(last_history)
        last_history = list(history)
        messages = ([{'role': 'system', 'content': system}] if system else []) + history
        seed = None if args.seed is None else args.seed + k - 1
        rec = one_turn(args, messages, seed, f'{args.label}-t{i + 1}')
        rec.update(turn=k, regenerate=question is None, think_s=args.think_s if i > 0 else 0, messages=messages)
        logs = {name: log_chunk(name, offsets[name]) for name in ('engine', 'server')}
        offsets = {name: logs[name][1] for name in logs}
        rec['engine_lines'] = keep_lines(logs['engine'][0])
        rec['server_lines'] = keep_lines(logs['server'][0])
        (OUT / f'{args.label}.t{i + 1}.engine.log').write_text(logs['engine'][0])
        want = EXPECT[k - 1] if k - 1 < len(EXPECT) else []
        rec['answer_ok'] = bool(rec['content'].strip()) and all(w in rec['content'] for w in want)
        if tok is not None:
            ids = render_ids(tok, template, system, history, effort, True)
            rec['prompt_tokens_local'] = len(ids)
            rec['content_tokens'] = len(tok.encode(rec['content'], parse_special=True)) if rec['content'] else 0
            rec['reasoning_tokens'] = len(tok.encode(rec['reasoning'], parse_special=True)) if rec['reasoning'] else 0
            if prev_ids is not None:
                common = lcp(ids, prev_ids)
                im_start = tok.encode('<|im_start|>', parse_special=True)[0]
                turn_at = max(j for j, t in enumerate(prev_ids) if t == im_start)   # the engine's turn checkpoint
                closed = render_ids(tok, template, system, history[:-1], effort, False) if question is not None else []
                rec['expect'] = dict(
                    common_with_previous_prompt=common,
                    today=turn_at if common >= turn_at else None,                                # generate.cpp:17425
                    fold=len(prev_ids) - 1 if common >= len(prev_ids) - 1 else None,            # turn-fold: its end
                    close=len(closed) if closed and lcp(ids, closed) == len(closed) else None)  # the closed turn
            prev_ids = ids
        result['turns'].append(rec)
        if question is not None:
            reply = {'role': 'assistant', 'content': rec['content']}
            if args.history == 'reasoning' and rec['reasoning']:
                reply['reasoning_content'] = rec['reasoning']
            history.append(reply)
        if rec['error'] or rec['guard']:
            failed = True
            break
    tail = {name: log_chunk(name, offsets[name]) for name in ('engine', 'server')}
    result['idle'].append(dict(before_turn=None, engine=keep_lines(tail['engine'][0]),
                               server=keep_lines(tail['server'][0])))
    target.write_text(json.dumps(result, indent=1) + '\n')
    rows = []
    for r in result['turns']:
        rows.append(dict(turn=r['turn'], regen=r['regenerate'], ttft=r['ttft'], cache_n=r['cache_n'],
                         prompt_n=r['prompt_n'], prompt_ms=r['prompt_ms'], prompt_tokens=(r.get('usage') or {}).get(
                             'prompt_tokens'), expect=r.get('expect'), finish=r['finish'], answer_ok=r['answer_ok'],
                         content_tokens=r.get('content_tokens'), reasoning_tokens=r.get('reasoning_tokens'),
                         decode_tps=r['decode_tps'], prompt_read_mb=r.get('prompt_read_mb'),
                         min_available_mib=r['min_available'] >> 20, error=r['error'], guard=r['guard']))
    closes = [line for idle in result['idle'] for line in idle['server'] if 'turn close' in line]
    print(json.dumps(dict(label=args.label, fixture=args.fixture, think_s=args.think_s, history=args.history,
                          turns=rows, turn_close=closes), indent=1))
    return 1 if failed else 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('label')
    ap.add_argument('--fixture', choices=['none', *Q.SIZES], default='p8k')
    ap.add_argument('--turns', type=int, default=3)
    ap.add_argument('--think-s', type=float, default=20.0, help='pause between turns (a person reading the answer)')
    ap.add_argument('--tokens', type=int, default=1000, help='max_tokens per turn (below 1024: no thinking budget)')
    ap.add_argument('--seed', type=int, default=7, help='turn k uses seed + k - 1')
    ap.add_argument('--greedy', action='store_true', help='temperature 0 (for fidelity runs)')
    ap.add_argument('--effort', default='medium', choices=['none', 'low', 'medium', 'high'])
    ap.add_argument('--history', default='web', choices=['web', 'reasoning'],
                    help="web: assistant content only (the server's web page); reasoning: reasoning_content too")
    ap.add_argument('--system', default='app', choices=['app', 'none'],
                    help='app: the quick_check app system prompt; none: no system message (the web page)')
    ap.add_argument('--regenerate', action='store_true', help="send the last turn's request again at the end")
    ap.add_argument('--replay', help='an earlier result (OUT/turns/NAME.json or a path): send one of its turns alone')
    ap.add_argument('--replay-turn', type=int, default=2, help='the turn --replay sends (default 2)')
    ap.add_argument('--timeout', type=int, default=400)
    ap.add_argument('--min-available-mib', type=int, default=512)
    ap.add_argument('--gtt-margin-mib', type=int, default=512)
    sys.exit(run(ap.parse_args()))
