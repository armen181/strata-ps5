#!/usr/bin/env python3
"""Local test of the spec-06 server patch (no GPU, no engine, no console).

  test_serve_turns.py OVERLAY_ROOT      # a tree made by: serve_turns_patch.py overlay <ffa80d7 tree> OVERLAY_ROOT

Uses the server's own ByteTokenizer (one id per byte; <|im_start|> etc. are single ids) and the repo's
serve/chat_template.jinja, with a fake engine that records what it is sent. Checks:
  1. both modes off: turn_tap() is None and prepare() gives the plain encoding;
  2. mode C: TurnTap passes chunks through unchanged and notes content/finish; turn_close_ids() is a PREFIX of the
     next turn's prompt ids (the property the engine's live-session match needs); the close thread sends one
     prefill-only request with exactly those ids and releases the FIFO;
  3. mode C is skipped for thinking off, a length finish, tool calls and empty content;
  4. mode K: the next turn's ids are the last request's ids + its generated ids (stop token left out) + the new
     turn, and the history check refuses a changed history or another reasoning effort.
"""
import os
from pathlib import Path
import sys
import threading
import time


def main(root):
    sys.path.insert(0, str(Path(root) / 'tools'))
    sys.path.insert(0, str(root))
    try:
        import regex  # noqa: F401 - strata_tokenizer's BPE needs it; the ByteTokenizer used here does not
    except ImportError:
        import re
        sys.modules['regex'] = re
    import serve.server as S
    from serve.frontend import ChatTemplate

    class FakeEngine:
        batch, split_engine, max_context = 0, False, 131072

        def __init__(self):
            self.calls, self.last = [], {}

        def alive(self):
            return True

        def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
            self.calls.append(dict(ids=list(ids), max_new=max_new, prefill_only=prefill_only))
            self.last = {'reused': 7, 'prompt_read': len(ids) - 8}
            yield None
            return

    tok = S.ByteTokenizer()
    eng = FakeEngine()
    svc = S.Service(eng, tok, ChatTemplate(Path(root) / 'serve/chat_template.jinja'))
    svc.loaded = lambda: True
    sysmsg = {'role': 'system', 'content': 'You are Strata.'}
    u1 = {'role': 'user', 'content': 'Read this: AMBER-9174. What is the marker?'}
    a1 = 'The marker is AMBER-9174.'
    u2 = {'role': 'user', 'content': 'And the shelf of record 12?'}
    kw = {'reasoning_effort': 'medium'}
    ok = True

    def check(cond, what):
        nonlocal ok
        print(('ok   ' if cond else 'FAIL ') + what)
        ok = ok and bool(cond)

    # 1. off
    for v in ('STRATA_TURN_CLOSE', 'STRATA_KEEP_REASONING'):
        os.environ.pop(v, None)
    check(svc.turn_tap(iter([]), [sysmsg, u1], None, kw, True, False, {}) is None, 'mode C off: turn_tap is None')
    plain = svc.encode_prompt([sysmsg, u1], None, kw)
    ids, thinking, _ = svc.prepare([sysmsg, u1], None, dict(kw), 64, req={})
    check(ids == plain and thinking, 'modes off: prepare() gives the plain encoding')

    # 2. mode C
    os.environ['STRATA_TURN_CLOSE'] = '1'
    chunks = [None, {'choices': [{'delta': {'reasoning_content': 'think'}}]},
              {'choices': [{'delta': {'content': 'The marker '}}]},
              {'choices': [{'delta': {'content': 'is AMBER-9174.'}, 'finish_reason': None}]},
              {'choices': [{'delta': {}, 'finish_reason': 'stop'}], 'usage': {}}]
    tap = svc.turn_tap(iter(chunks), [sysmsg, u1], None, kw, True, False, {})
    out = list(tap)
    check(out == chunks, 'TurnTap passes every chunk through unchanged')
    check(''.join(tap.content) == a1 and tap.finish == 'stop' and not tap.calls, 'TurnTap notes content and finish')
    close_ids = svc.turn_close_ids([sysmsg, u1], None, kw, a1)
    nxt = svc.encode_prompt([sysmsg, u1, {'role': 'assistant', 'content': a1}, u2], None, kw)
    held = close_ids[:-1]                                   # what the engine keeps: a prefill-only read stops at n - 1
    check(close_ids is not None and nxt[:len(held)] == held,
          f'the held close ids ({len(held)}) are a prefix of the next turn ({len(nxt)})')
    check(tok.decode(held).endswith('<|im_end|>\n') and nxt[len(held)] == tok.encode('<|im_start|>', parse_special=True)[0],
          'the held ids end the closed turn; the next turn goes on with <|im_start|>')
    im_start = tok.encode('<|im_start|>', parse_special=True)[0]
    first = svc.encode_prompt([sysmsg, u1], None, kw)
    check(close_ids[-1] != im_start and im_start not in close_ids[len(first) - 1:],
          'no turn boundary after the first prompt: the close saves no checkpoint (generate.cpp:17425-17428)')
    lcp = next((i for i, (a, b) in enumerate(zip(first, close_ids)) if a != b), min(len(first), len(close_ids)))
    check(lcp >= len(first) - 2, f'the close shares the first prompt up to its last tokens (common {lcp} of {len(first)})')
    tap.done()
    t0 = time.monotonic()
    while not eng.calls and time.monotonic() - t0 < 5:
        time.sleep(0.05)
    time.sleep(0.2)
    check(len(eng.calls) == 1 and eng.calls[0]['prefill_only'] and eng.calls[0]['max_new'] == 0
          and eng.calls[0]['ids'] == close_ids, 'the close sends one GEN 0 prefill=1 with those ids')
    check(svc.fifo.acquire(timeout=1.0), 'the close released the FIFO')
    svc.fifo.release()
    for what, args in (('thinking off', dict(thinking=False, finish='stop', content=a1, calls=False)),
                       ('finish length', dict(thinking=True, finish='length', content=a1, calls=False)),
                       ('tool calls', dict(thinking=True, finish='stop', content=a1, calls=True)),
                       ('empty content', dict(thinking=True, finish='stop', content='  ', calls=False))):
        n0 = len(eng.calls)
        t = S.TurnTap(svc, iter([]), [sysmsg, u1], None, kw, args['thinking'], False, {})
        t.content, t.finish, t.calls = [args['content']], args['finish'], args['calls']
        t.done()
        time.sleep(0.2)
        check(len(eng.calls) == n0, f'no close for {what}')

    # 3. mode K
    os.environ.pop('STRATA_TURN_CLOSE', None)
    os.environ['STRATA_KEEP_REASONING'] = '1'
    check(svc.turn_tap(iter([]), [sysmsg, u1], None, kw, True, False, {}) is None, 'mode K: no close')
    ids1, _, _ = svc.prepare([sysmsg, u1], None, dict(kw), 64, req={})
    gen = tok.encode('Let me look. The marker is in the first line.\n</think>\n\n' + a1, parse_special=True)
    stop = tok.encode('<|im_end|>', parse_special=True)
    svc.keep_turn(ids1, gen + stop, 'stop', 1, 0, True, None)
    check(svc.kept_turn is not None and svc.kept_turn['content'] == a1, 'mode K keeps the reply')
    ids2, _, _ = svc.prepare([sysmsg, u1, {'role': 'assistant', 'content': a1}, u2], None, dict(kw), 64, req={})
    check(ids2[:len(ids1) + len(gen)] == ids1 + gen, 'mode K: the next turn starts with prompt + generated ids')
    tail = tok.decode(ids2[len(ids1) + len(gen):])
    check(tail.startswith('<|im_end|>\n<|im_start|>user\nAnd the shelf') and tail.endswith('<|im_start|>assistant\n<think>\n'),
          f'mode K tail: {tail!r}')
    svc.keep_turn(ids1, gen + stop, 'stop', 1, 0, True, None)        # (prepare() stored the signature again)
    svc.prepare([sysmsg, u1], None, dict(kw), 64, req={})            # same history, sets the signature
    svc.keep_turn(ids1, gen + stop, 'stop', 1, 0, True, None)
    ids3, _, _ = svc.prepare([sysmsg, {'role': 'user', 'content': 'Another question.'},
                              {'role': 'assistant', 'content': a1}, u2], None, dict(kw), 64, req={})
    check(ids3 == svc.encode_prompt([sysmsg, {'role': 'user', 'content': 'Another question.'},
                                     {'role': 'assistant', 'content': a1}, u2], None, kw),
          'mode K refuses another history')
    svc.prepare([sysmsg, u1], None, dict(kw), 64, req={})
    svc.keep_turn(ids1, gen + stop, 'stop', 1, 0, True, None)
    hi = {'reasoning_effort': 'xhigh'}
    ids4, _, _ = svc.prepare([sysmsg, u1, {'role': 'assistant', 'content': a1}, u2], None, dict(hi), 64, req={})
    check(ids4 == svc.encode_prompt([sysmsg, u1, {'role': 'assistant', 'content': a1}, u2], None, hi),
          'mode K refuses another reasoning effort')
    os.environ.pop('STRATA_KEEP_REASONING', None)
    print('ALL OK' if ok else 'SOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1]).resolve()))
