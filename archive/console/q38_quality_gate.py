#!/usr/bin/env python3
"""Quick quality gate for speed experiments on the PS5 Qwen3.8-Flash-Next IQ3_S server.

A speed-up that changes the model's output (route tail skip 5 or 4 instead of 6,
expert caps per verify window, STRATA_SPEC_PROB, --spec-split, ...) is kept only
when this gate shows no quality drop against the control. Tasks, budgets, the
rules and their noise: investigations-2026-11-10/12-quality-gate.md.

  q38_quality_gate.py LABEL [--tasks LIST] [--seeds 1,2] [--out DIR] [--note TEXT]
  q38_quality_gate.py --compare CONTROL.json CANDIDATE.json
  q38_quality_gate.py --compare A1.json,A2.json B1.json,B2.json   # re-runs, pooled
  q38_quality_gate.py --show RUN.json                              # score again, print

Protocol: start the server with the config, run the gate as its first request,
with the same tasks, seeds and budgets for every config. Run the control twice
once (control-1, control-2) to see what is reproducible on this setup.

--tasks: the default is bolts,tank,race,json,code,train,game; 'all' adds crates
and tickets; 'sampled' is every short default task sampled (the second pass
after a WARN). A list replaces the default (bolts,code); +x and -x edit it
(-game, +crates). A ':s' or ':g' suffix runs a task sampled or greedy (bolts:s).
Greedy items send temperature 0 only. Sampled items send the app's sampling with
each seed of --seeds; the long game uses only the first seed.

The request is the app's (q38_quick_check.py): its system prompt, reasoning_effort
medium (thinking on), streaming with usage. Every answer, thinking included, is
kept in OUT/LABEL.json; --compare and --show score again from the saved text, so
a PC with node also checks the game's JavaScript. Python 3 standard library only.

Exit codes: a run 0 (all items ran), 1 (request errors, or stopped), 2 (no server).
--compare 0 (PASS or IDENTICAL), 1 (FAIL), 2 (WARN), 3 (INCOMPLETE).
"""
import argparse
import ast
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

VERSION = 1                       # bump when a prompt, an expected answer or a budget changes
URL = 'http://127.0.0.1:8080'
API_KEY = ''                     # --api-key / $STRATA_API_KEY: sent as Authorization: Bearer
MODEL = 'qwen3.8-flash-next-iq3_s-ps5'
OUT = Path('/data/build/q38-iq3s-rebuild-20261110/quality')
SERVE = Path(__file__).resolve().with_name('q38_serve_v2.py')      # its 'stop' is the memory guard's action
STATE = Path('/data/models/q38-iq3s-tune6-server/state.json')    # q38_serve_v2.py writes the config path here

SYSTEM = ('You are Strata, a local inference assistant running entirely on this computer.\n'
          'Answer plainly and briefly. Use only tools actually offered to you. Ask for file content when no file tool is available.\n'
          'Say when you do not know. Never claim to have done something you have not done.')
GREEDY = dict(temperature=0)                                       # greedy is temperature 0 only
APP_SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=40, repeat_penalty=1.05,
                    experimental_speed_projection=True)            # + a fixed seed per item
WRAP_UP = 'I have thought about this long enough; time to give my answer.'   # serve/server.py REASONING_WRAP_UP

# ------------------------------------------------------------------------------------------------ the tasks
NUMBER = ' End your reply with a last line in exactly this form: ANSWER: <number>'
CLOCK = ' End your reply with a last line in exactly this form: ANSWER: HH:MM'
# Tune6 quality.py 'firstindex' (passed 1004 cases with thinking off), unchanged
FIRST_INDEX = ('Write a Python first_index(a, x) function. a is a sorted list of integers. Return the index '
               'of the first occurrence of x, or -1 if absent. Handle empty input and duplicates. Never '
               'mutate a. Use O(log n) time and O(1) extra space, without imports or slicing. Output only '
               'one fenced Python code block with the complete function; no tests or prose.')
# q38_quick_check.py SHORT (146 prompt tokens): the app-shaped Snake request of the 7-10 Nov speed runs
GAME = ('I need a small browser game for a demo. Write a complete, playable Snake game in a single HTML file. '
        'Use a canvas, arrow-key/WASD controls, food, score, game-over and restart. No external libraries, no '
        'build step. Output the full HTML/CSS/JS code. Keep it in one file and make it work offline.')
GAME_SHA = '3eba01c8d3a8656c48adce24609ea38dc747b323f922fb4d7b2071d718cd5280'

TASKS = [
    # Arithmetic in three steps (17*24 + 23*18 - 47*13). With thinking off the model said 35 (Tune6 jsoncalc).
    dict(id='bolts', kind='number', mode='greedy', budget=900, default=True, expect=211,
         prompt='A workshop gets 17 boxes of 24 bolts on Monday and 23 boxes of 18 bolts on Tuesday. It uses '
                '47 bolts for each of 13 repairs. How many bolts are left?' + NUMBER),
    # Rates with fractions: 1/12 + 1/6 - 1/8 = 1/8 of the tank per hour.
    dict(id='tank', kind='number', mode='greedy', budget=900, default=True, expect=8,
         prompt='Pipe A fills an empty tank in 12 hours and pipe B fills it in 6 hours. A drain empties a full '
                'tank in 8 hours. Pipe A, pipe B and the drain are all opened at the same time on the empty tank. '
                'How many hours does it take to fill the tank?' + NUMBER),
    # Deduction with one solution: Dev 1, Cai 2, Ava 3, Ben 4, Eli 5.
    dict(id='race', kind='number', mode='greedy', budget=1000, default=True, expect=1,
         prompt='Five runners, Ava, Ben, Cai, Dev and Eli, finish a race with no ties. Ben finishes right after '
                'Ava. Cai finishes before Ava but is not first. Eli finishes last. In which place (1 to 5) does '
                'Dev finish?' + NUMBER),
    # Exact output format, three small computations.
    dict(id='json', kind='json', mode='greedy', budget=600, default=True,
         expect={'word': 'atarts', 'evens': [2, 4, 6, 8, 10, 12], 'total': 42},
         prompt='Return only a JSON object, with no Markdown and no other text. It must have exactly three keys: '
                '"word" (the word strata spelled backwards, in lower case), "evens" (the list of the even numbers '
                'from 2 to 12, both included, in increasing order) and "total" (the sum of those even numbers).'),
    # Code that is run: 1004 cases (the Tune6 cases), no mutation, and O(log n) reads of a counting list.
    dict(id='code', kind='code', mode='greedy', budget=1200, default=True, expect='first_index', prompt=FIRST_INDEX),
    # Clock arithmetic past midnight, sampled with each seed: 21:47 + 3:38 = 01:25.
    dict(id='train', kind='clock', mode='sampled', budget=900, default=True, expect='01:25',
         prompt='A night train leaves at 21:47 and the trip takes 3 hours and 38 minutes. At what time does it '
                'arrive? Use the 24-hour clock.' + CLOCK),
    # The app's Snake request: the only long answer. It rarely ends inside the budget, so the first
    # 1400 tokens are checked for structure and health; a finished game is checked whole.
    dict(id='game', kind='game', mode='sampled', budget=1400, default=True, first_seed_only=True, expect=None,
         prompt=GAME),
    # Extras (--tasks +crates,+tickets or all): two more arithmetic problems.
    dict(id='crates', kind='number', mode='greedy', budget=900, default=False, expect=871,
         prompt='A warehouse holds 1,284 crates. Every day for 19 days it ships out 37 crates. In the same period '
                'it receives two deliveries of 145 crates each. How many crates does it hold at the end?' + NUMBER),
    dict(id='tickets', kind='number', mode='greedy', budget=900, default=False, expect=1038,
         prompt='A school play sells 214 adult tickets at 9 dollars and 167 child tickets at 6 dollars. The hall '
                'costs 1,250 dollars and the band costs 640 dollars. What is the profit in dollars?' + NUMBER),
]
TASK = {t['id']: t for t in TASKS}
assert hashlib.sha256(GAME.encode()).hexdigest() == GAME_SHA, 'the game prompt changed'


def sha256(text):
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


# ------------------------------------------------------------------------------------------------ broken text
CJK = re.compile('[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]')
SPECIAL = ('<think>', '</think>', '<|im_start|>', '<|im_end|>', '<|endoftext|>')


def tail_loop(text, max_period=400, min_span=240):
    """(period, span) when the text ends in an exact repetition over at least min_span characters."""
    for period in range(1, max_period + 1):
        span = max(3 * period, min_span)
        if span > len(text):
            break
        tail = text[-span:]
        if tail[period:] == tail[:-period]:
            return period, span
    return None


def repeat_share(text, n=12, times=3):
    """The share of words that sit inside n-word passages occurring `times` times or more."""
    words = text.split()
    if len(words) < 10 * n:
        return 0.0
    keys = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    counts = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    covered = bytearray(len(words))
    for i, key in enumerate(keys):
        if counts[key] >= times:
            covered[i:i + n] = b'\x01' * n
    return sum(covered) / len(words)


def broken_text(text):
    """Signs of a broken model in one text (the thinking or the answer); an empty list when none.
    On 325 saved Qwen3.8 IQ3_S answers (6-8 Nov) these fire on 2 of 69 sampled games, both real loops,
    and on none of the other 256 (greedy games, prose and code); the highest thinking repeat share was 12%."""
    found = []
    if not text:
        return found
    run = re.search(r'!{16,}', text)          # token 0 is "!": NaN logits answer "!!!!" forever
    if run:
        found.append(f'{len(run.group())} "!" in a row')
    for run in re.finditer(r'(\S)\1{63,}', text):
        if run.group(1) not in '!-=_*#~/+.':
            found.append(f'{len(run.group())} "{run.group(1)}" in a row')
            break
    loop = tail_loop(text)
    if loop:
        found.append(f'ends in a loop ({loop[0]}-character pattern over the last {loop[1]} characters)')
    share = repeat_share(text)
    if share >= 0.5:
        found.append(f'{share:.0%} of the words sit in 12-word passages repeated 3+ times')
    bad = text.count('\ufffd')
    if bad >= 3:
        found.append(f'{bad} broken characters (U+FFFD)')
    cjk = len(CJK.findall(text))
    if cjk >= 20 and cjk >= 0.02 * len(text):
        found.append(f'{cjk} CJK characters in an English task')
    return found


def health(item):
    """(hard, end, soft): broken text; no answer or no end; the server cut the thinking."""
    hard = ['thinking: ' + f for f in broken_text(item['reasoning'])]
    hard += ['answer: ' + f for f in broken_text(item['content'])]
    leaks = [s for s in SPECIAL if s in item['content']] + [s for s in SPECIAL[2:] if s in item['reasoning']]
    if leaks:
        hard.append('template text in the output: ' + ', '.join(leaks))
    end = []
    if not item['content'].strip():
        still = item['finish'] == 'length' and item['reasoning']
        end.append('no answer' + (' (still thinking at the budget)' if still else ''))
    if item['finish'] != 'stop' and not (item['kind'] == 'game' and item['finish'] == 'length'):
        end.append(f"did not end (finish {item['finish']})")
    soft = ['thinking cut by the server'] if WRAP_UP in item['reasoning'] else []
    return hard, end, soft


# ------------------------------------------------------------------------------------------------ the checks
def last_answer(content):
    """The value after the last 'ANSWER:' (markdown and LaTeX marks removed), or None."""
    for line in reversed(content.strip().splitlines()):
        found = re.search(r'answer\W{0,4}[:=]\s*(.*)', line, re.I)
        if found:
            return re.sub(r'[*_`$\\]', '', found.group(1)).strip()
    return None


def check_number(content, expect):
    value = last_answer(content)
    if value is None:
        return False, 'no ANSWER line'
    found = re.search(r'-?\d[\d,]*(?:\.\d+)?', value)
    if not found:
        return False, f'ANSWER {value[:30]!r} is not a number'
    got = float(found.group().replace(',', ''))
    ok = abs(got - expect) < 1e-9
    return ok, f'ANSWER {found.group()}' + ('' if ok else f' (want {expect})')


def check_clock(content, expect):
    value = last_answer(content)
    if value is None:
        return False, 'no ANSWER line'
    found = re.search(r'(\d{1,2})\s*[:.h]\s*(\d{2})', value)
    if not found:
        return False, f'ANSWER {value[:30]!r} is not a time'
    got = f'{int(found.group(1)):02d}:{found.group(2)}'
    return got == expect, f'ANSWER {got}' + ('' if got == expect else f' (want {expect})')


def check_json(content, expect):
    text = content.strip()
    try:
        value = json.loads(text)
    except ValueError:
        inner = re.sub(r'^```\w*\s*|\s*```$', '', text)
        try:
            right = json.loads(inner) == expect
        except ValueError:
            right = False
        return False, 'right values, but inside Markdown' if right else 'not valid JSON'
    ok = (isinstance(value, dict) and value == expect and type(value.get('total')) is int
          and all(type(v) is int for v in value.get('evens', [])))
    return ok, 'exact' if ok else 'JSON differs: ' + json.dumps(value)[:120]


SAFE_CALLS = ('len', 'range', 'min', 'max', 'abs', 'int', 'bool')
SAFE_NODES = tuple(n for n in (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign, ast.AnnAssign,
    ast.For, ast.While, ast.If, ast.Break, ast.Continue, ast.Pass, ast.Expr, ast.BoolOp, ast.BinOp,
    ast.UnaryOp, ast.IfExp, ast.Compare, ast.Call, ast.Constant, ast.Name, ast.Tuple, ast.List, ast.Subscript,
    ast.Load, ast.Store, ast.operator, ast.boolop, ast.unaryop, ast.cmpop, getattr(ast, 'Index', None)) if n)


def code_problems(code):
    """Why the generated function may not be run: imports, attributes, slicing, unknown calls, ..."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f'syntax error: {exc.msg} (line {exc.lineno})']
    problems = []
    functions = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if not all(isinstance(n, ast.FunctionDef) for n in tree.body) or 'first_index' not in {n.name for n in tree.body}:
        problems.append('the block must hold only function definitions, first_index among them')
    for node in ast.walk(tree):
        if not isinstance(node, SAFE_NODES):
            problems.append('uses ' + type(node).__name__ + (' (slicing)' if isinstance(node, ast.Slice) else ''))
        elif isinstance(node, ast.Name) and node.id.startswith('__'):
            problems.append('uses the name ' + node.id)
        elif isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and
                                                 (node.func.id in SAFE_CALLS or node.func.id in functions)):
            problems.append('calls ' + (node.func.id if isinstance(node.func, ast.Name) else 'an expression'))
        elif isinstance(node, ast.FunctionDef) and node.decorator_list:
            problems.append('uses a decorator')
    return sorted(set(problems))


# Runs in a separate, isolated Python with a CPU and memory limit, after code_problems() passed.
RUNNER = r'''
import ast, builtins, json, random, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
except Exception:
    pass
out = dict(cases=0, passed=0, first_failure=None, mutated=False, max_reads=None, slow=None, error=None)

class Counting:
    """A read-only sorted list that counts element reads (len() is free)."""
    def __init__(self, data):
        self.data, self.reads = data, 0
    def __len__(self):
        return len(self.data)
    def __getitem__(self, i):
        if isinstance(i, slice):
            raise TypeError("slicing")
        self.reads += 1
        return self.data[i]
    def __iter__(self):
        for v in self.data:
            self.reads += 1
            yield v
    def __contains__(self, v):
        self.reads += len(self.data)
        return v in self.data
    def __eq__(self, other):
        return isinstance(other, (list, tuple)) and len(other) == len(self.data) and list(other) == self.data
    def __bool__(self):
        return bool(self.data)

try:
    tree = ast.parse(sys.stdin.read())
    for node in ast.walk(tree):      # signature annotations would be evaluated without builtins
        if isinstance(node, ast.FunctionDef):
            node.returns = None
            for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                a.annotation = None
            for a in (node.args.vararg, node.args.kwarg):
                if a is not None:
                    a.annotation = None
    space = {"__builtins__": {n: getattr(builtins, n) for n in ("len", "range", "min", "max", "abs", "int", "bool")}}
    exec(compile(tree, "<generated first_index>", "exec"), space)
    fn = space["first_index"]
    rng = random.Random(5652048)                       # the Tune6 quality.py cases
    cases = [([], 0), ([1, 1, 1], 1), ([1, 1, 1], 0), ([-3, 0, 2], 2)]
    for _ in range(1000):
        cases.append((sorted(rng.randrange(-50, 51) for _ in range(rng.randrange(60))), rng.randrange(-55, 56)))
    for values, x in cases:
        out["cases"] += 1
        before = list(values)
        want = values.index(x) if x in values else -1
        got = fn(values, x)
        if values != before:
            out["mutated"] = True
        if type(got) is int and got == want and values == before:
            out["passed"] += 1
        elif out["first_failure"] is None:
            out["first_failure"] = dict(a=before[:16], n=len(before), x=x, want=want, got=repr(got)[:40])
    big = [i // 3 for i in range(3 << 18)]             # 786,432 values, each three times
    worst = 0
    for x in (0, 5, 131071, (1 << 18) - 1, -1, 1 << 20):
        seq = Counting(big)
        want = 3 * x if 0 <= x < (1 << 18) else -1
        got = fn(seq, x)
        worst = max(worst, seq.reads)
        if got != want and out["slow"] is None:
            out["slow"] = "wrong on the large list: x=%d want %d got %r" % (x, want, got)
    out["max_reads"] = worst
except BaseException as exc:
    out["error"] = (type(exc).__name__ + ": " + str(exc))[:240]
print(json.dumps(out))
'''
MAX_READS = 100          # a binary search over 786,432 values reads about 20-40 of them


def check_code(content):
    blocks = re.findall(r'```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```', content, re.S)
    if len(blocks) != 1:
        return False, f'one fenced code block wanted, found {len(blocks)}', {}
    code = blocks[0]
    extra = dict(code_sha256=sha256(code))
    problems = code_problems(code)
    if problems:
        extra['problems'] = problems
        return False, 'not run: ' + '; '.join(problems)[:160], extra
    try:
        proc = subprocess.run([sys.executable, '-I', '-S', '-c', RUNNER], input=code, capture_output=True,
                              text=True, timeout=60)
        result = json.loads(proc.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return False, 'the function ran for more than 60 s', extra
    except (ValueError, IndexError):
        if proc.returncode < 0:
            return False, 'the function was stopped (20 s of CPU or 1 GiB of memory used up)', extra
        return False, f'the test process failed (exit {proc.returncode}): ' + (proc.stderr or '')[-160:], extra
    extra.update(result)
    if result['error']:
        return False, 'error: ' + result['error'][:140], extra
    if result['mutated']:
        return False, 'mutates a', extra
    if result['passed'] != result['cases']:
        return False, f"{result['passed']}/{result['cases']} cases; first failure {result['first_failure']}", extra
    if result['slow'] or result['max_reads'] > MAX_READS:
        return False, result['slow'] or f"not O(log n): {result['max_reads']} reads of a 786,432-value list", extra
    return True, f"{result['cases']} cases, at most {result['max_reads']} reads per search", extra


def node_check(js, module=False):
    """`node --check` on the game's scripts: True/False, or None when node is not installed."""
    node = shutil.which('node')
    if not node:
        return None, 'node not found'
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ('game.mjs' if module else 'game.js')
        path.write_text(js)
        try:
            proc = subprocess.run([node, '--check', str(path)], capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return False, 'node --check timed out'
        except OSError as exc:
            return None, f'node did not run: {exc}'
    return proc.returncode == 0, (proc.stderr or proc.stdout).strip().replace(str(path), 'game.js')[-300:]


def check_game(content, finish):
    """Structure of the Snake game. A game cut by the budget is judged on what is there."""
    low = content.lower()
    start = re.search(r'```html|<!doctype\s+html|<html', low)
    flags = dict(html_start=bool(start and start.start() < 600),
                 canvas='<canvas' in low or bool(re.search(r'createelement\(\s*[\'"`]canvas', low)),
                 script=low.count('<script') == low.count('</script>') > 0,
                 keys='keydown' in low or 'keyup' in low,
                 score='score' in low, game_over='game over' in low or 'gameover' in low,
                 restart='restart' in low, html_close='</html>' in low,
                 doctype=bool(re.search(r'<!doctype\s+html', content, re.I)), finished=finish == 'stop')
    # 'valid' is the game_check of q38_quick_check.py and q38_iq3s_jsgame_bench.py, for reference
    flags['valid'] = flags['finished'] and all(flags[k] for k in ('doctype', 'html_close', 'canvas', 'script', 'score',
                                                                'game_over', 'restart', 'keys'))
    if flags['finished'] and flags['script']:
        scripts = re.findall(r'<script[^>]*>(.*?)</script>', content, re.S | re.I)
        flags['node'], flags['node_message'] = node_check('\n;\n'.join(scripts), 'type="module"' in low)
    # In 134 saved IQ3_S games the canvas tag came at most 2,565 characters into the answer, so a game cut
    # shorter than 3,000 characters (a long thinking phase) is not asked for one yet.
    need = ['html_start'] + (['canvas'] if flags['finished'] or len(content) >= 3000 else [])
    need += ['script', 'keys'] if flags['finished'] else []
    missing = [k for k in need if not flags[k]]
    if missing:
        return False, 'missing: ' + ', '.join(missing), flags
    if flags['finished']:
        node = {True: ', node --check ok', False: ', node --check FAILED', None: ''}[flags.get('node')]
        return True, ('complete, game_check valid' if flags['valid'] else 'complete, game_check not valid') + node, flags
    return True, f'cut by the budget after {len(content)} characters; structure so far fine', flags


def think_tokens(item):
    """Thinking tokens, estimated: completion tokens split by the share of streamed pieces."""
    total = (item.get('usage') or {}).get('completion_tokens')
    r, c = item.get('r_chunks', 0), item.get('c_chunks', 0)
    return round(total * r / (r + c)) if total and r + c else r


def score_item(item):
    """The verdict for one answer, from the saved text only (the same on the console and on a PC)."""
    out = dict(think=think_tokens(item), out=(item.get('usage') or {}).get('completion_tokens'),
               hard=[], end=[], soft=[], extra={})
    if item.get('error'):             # a transport problem, not an answer: the item is re-run, not judged
        return dict(out, ok=False, error=True, check=False, detail='request failed: ' + item['error'][:120])
    out['hard'], out['end'], out['soft'] = health(item)
    hard, end = out['hard'], out['end']
    kind, content = item['kind'], item['content']
    if kind == 'number':
        ok, detail = check_number(content, item['expect'])
    elif kind == 'clock':
        ok, detail = check_clock(content, item['expect'])
    elif kind == 'json':
        ok, detail = check_json(content, item['expect'])
    elif kind == 'code':
        ok, detail, out['extra'] = check_code(content)
    elif kind == 'game':
        ok, detail, out['extra'] = check_game(content, item['finish'])
    else:
        raise ValueError('unknown kind ' + kind)
    return dict(out, ok=ok and not hard and not end, error=False, check=ok, detail=detail)


# ------------------------------------------------------------------------------------------------ the server
def get_json(url, path, timeout=5):
    with urllib.request.urlopen(url + path, timeout=timeout) as reply:
        return json.loads(reply.read())


def server_info(url):
    """/health, a part of /v1/status, and the config q38_serve_v2.py started (path, sha256, content)."""
    info = {}
    try:
        info['health'] = get_json(url, '/health')
    except (OSError, ValueError, http.client.HTTPException) as exc:
        info['health'] = dict(error=f'{type(exc).__name__}: {exc}')
    try:
        status = get_json(url, '/v1/status')
        info['status'] = {k: status.get(k) for k in ('model', 'engine', 'started', 'uptime_s', 'activity', 'concurrency')}
    except (OSError, ValueError, http.client.HTTPException) as exc:
        info['status'] = dict(error=f'{type(exc).__name__}: {exc}')
    try:
        config = Path(json.loads(STATE.read_text())['config'])
        data = config.read_bytes()
        info['config'] = dict(path=str(config), sha256=sha256(data), json=json.loads(data))
    except (OSError, ValueError, KeyError, TypeError):
        info['config'] = None
    return info


def snapshot():
    """GTT and available RAM (the memory guard of q38_quick_check.py); zeros where not readable."""
    s = dict(gtt_used=0, gtt_total=0, available=None)
    for card in Path('/sys/class/drm').glob('card*'):
        if not re.fullmatch(r'card\d+', card.name):
            continue
        for key, name in (('gtt_used', 'mem_info_gtt_used'), ('gtt_total', 'mem_info_gtt_total')):
            try:
                s[key] += int((card / 'device' / name).read_text())
            except (OSError, ValueError):
                pass
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                s['available'] = int(line.split()[1]) * 1024
    except OSError:
        pass
    return s


class Guard:
    """Stops the server (q38_serve_v2.py stop) before the console runs out of RAM or GTT."""

    def __init__(self, enabled, min_available_mib, gtt_margin_mib):
        self.enabled, self.reason = enabled, None
        self.min_available, self.margin = min_available_mib << 20, gtt_margin_mib << 20
        self.peak_gtt, self.low_available = 0, None
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def __enter__(self):
        if self.enabled:
            self._thread.start()
        return self

    def __exit__(self, *_):
        self._done.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)

    def _watch(self):
        while not self._done.wait(0.5):
            s = snapshot()
            self.peak_gtt = max(self.peak_gtt, s['gtt_used'])
            if s['available'] is not None:
                self.low_available = min(self.low_available or s['available'], s['available'])
            reason = None
            if s['available'] is not None and s['available'] < self.min_available:
                reason = f"MemAvailable {s['available'] >> 20} MiB"
            if s['gtt_total'] and s['gtt_used'] > s['gtt_total'] - self.margin:
                reason = f"GTT {s['gtt_used'] >> 20}/{s['gtt_total'] >> 20} MiB"
            if reason and not self.reason:
                self.reason = reason
                print(f'\nmemory guard: {reason}; stopping the server', file=sys.stderr, flush=True)
                if SERVE.exists():
                    try:
                        subprocess.run([sys.executable, str(SERVE), 'stop'], check=False, timeout=120)
                    except (OSError, subprocess.TimeoutExpired) as exc:
                        print(f'memory guard: {SERVE.name} stop failed: {exc}', file=sys.stderr, flush=True)

    def record(self):
        return dict(enabled=self.enabled, reason=self.reason, peak_gtt=self.peak_gtt,
                    low_available=self.low_available, min_available_mib=self.min_available >> 20,
                    gtt_margin_mib=self.margin >> 20)


def stream_chat(url, payload, deadline_s, guard):
    """One streaming chat request. Returns the text, the server's numbers and an error (or None)."""
    rec = dict(reasoning='', content='', finish=None, usage=None, timings=None, error=None,
               r_chunks=0, c_chunks=0, ttft_s=None, first_content_s=None, last_text_s=None)
    reasoning, content = [], []
    started = time.monotonic()
    headers = {'Content-Type': 'application/json', 'Accept': 'text/event-stream'}
    if API_KEY:
        headers['Authorization'] = 'Bearer ' + API_KEY
    request = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:    # 120 s without a byte is a dead server
            for raw in reply:
                now = time.monotonic() - started
                if guard.reason:
                    rec['error'] = 'memory guard: ' + guard.reason
                    break
                if now > deadline_s:
                    rec['error'] = f'took longer than {deadline_s:.0f} s; request closed'
                    break
                line = raw.strip()
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    break
                chunk = json.loads(data)
                if chunk.get('error'):
                    rec['error'] = 'server: ' + json.dumps(chunk['error'])[:300]
                    break
                for choice in chunk.get('choices') or []:
                    delta = choice.get('delta') or {}
                    r, c = delta.get('reasoning_content') or '', delta.get('content') or ''
                    if r:
                        reasoning.append(r)
                        rec['r_chunks'] += 1
                    if c:
                        content.append(c)
                        rec['c_chunks'] += 1
                        if rec['first_content_s'] is None:
                            rec['first_content_s'] = round(now, 2)
                    if r or c:
                        if rec['ttft_s'] is None:
                            rec['ttft_s'] = round(now, 2)
                        rec['last_text_s'] = round(now, 2)
                    if choice.get('finish_reason'):
                        rec['finish'] = choice['finish_reason']
                if chunk.get('usage'):
                    rec['usage'] = chunk['usage']
                if chunk.get('timings'):
                    rec['timings'] = chunk['timings']
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()[:300].decode(errors='replace')
        except (OSError, http.client.HTTPException):
            body = ''
        rec['error'] = f'HTTP {exc.code}: {body}'
    except (OSError, ValueError, http.client.HTTPException) as exc:
        rec['error'] = f'{type(exc).__name__}: {exc}'
    if rec['error'] is None and rec['finish'] is None:
        rec['error'] = 'the stream ended without a finish reason'
    rec['reasoning'], rec['content'] = ''.join(reasoning), ''.join(content)
    rec['wall_s'] = round(time.monotonic() - started, 2)
    return rec


# ------------------------------------------------------------------------------------------------ one run
def parse_tasks(spec):
    """[(task id, mode)] from --tasks (see the module help)."""
    default = [(t['id'], t['mode']) for t in TASKS if t['default']]
    if not spec:
        return default
    parts = [p.strip() for p in spec.split(',') if p.strip()]
    chosen = list(default) if all(p[0] in '+-' for p in parts) else []
    for part in parts:
        remove = part.startswith('-')
        name = part.lstrip('+-')
        if name == 'all':
            entries = [(t['id'], t['mode']) for t in TASKS]
        elif name == 'sampled':      # the second pass after a WARN: new draws of every short default task
            entries = [(t['id'], 'sampled') for t in TASKS if t['default'] and t['kind'] != 'game']
        else:
            tid, _, mode = name.partition(':')
            if tid not in TASK or mode not in ('', 's', 'g'):
                raise SystemExit(f'unknown task {part!r}; tasks: {", ".join(TASK)} (suffix :s sampled, :g greedy)')
            entries = [(tid, {'s': 'sampled', 'g': 'greedy'}.get(mode, TASK[tid]['mode']))]
        for entry in entries:
            if remove:
                chosen = [c for c in chosen if c[0] != entry[0]]
            elif entry not in chosen:
                chosen.append(entry)
    return chosen


def plan(tasks, seeds, budgets):
    """The items of one run, in a fixed order: the greedy ones first, then the sampled ones."""
    items = []
    for tid, mode in tasks:
        task = TASK[tid]
        for seed in ([None] if mode == 'greedy' else seeds[:1] if task.get('first_seed_only') else seeds):
            sampling = dict(GREEDY) if seed is None else dict(APP_SAMPLING, seed=seed)
            key = tid if seed is None else f'{tid}@s{seed}'
            items.append(dict(key=key, task=tid, kind=task['kind'], mode=mode, seed=seed,
                              budget=budgets.get(tid, task['budget']), expect=task['expect'],
                              prompt=task['prompt'], prompt_sha256=sha256(task['prompt']), sampling=sampling))
    return sorted(items, key=lambda it: it['seed'] is not None)


def label_ok(label):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,80}', label):
        raise SystemExit('label: letters, digits, dot, dash and underscore only')
    return label


def save(path, run):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(run, indent=1, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def answers_text(run):
    parts = []
    for it in run['items']:
        s = it['score']
        parts.append(f"=== {it['key']}  ({it['mode']}, budget {it['budget']}, finish {it['finish']})  "
                     f"{'pass' if s['ok'] else 'FAIL'}: {s['detail']}\n--- thinking ---\n{it['reasoning']}\n"
                     f"--- answer ---\n{it['content']}\n")
    return '\n'.join(parts)


def run_gate(args):
    label = label_ok(args.label)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / (label + '.json')
    if target.exists():
        raise SystemExit(f'{target} exists; use a new label')
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    if not seeds or min(seeds) < 1:
        raise SystemExit('--seeds: whole numbers from 1 (the server ignores a seed of 0 or less)')
    budgets = {}
    for part in filter(None, (args.budget or '').split(',')):
        tid, _, value = part.partition('=')
        if tid not in TASK or not value.isdigit():
            raise SystemExit(f'--budget {part!r}: use TASK=TOKENS, for example race=1400')
        budgets[tid] = int(value)
    items = plan(parse_tasks(args.tasks), seeds, budgets)

    url = args.url.rstrip('/')
    try:
        health_reply = get_json(url, '/health')
    except (OSError, ValueError, http.client.HTTPException) as exc:
        print(f'q38_quality_gate: no server at {url} ({type(exc).__name__}: {exc}).\n'
              f'Start it first, for example: python3 {SERVE.name} start --config CONFIG.json\n'
              'Then run the gate again as its first request.', file=sys.stderr)
        return 2
    if health_reply.get('loaded') is False:
        print(f'q38_quality_gate: the server at {url} is up but has no model loaded yet; wait and try again.',
              file=sys.stderr)
        return 2
    before = server_info(url)
    served = ((before.get('status') or {}).get('activity') or {}).get('requests')
    if served:
        print(f'note: the server has already answered {served} request(s). Greedy texts can differ from a run '
              'on a fresh server (warm caches); for an exact A/B, restart and run the gate first.')
    run = dict(gate='q38_quality_gate', version=VERSION, label=label, note=args.note,
               created=time.strftime('%Y-%m-%d %H:%M:%S'), host=socket.gethostname(),
               python=sys.version.split()[0], url=url, model=MODEL, reasoning_effort='medium',
               system=SYSTEM, system_sha256=sha256(SYSTEM), seeds=seeds, plan=[it['key'] for it in items],
               server_before=before, fresh_server=not served, items=[], complete=False, stopped=None)
    print(f'q38 quality gate {label}: {len(items)} items at {url}; result {target}')
    started = time.monotonic()
    broken = []
    with Guard(not args.no_guard, args.min_available_mib, args.gtt_margin_mib) as guard:
        try:
            for n, spec in enumerate(items, 1):
                if time.monotonic() - started > args.max_minutes * 60:
                    run['stopped'] = f'time limit of {args.max_minutes} min reached before {spec["key"]}'
                    break
                payload = dict(model=MODEL, max_tokens=spec['budget'], stream=True,
                               stream_options=dict(include_usage=True), reasoning_effort='medium',
                               messages=[{'role': 'system', 'content': SYSTEM},
                                         {'role': 'user', 'content': spec['prompt']}], **spec['sampling'])
                print(f'[{n}/{len(items)}] {spec["key"]}: {spec["mode"]}, budget {spec["budget"]} tokens ...',
                      flush=True)
                rec = stream_chat(url, payload, 60 + spec['budget'] / 6, guard)
                item = dict(spec, request={k: v for k, v in payload.items() if k != 'messages'}, **rec)
                item['answer_sha256'] = sha256(item['reasoning'] + item['content'])
                item['content_sha256'] = sha256(item['content'])
                item['score'] = score_item(item)
                run['items'].append(item)
                save(target, run)
                print('    ' + item_line(item), flush=True)
                if guard.reason:
                    run['stopped'] = 'memory guard: ' + guard.reason
                    break
                if item['error']:
                    try:
                        get_json(url, '/health')
                    except (OSError, ValueError, http.client.HTTPException):
                        run['stopped'] = f'the server stopped answering after {spec["key"]}'
                        break
                if item['score']['hard'] or item['score']['end']:
                    broken.append(item['key'])
                    if len(broken) >= 2 and not args.no_fail_fast:
                        run['stopped'] = ('broken: two answers were broken or unfinished (' + ', '.join(broken) +
                                          '); the rest was not run')
                        break
        except KeyboardInterrupt:
            run['stopped'] = 'interrupted'
        run['guard'] = guard.record()
    run['wall_s'] = round(time.monotonic() - started, 1)
    run['complete'] = run['stopped'] is None and len(run['items']) == len(items)
    run['server_after'] = server_info(url)
    run['summary'] = summarize(run['items'])
    save(target, run)
    (out / (label + '.answers.txt')).write_text(answers_text(run))
    print_summary(run)
    print(f'saved {target} and {out / (label + ".answers.txt")}')
    if run['stopped'] and run['stopped'].startswith('broken'):
        print('If this is the control, read the answers: an item that runs out of tokens needs a bigger '
              '--budget (the same for every config).')
    return 0 if run['complete'] and not any(it['error'] for it in run['items']) else 1


# ------------------------------------------------------------------------------------------------ reports
def item_line(it):
    s = it['score']
    flags = s['hard'] + s['end'] + s['soft']
    seconds = f"{it['wall_s']:6.1f} s"
    t = it.get('timings') or {}
    speed = f" {t['predicted_per_second']:.1f} t/s" if t.get('predicted_per_second') else ''
    return (f"{it['key']:<12} {it['mode']:<7} {'pass' if s['ok'] else 'FAIL':<4}  finish={str(it['finish']):<6} "
            f"out={str(s['out']):>5} think~{s['think']:>5} {seconds}{speed}  {s['detail']}"
            + (f"  [{'; '.join(flags)}]" if flags else ''))


def summarize(items):
    scores = [it['score'] for it in items]
    return dict(items=len(items), passed=sum(s['ok'] for s in scores), errors=sum(s['error'] for s in scores),
                broken=sum(bool(s['hard']) for s in scores), unfinished=sum(bool(s['end']) for s in scores),
                cut=sum(bool(s['soft']) for s in scores), think_tokens=sum(s['think'] for s in scores),
                out_tokens=sum(s['out'] or 0 for s in scores), seconds=round(sum(it['wall_s'] for it in items), 1))


def print_summary(run):
    s = summarize(run['items'])
    print(f"\n{run['label']}: {s['passed']}/{s['items']} passed; broken text {s['broken']}, unfinished "
          f"{s['unfinished']}, request errors {s['errors']}, thinking cut {s['cut']}; "
          f"{s['out_tokens']} tokens ({s['think_tokens']} thinking, estimated) in {s['seconds']:.0f} s")
    if run.get('stopped'):
        print('stopped: ' + run['stopped'])
    if (run.get('stopped') or '').startswith('broken'):
        print('standalone: BROKEN (stopped after two broken or unfinished answers)')
    elif s['broken']:
        print(f"standalone: broken text in {s['broken']} answer(s) (see above); compare with the control")
    elif s['passed'] < s['items']:
        print('standalone: some items failed; compare with the control before deciding')
    else:
        print('standalone: all items passed')


def load_run(path):
    run = json.loads(Path(path).read_text())
    if run.get('gate') != 'q38_quality_gate':
        raise SystemExit(f'{path}: not a q38_quality_gate result')
    for it in run['items']:
        it['score'] = score_item(it)          # the same scoring for both sides, here and now
    return run


def show(path):
    run = load_run(path)
    for it in run['items']:
        print(item_line(it))
    print_summary(run)
    return 0


def flat_config(cfg):
    """A server config as {key: value}: env.NAME and the --flag value pairs of args."""
    flat = {}
    for k, v in (cfg.get('env') or {}).items():
        flat['env.' + k] = v
    args = list(cfg.get('args') or [])
    i = 0
    while i < len(args):
        if str(args[i]).startswith('--'):
            has_value = i + 1 < len(args) and not str(args[i + 1]).startswith('--')
            flat['arg.' + args[i]] = args[i + 1] if has_value else True
            i += 2 if has_value else 1
        else:
            flat[f'arg.{i}'] = args[i]
            i += 1
    for k, v in cfg.items():
        if k not in ('env', 'args'):
            flat[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
    return flat


def same_request(a, b):
    return all(a.get(k) == b.get(k) for k in ('prompt_sha256', 'budget', 'sampling', 'kind', 'expect'))


def threshold(differing):
    """B passing this many fewer items than A is a FAIL: 2 for up to 11 answers that differ (one
    run), 3 for 12-23 (with the second pass), 4 for 24-35. If both configs pass each item 95% of
    the time, this calls a FAIL by chance in about 4% of comparisons (binomial; see the note)."""
    return 2 + differing // 12


def common_prefix(a, b):
    return len(os.path.commonprefix([a, b]))


def compare(a_spec, b_spec):
    side_a = [load_run(p) for p in a_spec.split(',')]
    side_b = [load_run(p) for p in b_spec.split(',')]
    print(f"A (control) = {','.join(r['label'] for r in side_a)}   "
          f"B (candidate) = {','.join(r['label'] for r in side_b)}")
    if len(side_a) != len(side_b):
        print('\nVERDICT: INCOMPLETE\n  - give the same number of runs on both sides (A1,A2 B1,B2)')
        return 3
    pairs, unmatched, notes, seen, matched = [], [], [], set(), 0
    for ra, rb in zip(side_a, side_b):
        if ra['system_sha256'] != rb['system_sha256'] or ra.get('version') != rb.get('version'):
            notes.append(f"{ra['label']} and {rb['label']} differ in gate version or system prompt")
        ia, ib = {it['key']: it for it in ra['items']}, {it['key']: it for it in rb['items']}
        for key in list(ia) + [k for k in ib if k not in ia]:
            a, b = ia.get(key), ib.get(key)
            if a is None or b is None:
                unmatched.append(f"{key} only in {ra['label'] if b is None else rb['label']}")
            elif not same_request(a, b):
                unmatched.append(f'{key}: different prompt, budget or sampling')
            else:
                matched += 1
                signature = (key, a['answer_sha256'], b['answer_sha256'])
                if signature not in seen:        # a re-run that repeats both texts adds no information
                    seen.add(signature)
                    pairs.append((key, a, b))
    for r in side_a + side_b:
        if not r.get('fresh_server', True):
            notes.append(f"{r['label']} ran on a server that had already answered requests")

    print(f"\n{'item':<12} {'mode':<7} {'A':<5} {'B':<5} {'same text':<18} {'think A->B':<13} B notes")
    for key, a, b in pairs:
        sa, sb = a['score'], b['score']
        if a['answer_sha256'] == b['answer_sha256']:
            same = 'yes'
        else:
            same = f"no (from char {common_prefix(a['reasoning'] + a['content'], b['reasoning'] + b['content'])})"
        notes_b = '; '.join(sb['hard'] + sb['end'] + sb['soft']) or sb['detail']
        print(f"{key:<12} {a['mode']:<7} {'pass' if sa['ok'] else 'FAIL':<5} {'pass' if sb['ok'] else 'FAIL':<5} "
              f"{same:<18} {sa['think']:>5}->{sb['think']:<6} {notes_b[:90]}")
    for line in unmatched:
        print('  not compared: ' + line)
    for line in notes:
        print('  note: ' + line)

    # transport errors are not answers: those items are left out of every count below
    errors = [key for key, a, b in pairs if a['score']['error'] or b['score']['error']]
    scored = [(key, a, b) for key, a, b in pairs if not a['score']['error'] and not b['score']['error']]
    n = len(scored)
    planned = sum(max(len(ra['plan']), len(rb['plan'])) for ra, rb in zip(side_a, side_b))
    differing = sum(a['answer_sha256'] != b['answer_sha256'] for _, a, b in scored)
    pass_a = sum(a['score']['ok'] for _, a, _ in scored)
    pass_b = sum(b['score']['ok'] for _, _, b in scored)
    drop, limit = pass_a - pass_b, threshold(differing)
    new_broken = [(key, b['kind']) for key, a, b in scored if b['score']['hard'] and not a['score']['hard']]
    more_unfinished = (sum(bool(b['score']['end']) for _, _, b in scored) -
                       sum(bool(a['score']['end']) for _, a, _ in scored))
    more_cut = (sum(bool(b['score']['soft']) for _, _, b in scored) -
                sum(bool(a['score']['soft']) for _, a, _ in scored))
    think_a = sum(a['score']['think'] for _, a, _ in scored if a['kind'] != 'game')
    think_b = sum(b['score']['think'] for _, _, b in scored if b['kind'] != 'game')
    ratio = think_b / think_a if think_a else 1.0
    greedy = [(a, b) for _, a, b in scored if a['mode'] == 'greedy']
    sampled = [(a, b) for _, a, b in scored if a['mode'] == 'sampled']
    same_greedy = sum(a['answer_sha256'] == b['answer_sha256'] for a, b in greedy)
    same_sampled = sum(a['answer_sha256'] == b['answer_sha256'] for a, b in sampled)
    control_bad = [key for key, a, _ in scored if not a['score']['ok']]
    b_broken_run = [r['label'] for r in side_b if (r.get('stopped') or '').startswith('broken')]

    print(f'\npassed: A {pass_a}/{n}, B {pass_b}/{n}; {differing} of {n} answers differ, so B passing {limit} '
          'or more fewer is a FAIL')
    print(f'same text: greedy {same_greedy}/{len(greedy)}, sampled {same_sampled}/{len(sampled)}')
    print(f'thinking (estimated tokens, game left out): A {think_a}, B {think_b} (x{ratio:.2f})')
    speeds = []
    for side, runs in (('A', side_a), ('B', side_b)):
        done = [(it.get('timings') or {}) for r in runs for it in r['items'] if not it['error']]
        done = [t for t in done if t.get('predicted_n') and t.get('predicted_ms')]
        if done:
            rate = sum(t['predicted_n'] for t in done) / sum(t['predicted_ms'] for t in done) * 1000
            speeds.append(f'{side} {rate:.1f} t/s')
    if speeds:
        print('decode on these answers (short answers, not a speed benchmark): ' + ', '.join(speeds))
    if control_bad:
        print('control A did not pass: ' + ', '.join(control_bad) + ' (an item the control fails cannot show a '
              'drop: fix its budget or prompt before trusting the gate)')
    cfg_a, cfg_b = (side_a[0]['server_before'] or {}).get('config'), (side_b[0]['server_before'] or {}).get('config')
    if cfg_a and cfg_b:
        fa, fb = flat_config(cfg_a['json']), flat_config(cfg_b['json'])
        diff = [f'{k}: {fa.get(k)} -> {fb.get(k)}' for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)]
        print('configs: ' + ('identical' if not diff else f'{len(diff)} difference(s)'))
        for line in diff[:25]:
            print('  ' + line)

    fail, warn = [], []
    if b_broken_run:
        fail.append('B stopped early with broken answers (' + ', '.join(b_broken_run) + ')')
    # The control looped in 2 of 69 saved sampled games and in none of 256 other answers (6-8 Nov).
    if [k for k, kind in new_broken if kind != 'game'] or len(new_broken) >= 2:
        fail.append('broken text in B where A had none: ' + ', '.join(k for k, _ in new_broken))
    elif new_broken:
        warn.append('broken text in B\'s game only (the control looped in 2 of 69 saved sampled games)')
    if more_unfinished >= 2:
        fail.append(f'B left {more_unfinished} more answers unfinished than A')
    elif more_unfinished == 1:
        warn.append('B left one more answer unfinished than A')
    if drop >= limit:
        fail.append(f'B passed {drop} fewer items than A (FAIL from {limit} with {differing} differing answers)')
    elif drop >= 1:
        warn.append(f'B passed {drop} fewer item(s) than A')
    if ratio >= 2.0:
        fail.append(f'B thinks x{ratio:.2f} as long as A')
    elif ratio >= 1.5:
        warn.append(f'B thinks x{ratio:.2f} as long as A')
    if more_cut > 0:
        warn.append(f'the server cut the thinking {more_cut} more time(s) in B')
    if unmatched:
        warn.append(f'{len(unmatched)} item(s) not compared')

    if fail:
        verdict, code = 'FAIL', 1
    elif errors or matched - len(errors) < max(4, planned // 2):
        verdict, code = 'INCOMPLETE', 3
        warn.insert(0, 'request errors: ' + ', '.join(errors) if errors else
                    f'only {matched} of {planned} items compared')
    elif not unmatched and differing == 0:
        verdict, code = 'IDENTICAL', 0
    elif warn:
        verdict, code = 'WARN', 2
    else:
        verdict, code = 'PASS', 0
    print(f'\nVERDICT: {verdict}')
    for line in fail + warn:
        print('  - ' + line)
    if verdict == 'IDENTICAL':
        print('  every compared answer is the same text: no quality change on these prompts')
    elif verdict == 'WARN' and unmatched and len(warn) == 1:
        print('  run both configs with the same --tasks, --seeds and --budget, then compare again')
    elif verdict == 'WARN':
        print('  second pass on both configs: LABEL-2 --tasks sampled --seeds 3,4; then compare A1,A2 B1,B2')
    elif verdict == 'INCOMPLETE':
        print('  re-run; no quality verdict')
    if greedy and same_greedy < len(greedy) and verdict != 'FAIL':
        print(f'  greedy texts differ ({len(greedy) - same_greedy}/{len(greedy)}): if the change is meant to leave '
              'the output alone, it does not')
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('label', nargs='?', help='name of this run (the config), e.g. control-1 or tail5-1')
    ap.add_argument('--compare', nargs=2, metavar=('A.json', 'B.json'),
                    help='control and candidate result(s); comma-separated lists pool re-runs')
    ap.add_argument('--show', metavar='RUN.json', help='score one saved run again and print it')
    ap.add_argument('--tasks', help='task list (see above); default: ' +
                    ','.join(t['id'] for t in TASKS if t['default']))
    ap.add_argument('--seeds', default='1,2', help='seeds of the sampled items (default 1,2)')
    ap.add_argument('--budget', help='token budgets, e.g. race=1400,code=1500 (the same for every config)')
    ap.add_argument('--out', default=str(OUT), help=f'result folder (default {OUT})')
    ap.add_argument('--url', default=URL, help=f'server (default {URL})')
    ap.add_argument('--api-key', default=os.environ.get('STRATA_API_KEY', ''),
                    help='key for /v1/* when the server was started with one (or $STRATA_API_KEY)')
    ap.add_argument('--note', help='free text kept in the result, e.g. the config change')
    ap.add_argument('--max-minutes', type=float, default=8, help='stop starting new items after this (default 8)')
    ap.add_argument('--no-fail-fast', action='store_true', help='go on after two broken or unfinished answers')
    ap.add_argument('--no-guard', action='store_true', help='no memory guard (on a PC)')
    ap.add_argument('--min-available-mib', type=int, default=512)
    ap.add_argument('--gtt-margin-mib', type=int, default=512)
    args = ap.parse_args()
    global API_KEY
    API_KEY = args.api_key or ''
    if args.compare:
        return compare(*args.compare)
    if args.show:
        return show(args.show)
    if not args.label:
        ap.error('give a LABEL to run the gate, or --compare / --show')
    return run_gate(args)


if __name__ == '__main__':
    sys.exit(main())
