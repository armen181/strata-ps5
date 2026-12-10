#!/usr/bin/env python3
"""Dry run of q38_turns_check.py against a mock server (no engine, no GPU): checks the request shape the fixture
sends each turn (history with content only, seeds, effort) and that it parses the stream and writes its result.

  PYTHONPATH=<folder with q38_quick_check.py> python3 test_turns_check_mock.py SCRATCH_DIR
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import q38_turns_check as T  # noqa: E402

SEEN = []
ANSWERS = ['The archive marker is AMBER-9174 and record 42 is on shelf 42.', 'Record 77 is on shelf 77.',
           'Record 5 is on shelf 5.']


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        SEEN.append(body)
        turn = sum(1 for m in body['messages'] if m['role'] == 'user')
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()

        def send(obj):
            self.wfile.write(b'data: ' + json.dumps(obj).encode() + b'\n\n')
            self.wfile.flush()
        send({'choices': [{'delta': {'reasoning_content': 'Looking at the records.'}}]})
        send({'choices': [{'delta': {'content': ANSWERS[turn - 1]}}]})
        send({'choices': [{'delta': {}, 'finish_reason': 'stop'}]})
        send({'choices': [], 'usage': {'prompt_tokens': 100 * turn, 'completion_tokens': 20},
              'timings': {'cache_n': 0 if turn == 1 else 90 * turn, 'prompt_n': 10, 'prompt_ms': 500.0,
                          'predicted_per_second': 30.0}})
        self.wfile.write(b'data: [DONE]\n\n')


def main(scratch):
    scratch = Path(scratch)
    srv = ThreadingHTTPServer(('127.0.0.1', 0), Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    T.URL = f'http://127.0.0.1:{srv.server_address[1]}'
    T.OUT = scratch / 'turns-out'
    T.Q.LOGDIR = scratch / 'logs'
    (scratch / 'logs').mkdir(parents=True, exist_ok=True)
    args = T.argparse.Namespace(label='mock', fixture='none', turns=3, think_s=0.1, tokens=200, seed=7, greedy=False,
                                effort='medium', history='web', system='none', regenerate=True, timeout=30,
                                min_available_mib=0, gtt_margin_mib=0, replay=None, replay_turn=2)
    rc = T.run(args)
    out = json.loads((T.OUT / 'mock.json').read_text())
    ok = rc == 0 and len(out['turns']) == 4 and all(t['answer_ok'] for t in out['turns'])
    hist = SEEN[2]['messages']
    ok &= [m['role'] for m in hist] == ['user', 'assistant', 'user', 'assistant', 'user']
    ok &= all('reasoning_content' not in m for m in hist)                  # the web page's history
    ok &= [b.get('seed') for b in SEEN] == [7, 8, 9, 9] and SEEN[3]['messages'] == SEEN[2]['messages']
    ok &= all(b['reasoning_effort'] == 'medium' and b['stream'] for b in SEEN)
    # --replay: turn 2's request alone, exactly as the run sent it
    rargs = T.argparse.Namespace(**{**vars(args), 'label': 'mock-replay', 'replay': 'mock.json', 'replay_turn': 2,
                                    'effort': 'low'})
    ok &= T.run(rargs) == 0 and SEEN[4]['messages'] == SEEN[1]['messages'] and SEEN[4]['seed'] == SEEN[1]['seed']
    ok &= SEEN[4]['reasoning_effort'] == 'medium'           # taken from the earlier run, not from the arguments
    print('ALL OK' if ok else 'FAILED', [t['ttft'] for t in out['turns']])
    srv.shutdown()
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
