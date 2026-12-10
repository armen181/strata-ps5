#!/usr/bin/env python3
"""Start, stop and watch the PS5 Qwen3.8 IQ3_S server (rebuild of 10 Nov 2026).

Replaces q38_server.py of the tune6 tree, which was lost with the M.2. The
server runs on 127.0.0.1:8080 without an API key (local only, as in the
tune6 measurements) from the stock serve/ of ~/Strata-0210 (ffa80d7).

  q38_serve_v2.py start --config CONFIG.json   # waits for /health
  q38_serve_v2.py status
  q38_serve_v2.py stop

The supervisor stops the server when GTT use comes within --gtt-margin-mib of
the GTT size, or MemAvailable falls under --min-available-mib.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path('/data/models/q38-iq3s-tune6-server')      # the configs' "log" lives here
STATE = ROOT / 'state.json'
STRATA_ROOT = Path(os.environ.get('Q38_SERVE_ROOT', '/home/ps5/Strata-0210'))   # spec 06: the turn-close overlay
HOST, PORT = '127.0.0.1', 8080
URL = f'http://127.0.0.1:{PORT}'   # health checks always go to the local address
KEY_FILE = ROOT / 'api_key'          # used when the server listens beyond 127.0.0.1 (mode 600)


def gtt() -> tuple[int, int]:
    used = total = 0
    for card in Path('/sys/class/drm').glob('card*/device'):
        try:
            used += int((card / 'mem_info_gtt_used').read_text())
            total += int((card / 'mem_info_gtt_total').read_text())
        except (OSError, ValueError):
            pass
    return used, total


def available() -> int:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    return 0


def alive(pid: int) -> bool:
    try:
        return b'q38_serve_v2.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError:
        return False


def state() -> dict:
    try:
        data = json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}
    return data if alive(int(data.get('pid', 0))) else {}


def health(timeout: float = 2) -> dict | None:
    headers = {}
    try:
        key = KEY_FILE.read_text().strip() if KEY_FILE.exists() else ''
    except OSError:
        key = ''
    if key:
        headers['Authorization'] = 'Bearer ' + key
    try:
        with urllib.request.urlopen(urllib.request.Request(URL + '/health', headers=headers), timeout=timeout) as reply:
            return json.loads(reply.read())
    except (OSError, ValueError, urllib.error.URLError):
        return None


def serve(config: Path, gtt_margin: int, min_available: int, host: str = HOST) -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-m', 'serve.server', '--engine', 'strata', '--config', str(config),
           '--host', host, '--port', str(PORT)]
    if host == '127.0.0.1':
        cmd += ['--no-api-key']
    else:                                  # beyond this machine: always with the key in KEY_FILE
        key = KEY_FILE.read_text().strip()
        assert key, 'no API key'
        cmd += ['--api-key', key]
    env = os.environ.copy()
    env.pop('STRATA_API_KEY', None)
    with (ROOT / 'server.log').open('a') as log:
        log.write(f'\n== {time.strftime("%Y-%m-%d %H:%M:%S")} start {config}\n')
        log.flush()
        child = subprocess.Popen(cmd, cwd=STRATA_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    STATE.write_text(json.dumps(dict(pid=os.getpid(), server_pid=child.pid, config=str(config),
                                     host=host, url=f'http://{host}:{PORT}/v1'), indent=2) + '\n')
    stopping = False

    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while not stopping and child.poll() is None:
            used, total = gtt()
            avail = available()
            if (total and used > total - gtt_margin) or avail < min_available:
                with (ROOT / 'guard.log').open('a') as g:
                    g.write(f'{time.time():.3f} stopping: gtt={used}/{total} available={avail}\n')
                break
            time.sleep(0.5)
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
        try:
            STATE.unlink()
        except FileNotFoundError:
            pass
    return child.returncode or 0



# ---- --warm: one throwaway request after health, so the user's first request is not the cold one.
# Measured on the console (11 Nov 2026, best6, 256 output tokens, think on): the first real request
# costs TTFT 4.88-4.90 s on a fresh load and 4.22-4.28 s after one warm-up request, 3 of 3 rounds.
# What the warm-up pays for is the first request's one-time setup: the expert stream plan, the
# drafter's first round and the first window capture.  It runs after /health is ok, so it never
# delays readiness; the option is off by default and the default path is unchanged.
WARM_PROMPT = "Reply with the single word: ready."
WARM_MAX_TOKENS = 8


def warm(model: str, timeout: float = 240.0) -> tuple[bool, float, str]:
    """One small request against the running server.  Returns (ok, seconds, detail)."""
    key = ''
    try:
        state = json.loads(STATE.read_text())
        if state.get('api_key_required') is not False:
            key = KEY_FILE.read_text().strip()
    except (OSError, ValueError):
        pass
    body = json.dumps({"model": model, "max_tokens": WARM_MAX_TOKENS, "temperature": 0,
                       "messages": [{"role": "user", "content": WARM_PROMPT}]}).encode()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
        headers["x-api-key"] = key
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body, headers=headers, method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as reply:
            json.loads(reply.read().decode("utf-8", "replace"))
        return True, time.monotonic() - t0, "answered"
    except urllib.error.HTTPError as e:
        return False, time.monotonic() - t0, f"HTTP {e.code}"
    except (OSError, ValueError) as e:
        return False, time.monotonic() - t0, type(e).__name__


def start(args) -> int:
    if state():
        print('already running', json.dumps(state()))
        return 1
    config = Path(args.config).resolve()
    cfg = json.loads(config.read_text())
    for key in ('exe', 'tokenizer'):
        assert Path(cfg[key]).exists(), f'{key} missing: {cfg[key]}'
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'supervisor.log').open('a') as log:
        if args.host != '127.0.0.1' and not (KEY_FILE.exists() and KEY_FILE.read_text().strip()):
            import secrets
            KEY_FILE.write_text(secrets.token_urlsafe(24) + '\n')
            KEY_FILE.chmod(0o600)
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '_serve', '--config', str(config),
                                  '--host', args.host,
                                  '--gtt-margin-mib', str(args.gtt_margin_mib),
                                  '--min-available-mib', str(args.min_available_mib)],
                                 cwd=STRATA_ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True)
    started = time.monotonic()
    while time.monotonic() - started < args.wait:
        if child.poll() is not None:
            print(f'server exited during startup: {child.returncode}; see {ROOT}/server.log', file=sys.stderr)
            return 1
        data = health()
        if data and data.get('status') in ('ok', 'ready') or (data and data.get('ok')):
            used, total = gtt()
            report = dict(health=data, load_seconds=round(time.monotonic() - started, 1),
                          gtt_used=used, gtt_total=total, available=available())
            if getattr(args, 'warm', False):
                ok, secs, detail = warm(str(cfg.get('model_name') or 'qwen3.8-flash-next-iq3_s-ps5'))
                report['warm'] = dict(ok=ok, seconds=round(secs, 2), detail=detail)
                with (ROOT / 'server.log').open('a') as log:
                    log.write(f"[supervisor] warm-up request: ok={ok} {secs:.2f}s {detail}\n")
            print(json.dumps(report, indent=2))
            return 0
        time.sleep(1)
    print(f'not healthy within {args.wait} s; last health: {health()}', file=sys.stderr)
    return 1


def stop() -> int:
    data = state()
    if not data:
        print('stopped')
        return 0
    os.kill(int(data['pid']), signal.SIGTERM)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and alive(int(data['pid'])):
        time.sleep(0.5)
    print('stopped' if not alive(int(data['pid'])) else 'still running')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['start', 'stop', 'status', '_serve'])
    ap.add_argument('--config')
    ap.add_argument('--host', default=HOST, help='127.0.0.1 (default, no key) or 0.0.0.0 (LAN, with the key in api_key)')
    ap.add_argument('--wait', type=int, default=300)
    ap.add_argument('--gtt-margin-mib', type=int, default=512)
    ap.add_argument('--min-available-mib', type=int, default=512)
    ap.add_argument('--warm', action='store_true',
                    help='send one throwaway request once the server is healthy, so the first real '
                         'request is not the cold one (measured: TTFT 4.89 -> 4.25 s)')
    args = ap.parse_args()
    if args.action == '_serve':
        return serve(Path(args.config), args.gtt_margin_mib * 2**20, args.min_available_mib * 2**20, args.host)
    if args.action == 'start':
        assert args.config, '--config is required'
        return start(args)
    if args.action == 'stop':
        return stop()
    used, total = gtt()
    print(json.dumps(dict(state=state(), health=health(), gtt_used=used, gtt_total=total,
                          available=available()), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
