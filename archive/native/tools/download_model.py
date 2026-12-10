#!/usr/bin/env python3
"""Stream pinned Hugging Face shards to our temporary native M.2 receiver.

No model staging on the workstation. Finalization reads and hashes every byte on
the console before publishing a final filename. No inference server is started.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import socket
import struct
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPO = 'ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF'
REVISION = 'ed59f92082b1e93c0e96d60a8b11aab089b52f09'
FILES = [
    {'name': 'Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf', 'size': 39225954592,
     'sha256': '92cee27ae5bbadcd732416a0f7a7f0acc092399dbbe8f5a5efa707c2ec0a49d7'},
    {'name': 'Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf', 'size': 28800138432,
     'sha256': '316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113'},
]


def line(sock):
    data = bytearray()
    while len(data) < 4096:
        char = sock.recv(1)
        if not char:
            raise ConnectionError('receiver closed before acknowledgement')
        if char == b'\n':
            result = json.loads(data)
            if result.get('status') == 'error':
                raise RuntimeError(result.get('error', 'receiver failure'))
            return result
        data += char
    raise ValueError('receiver reply too long')


def connect(config, op, index, offset=0, count=None):
    sock = socket.create_connection((config['host'], config['port']), timeout=10)
    sock.settimeout(1800 if op == 3 else 90)
    try:
        sock.sendall(b'SNMDL001' + config['key'].encode() + struct.pack('!QQQ', op, index, offset))
        if count is not None:
            sock.sendall(struct.pack('!Q', count))
        return sock
    except BaseException:
        sock.close()
        raise


def command(config, op, index=0):
    with connect(config, op, index) as sock:
        return line(sock)


def write_state(path, state):
    state['updated_utc'] = datetime.now(timezone.utc).isoformat()
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(state, indent=2) + '\n')
    temp.replace(path)


def prepare(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true', timeout=30) as response:
        metadata = json.load(response)
    assert metadata['sha'] == REVISION
    siblings = {f['rfilename']: f for f in metadata['siblings']}
    for file in FILES:
        remote = siblings['IQ2_XS/' + file['name']]
        if remote['size'] != file['size'] or remote['lfs']['sha256'] != file['sha256']:
            raise ValueError('pinned model metadata mismatch')
    (out / 'huggingface-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    config = {'schema': 'strata-native-transfer-config-v1', 'host': args.host, 'port': args.port,
              'peer': args.peer, 'key': secrets.token_hex(32), 'repository': REPO, 'revision': REVISION,
              'root': '/mnt/ext1/strata-native/models/qwen38-iq2-xs', 'files': FILES}
    config_path = out / 'transfer.json'
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    config_path.chmod(0o600)
    macros = {'SN_PORT': args.port, 'SN_PEER': args.peer, 'SN_KEY': config['key'],
              'SN_PARENT': '/mnt/ext1/strata-native', 'SN_MODELS': '/mnt/ext1/strata-native/models', 'SN_ROOT': config['root']}
    for i, file in enumerate(FILES):
        macros.update({f'SN_FILE{i}': file['name'], f'SN_SIZE{i}': file['size'], f'SN_HASH{i}': file['sha256']})
    header = ''.join('#define ' + key + ' ' + (json.dumps(value) if isinstance(value, str) else str(value) + 'ULL') + '\n'
                     for key, value in macros.items())
    (out / 'transfer_config.h').write_text(header)
    (out / 'transfer_config.h').chmod(0o600)
    print(json.dumps({k: v for k, v in config.items() if k != 'key'}, indent=2))


def run(args):
    config = json.loads(args.config.read_text())
    state_path = args.config.parent / 'download-progress.json'
    state = {'schema': 'strata-native-download-progress-v1', 'status': 'running',
             'destination': config['root'], 'repository': config['repository'], 'revision': config['revision'], 'verified': []}
    start = time.monotonic()
    transferred = 0
    try:
        for index, file in enumerate(config['files']):
            failures = 0
            while True:
                try:
                    remote = command(config, 1, index)
                except OSError:
                    failures += 1
                    if failures >= 6:
                        raise
                    time.sleep(min(failures*2, 10))
                    continue
                have = remote['final'] or remote['partial']
                if have > file['size']:
                    raise ValueError('remote file exceeds pinned size')
                state.update(index=index, file=file['name'], received_bytes=have, confirmed_bytes=have, expected_bytes=file['size'],
                             phase='verifying' if have == file['size'] else 'receiving')
                write_state(state_path, state)
                if have == file['size']:
                    print(f'Verifying shard {index+1} on the PS5 ({have/2**30:.2f} GiB)...', flush=True)
                    result = command(config, 3, index)
                    if result.get('sha256') != file['sha256'] or result.get('verified_bytes') != file['size']:
                        raise ValueError('native final verification mismatch')
                    state['verified'].append({'name': file['name'], **result})
                    write_state(state_path, state)
                    print(f'Shard {index+1}: SHA-256 verified on-console.', flush=True)
                    break
                count = min(args.chunk_mib << 20, file['size'] - have)
                url = f"https://huggingface.co/{config['repository']}/resolve/{config['revision']}/IQ2_XS/{file['name']}?download=true"
                request = urllib.request.Request(url, headers={'Range': f'bytes={have}-{have+count-1}', 'Accept-Encoding': 'identity'})
                try:
                    with urllib.request.urlopen(request, timeout=60) as response:
                        expected_range = f'bytes {have}-{have+count-1}/{file["size"]}'
                        if response.status != 206 or response.headers.get('Content-Range') != expected_range:
                            raise ValueError(f'HTTP server did not honor requested range: {response.status} {response.headers.get("Content-Range")}')
                        with connect(config, 2, index, have, count) as sock:
                            if line(sock).get('status') != 'ready':
                                raise RuntimeError('receiver not ready')
                            remaining = count
                            last = time.monotonic()
                            while remaining:
                                block = response.read(min(1 << 20, remaining))
                                if not block:
                                    raise ConnectionError('short HTTP response')
                                sock.sendall(block)
                                remaining -= len(block)
                                transferred += len(block)
                                now = time.monotonic()
                                if now - last >= 10:
                                    state.update(received_bytes=have+count-remaining, bytes_relayed_this_run=transferred,
                                                 mib_s_this_run=transferred/2**20/max(now-start, .001))
                                    write_state(state_path, state)
                                    print(f'Shard {index+1}: {(have+count-remaining)/2**30:.2f}/{file["size"]/2**30:.2f} GiB; '
                                          f'{state["mib_s_this_run"]:.1f} MiB/s relay average', flush=True)
                                    last = now
                            if line(sock).get('status') != 'ok':
                                raise RuntimeError('chunk not acknowledged')
                            state['confirmed_bytes'] = have + count
                            write_state(state_path, state)
                    failures = 0
                except (OSError, ValueError, RuntimeError) as error:
                    failures += 1
                    state['last_retry_error'] = str(error)
                    write_state(state_path, state)
                    print(f'Retrying from confirmed on-console size: {error}', flush=True)
                    if failures >= 6:
                        raise
                    time.sleep(min(failures*2, 10))
        state.update(status='complete', phase='verified', elapsed_seconds=time.monotonic()-start)
        write_state(state_path, state)
        command(config, 4)
        print('Both IQ2_XS GGUF shards are verified on native M.2 storage; receiver stopped.', flush=True)
        if args.after_check_elf:
            # Independent reader process after the receiver exits. This checks
            # the real files, and still does not claim a working GPU engine.
            import console
            evidence = args.config.parent / 'post-download-model-check'
            evidence.mkdir(exist_ok=False)
            payload = evidence / 'payload.elf'
            payload.write_bytes(args.after_check_elf.read_bytes())
            report, raw = console.run_elf(config['host'], 9021, payload, timeout=60)
            (evidence / 'run.json').write_text(json.dumps(report, indent=2) + '\n')
            (evidence / 'stdout.bin').write_bytes(raw)
            state['model_inspection'] = {'status': report['status'], 'evidence': str(evidence)}
            write_state(state_path, state)
            print('Post-download native GGUF inspection: ' + report['status'], flush=True)
        append_completion_note(args.config.parent, state)
    except BaseException as error:
        state.update(status='post-download-error' if state.get('status') == 'complete' else 'interrupted',
                     error=str(error), elapsed_seconds=time.monotonic()-start)
        write_state(state_path, state)
        raise


def append_completion_note(directory, state):
    """Leave exact completion evidence for the next agent, even after this turn."""
    note = (f'\n### IQ2_XS download completion ({state["updated_utc"]})\n\n'
            f'Both pinned GGUF shards have been SHA-256 verified on native M.2.\n'
            f'Destination: `{state["destination"]}`. Receiver was asked to stop.\n'
            f'Native reader result: `{state.get("model_inspection", {}).get("status", "not run")}`.\n'
            f'Progress/verification receipt: `{directory / "download-progress.json"}`.\n'
            'This is model delivery, not native GPU inference or a tokens/s measurement.\n')
    with (ROOT / 'track.md').open('a') as file:
        file.write(note)
    (directory / 'completion.md').write_text(note)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--host', default='<ps5-ip>')
    prep.add_argument('--peer', required=True)
    prep.add_argument('--port', type=int, default=9023)
    prep.add_argument('--output', type=Path, required=True)
    fetch = commands.add_parser('run')
    fetch.add_argument('--config', type=Path, required=True)
    fetch.add_argument('--chunk-mib', type=int, default=128)
    fetch.add_argument('--after-check-elf', type=Path, help='run this native reader once both files are verified')
    args = parser.parse_args()
    if args.command == 'prepare':
        if not 1024 <= args.port <= 65535:
            parser.error('port must be 1024..65535')
        prepare(args)
    else:
        if not 1 <= args.chunk_mib <= 128:
            parser.error('chunk size must be 1..128 MiB')
        run(args)


if __name__ == '__main__':
    main()
