#!/usr/bin/env python3
"""Write a server config variant from a base config (10 Nov 2026 rebuild).

  q38_make_config.py BASE.json OUT.json [--env K=V ...] [--unset-env K ...]
                     [--arg=--flag=VALUE ...] [--drop-arg=--flag ...] [--exe PATH]

--arg replaces the value of an existing flag or appends the flag; a flag with
no value is written as --arg=--flag (the "=" after --arg is required). Refuses to overwrite OUT. Prints the
differences and the new file's SHA-256.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

VALUELESS = {'--mmap-experts', '--greedy', '--stats', '--stop-eos', '--no-fallback-drafts'}


def set_arg(args, flag, value):
    if flag in args:
        i = args.index(flag)
        if value is None:
            return args
        if flag in VALUELESS:
            raise SystemExit(f'{flag} takes no value')
        args[i + 1] = value
        return args
    return args + [flag] + ([] if value is None else [value])


def drop_arg(args, flag):
    if flag not in args:
        raise SystemExit(f'{flag} is not in the base args')
    i = args.index(flag)
    return args[:i] + args[i + (1 if flag in VALUELESS else 2):]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('base')
    ap.add_argument('out')
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--unset-env', action='append', default=[])
    ap.add_argument('--arg', action='append', default=[])
    ap.add_argument('--drop-arg', action='append', default=[])
    ap.add_argument('--exe')
    ap.add_argument('--log')
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists')
    cfg = json.loads(Path(a.base).read_text())
    changes = []
    env = dict(cfg.get('env') or {})
    for item in a.env:
        key, value = item.split('=', 1)
        changes.append(f'env {key}: {env.get(key)!r} -> {value!r}')
        env[key] = value
    for key in a.unset_env:
        changes.append(f'env {key}: {env.pop(key)!r} -> unset')
    cfg['env'] = env
    args = list(cfg['args'])
    for item in a.arg:
        flag, _, value = item.partition('=')
        old = args[args.index(flag) + 1] if flag in args and flag not in VALUELESS else None
        args = set_arg(args, flag, value if _ else None)
        changes.append(f'arg {flag}: {old!r} -> {value if _ else "(flag)"!r}')
    for flag in a.drop_arg:
        args = drop_arg(args, flag)
        changes.append(f'arg {flag}: dropped')
    cfg['args'] = args
    if a.exe:
        changes.append(f'exe: {cfg["exe"]} -> {a.exe}')
        cfg['exe'] = a.exe
    if a.log:
        cfg['log'] = a.log
    text = json.dumps(cfg, indent=2) + '\n'
    with out.open('x') as f:
        f.write(text)
    print('\n'.join(changes) or 'no changes')
    print(hashlib.sha256(text.encode()).hexdigest(), out)


if __name__ == '__main__':
    sys.exit(main())
