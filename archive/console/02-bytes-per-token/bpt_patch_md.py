#!/usr/bin/env python3
"""Print the Spec 02 patch listing (markdown): per edit the anchor's r9 line, the anchor and the lines it adds."""
import difflib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

def _repo_root() -> Path:
    """The repository root: the nearest ancestor that holds ps5/engine-src/r9 (this folder can be copied
    next to the builder on the console, or kept at ps5/02-bytes-per-token in the repository)."""
    for parent in (HERE, *HERE.parents):
        if (parent / 'ps5/engine-src/r9').is_dir():
            return parent
    return HERE.parents[3]

sys.path.insert(0, str(HERE))
import bpt_patch  # noqa: E402

R9 = _repo_root() / 'ps5/engine-src/r9'
BIG = {bpt_patch.RT_CORE: 'RT_CORE (shown in full in §5.1)', bpt_patch.RTW_VERIFY: 'RTW_VERIFY (§5.2)',
       bpt_patch.HOT_ADAPTIVE: 'HOT_ADAPTIVE (§5.3)'}
for name in ['route-trace', 'route-trace-w', 'hot-adaptive', 'cache-shape']:
    print(f'#### `{name}`\n')
    n = 0
    for key, edits in bpt_patch.PATCHES[name]['edits']:
        src = (R9 / key).read_text()
        for old, new in edits:
            n += 1
            line = src[:src.find(old)].count('\n') + 1 if old in src else None
            where = f'r9 line {line}' if line else 'inside RT_CORE (after route-trace)'
            big = next((label for text, label in BIG.items() if text in new), None)
            first = old.splitlines()[0].strip()
            if big:
                print(f'{n}. `{key}`, {where}: before `{first}` insert {big}.\n')
                continue
            print(f'{n}. `{key}`, {where} (`-` old text, `+` new text, one line of context):\n')
            print('```diff')
            for l in list(difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm='', n=1))[2:]:
                if not l.startswith('@@'):
                    print(l)
            print('```\n')
