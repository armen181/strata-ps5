#!/usr/bin/env python3
"""Fetch pinned public Khronos headers locally, without installing a driver."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REVISION = '577baa05033cf1d9236b3d078ca4b3269ed87a2b'
URL = 'https://github.com/KhronosGroup/Vulkan-Headers.git'

def run(args):
    subprocess.run([str(x) for x in args], check=True, timeout=60)

def prepare(directory):
    directory = directory.resolve()
    if not (directory / '.git').exists():
        if directory.exists():
            raise ValueError(f'refusing existing non-repository: {directory}')
        directory.mkdir(parents=True)
        run(['git', 'init', '-q', directory])
        run(['git', '-C', directory, 'fetch', '--depth', '1', URL, REVISION])
        run(['git', '-C', directory, 'checkout', '-q', '--detach', 'FETCH_HEAD'])
    actual = subprocess.check_output(['git', '-C', str(directory), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != REVISION:
        raise ValueError(f'wrong Vulkan-Headers revision: {actual}')
    run(['git', '-C', directory, 'diff', '--quiet', 'HEAD', '--'])
    if subprocess.check_output(['git', '-C', str(directory), 'ls-files', '--others', '--exclude-standard']):
        raise ValueError('Vulkan-Headers contains untracked files')
    receipt = {'schema': 'strata-native-vulkan-headers-v1', 'repository': URL,
               'revision': REVISION, 'tag': 'vulkan-sdk-1.3.280.0', 'include': str(directory / 'include'),
               'files_sha256': {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted((directory / 'include').rglob('*')) if p.is_file()},
               'scope': 'headers only; host Vulkan loader and native RADV driver are separate dependencies'}
    (directory.parent / 'vulkan-headers.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return {k: v for k, v in receipt.items() if k != 'files_sha256'}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'build-deps/Vulkan-Headers')
    args = parser.parse_args()
    print(json.dumps(prepare(args.directory), indent=2))
