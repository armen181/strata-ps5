#!/usr/bin/env python3
"""Build pinned public Mesa/RADV locally. Does not install or contact PS5."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import venv
from setup_title_tools import PINS, digest

ROOT = Path(__file__).resolve().parents[1]
MESA_REVISION = '1ba9874f478657ccf6da72ce55f0260164cc0bd0'
MESA_URL = 'https://github.com/mihawk-99/PS5_Mesa.git'
PACKAGES = ['meson==1.9.1', 'Mako==1.3.10', 'PyYAML==6.0.3', 'packaging==25.0', 'MarkupSafe==3.0.4']

def run(command, **kwargs):
    subprocess.run([str(x) for x in command], check=True, timeout=1800, **kwargs)

def prepare(base, host_tools):
    base = base.resolve(); host_tools = host_tools.resolve()
    vk = base / 'PS5_Vulkan'; mesa = base / 'PS5_Mesa'
    for name, revision in PINS.items():
        actual = subprocess.check_output(['git', '-C', str(base / name), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != revision:
            raise ValueError('run setup_title_tools.py first: ' + name)
        run(['git', '-C', base / name, 'diff', '--quiet', 'HEAD', '--'])
    if not (mesa / '.git').exists():
        if mesa.exists():
            raise ValueError('refusing existing non-repository: ' + str(mesa))
        mesa.mkdir(parents=True)
        run(['git', 'init', '-q', mesa])
    exists = subprocess.run(['git', '-C', str(mesa), 'cat-file', '-e', MESA_REVISION + '^{commit}'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    head = subprocess.run(['git', '-C', str(mesa), 'rev-parse', '--verify', 'HEAD'], text=True, capture_output=True)
    if head.returncode == 0 and head.stdout.strip() != MESA_REVISION:
        raise ValueError('refusing Mesa checkout at a different revision')
    if not exists:
        run(['git', '-C', mesa, 'fetch', '--depth', '1', MESA_URL, MESA_REVISION])
    if head.returncode:
        run(['git', '-C', mesa, 'checkout', '-q', '--detach', MESA_REVISION])
    run(['git', '-C', mesa, 'diff', '--quiet', 'HEAD', '--'])
    if not (host_tools / 'pyvenv.cfg').exists():
        if host_tools.exists():
            raise ValueError('refusing existing non-venv: ' + str(host_tools))
        venv.create(host_tools, with_pip=True)
    run([host_tools / 'bin/python', '-m', 'pip', 'install', *PACKAGES])
    ninja = shutil.which('ninja')
    if not ninja:
        raise ValueError('install Ninja for this workstation first')
    environment = dict(os.environ, MESON=str(host_tools / 'bin/meson'), NINJA=ninja,
                       PS5_MESA_FORK=str(mesa), PS5_MESA_REVISION=MESA_REVISION)
    environment['PATH'] = str(host_tools / 'bin') + os.pathsep + str(Path(ninja).parent) + os.pathsep + os.environ['PATH']
    # The pinned upstream helper builds mesa_clc/vtn_bindgen2 and then the
    # static PS5 driver. It writes only within this ignored dependency tree.
    run(['bash', vk / 'tools/build-radv.sh', 'release'], env=environment)
    archive = vk / '.deps/native/radv-release/lib/libvulkan_radeon.ps5.a'
    receipt = {'schema': 'strata-native-radv-build-v1', 'mesa_repository': MESA_URL, 'mesa_revision': MESA_REVISION,
               'title_revisions': PINS, 'host_packages': PACKAGES, 'ninja': ninja,
               'archive_sha256': digest(archive), 'archive_bytes': archive.stat().st_size,
               'provenance': (archive.parent.parent / 'PROVENANCE.txt').read_text(),
               'gpu_execution_tested': False, 'inference_available': False}
    (base / 'radv-build.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'build-deps/title-src')
    parser.add_argument('--host-tools', type=Path, default=ROOT / 'build-deps/radv-host-tools')
    args = parser.parse_args()
    print(json.dumps(prepare(args.directory, args.host_tools), indent=2))
