#!/usr/bin/env python3
"""Prepare/select the PS5 runlist candidate for NEXT boot. Never reloads a driver."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

BASE = Path('/data/build/ps5-driver-runlist')
CANDIDATE = BASE / 'amdgpu-install.ko'
MANIFEST = BASE / 'candidate.json'
STATE = BASE / 'activation'
ORIGINAL = Path('/lib/modules/7.2.3/kernel/drivers/gpu/drm/amd/amdgpu/amdgpu.ko')
SELECTED = Path('/lib/modules/7.2.3/updates/ps5-q38/amdgpu.ko')
CONFIG = Path('/etc/modprobe.d/ps5-q38-runlist.conf')
CONFIG_TEXT = '# PS5 Qwen driver experiment; original module is preserved.\noptions amdgpu ps5_gfx1013_runlist_flush=3\n'
BOOT_FILES = [Path('/boot/efi') / name for name in ('bzImage', 'initrd.img', 'cmdline.txt', 'vram.txt')]
LOADED_NOTE = Path('/sys/module/amdgpu/notes/.note.gnu.build-id')


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def command(*args):
    env = dict(os.environ)
    env.pop('LD_PRELOAD', None)
    return subprocess.run(args, capture_output=True, text=True, check=True, env=env).stdout.strip()


def boot_hashes():
    return {str(path): digest(path) for path in BOOT_FILES}


def validate():
    if os.uname().release != '7.2.3':
        raise RuntimeError('candidate is for kernel 7.2.3')
    if Path('/sys/class/drm/card0/device/device').read_text().strip() != '0x13fc':
        raise RuntimeError('candidate is restricted to the inspected PS5 13fc GPU')
    manifest = json.loads(MANIFEST.read_text())
    if digest(CANDIDATE) != manifest['install_module_sha256']:
        raise RuntimeError('candidate checksum differs from the build manifest')
    if command('modinfo', '-F', 'vermagic', str(CANDIDATE)) != command('modinfo', '-F', 'vermagic', str(ORIGINAL)):
        raise RuntimeError('candidate and original kernel version metadata differ')
    if 'ps5_gfx1013_runlist_flush:' not in command('modinfo', '-p', str(CANDIDATE)):
        raise RuntimeError('candidate lacks the expected runlist parameter')
    initrd = command('lsinitramfs', '/boot/efi/initrd.img').splitlines()
    if any(Path(line).name.startswith('amdgpu.ko') for line in initrd):
        raise RuntimeError('this boot image contains a GPU module; the inspected root-module activation does not apply')
    return manifest


def status():
    return dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                selected_module=command('modinfo', '-n', 'amdgpu'),
                loaded_module_note_hex=LOADED_NOTE.read_bytes().hex(),
                runlist_parameter=(Path('/sys/module/amdgpu/parameters/ps5_gfx1013_runlist_flush').read_text().strip()
                                   if Path('/sys/module/amdgpu/parameters/ps5_gfx1013_runlist_flush').exists() else None))


def install(manifest):
    if SELECTED.exists() or CONFIG.exists() or (STATE / 'state.json').exists():
        raise RuntimeError('activation paths already exist; inspect status or roll back before installing again')
    before_boot = boot_hashes()
    loaded_note = LOADED_NOTE.read_bytes()
    STATE.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ORIGINAL, STATE / 'amdgpu.original.ko')
    original_hash = digest(ORIGINAL)
    record = dict(candidate_sha256=manifest['install_module_sha256'], original_sha256=original_hash,
                  boot_files_sha256=before_boot,
                  installed_from_boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                  loaded_module_note_before=loaded_note.hex(), status='selected-for-next-boot')
    SELECTED.parent.mkdir(parents=True, exist_ok=True)
    temporary = SELECTED.with_suffix('.ko.part')
    try:
        shutil.copyfile(CANDIDATE, temporary)
        os.chmod(temporary, 0o644)
        temporary.replace(SELECTED)
        CONFIG.write_text(CONFIG_TEXT)
        command('depmod', '-a', '7.2.3')
        if Path(command('modinfo', '-n', 'amdgpu')).resolve() != SELECTED.resolve():
            raise RuntimeError('depmod did not select the separate candidate module')
        if digest(ORIGINAL) != original_hash or boot_hashes() != before_boot or LOADED_NOTE.read_bytes() != loaded_note:
            raise RuntimeError('original module, boot files or loaded module changed unexpectedly')
        (STATE / 'state.json.part').write_text(json.dumps(record, indent=2) + '\n')
        (STATE / 'state.json.part').replace(STATE / 'state.json')
    except BaseException:
        temporary.unlink(missing_ok=True)
        SELECTED.unlink(missing_ok=True)
        if CONFIG.exists() and CONFIG.read_text() == CONFIG_TEXT:
            CONFIG.unlink()
        (STATE / 'state.json.part').unlink(missing_ok=True)
        command('depmod', '-a', '7.2.3')
        raise
    return record


def rollback():
    record_path = STATE / 'state.json'
    record = json.loads(record_path.read_text())
    if SELECTED.exists() and digest(SELECTED) != record['candidate_sha256']:
        raise RuntimeError('selected module differs from the installation record; refusing to remove it')
    if CONFIG.exists() and CONFIG.read_text() != CONFIG_TEXT:
        raise RuntimeError('configuration differs from the installation record; refusing to remove it')
    if digest(ORIGINAL) != record['original_sha256']:
        raise RuntimeError('original module changed; inspect before rollback')
    before_boot = boot_hashes()
    loaded_note = LOADED_NOTE.read_bytes()
    SELECTED.unlink(missing_ok=True)
    CONFIG.unlink(missing_ok=True)
    command('depmod', '-a', '7.2.3')
    if Path(command('modinfo', '-n', 'amdgpu')).resolve() != ORIGINAL.resolve():
        raise RuntimeError('rollback did not select the original module')
    if boot_hashes() != before_boot or LOADED_NOTE.read_bytes() != loaded_note:
        raise RuntimeError('boot files or loaded driver changed unexpectedly during rollback')
    record['status'] = 'rolled-back-for-next-boot'
    record_path.replace(STATE / 'state.rolled-back.json')
    (STATE / 'state.rolled-back.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--install', action='store_true')
    mode.add_argument('--rollback', action='store_true')
    mode.add_argument('--status', action='store_true')
    args = parser.parse_args()
    if (args.install or args.rollback) and os.geteuid() != 0:
        parser.error('installation and rollback require sudo')
    if args.status:
        print(json.dumps(status(), indent=2))
        return
    if args.rollback:
        print(json.dumps(rollback(), indent=2))
        return
    manifest = validate()
    if args.install:
        print(json.dumps(install(manifest), indent=2))
    else:
        print(json.dumps(dict(action='plan only', candidate=str(CANDIDATE), destination=str(SELECTED),
                              configuration=CONFIG_TEXT, candidate_manifest=manifest,
                              current_status=status(), activation='physical restart and Linux relaunch',
                              rollback='sudo python3 /data/build/ps5_driver_install.py --rollback'), indent=2))


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f'driver activation stopped: {error}')
