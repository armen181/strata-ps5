#!/usr/bin/env python3
"""Exercise owned updates/rollback on temp directories; never contacts a console."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TITLE = 'PPSA99584'
OLD = {'eboot.bin': b'old owned title', 'sce_sys/param.json': b'{"titleId":"PPSA99584"}', 'sce_module/libc.prx': b'old runtime'}
NEW = {**OLD, 'eboot.bin': b'new title', 'NOTICE.md': b'synthetic notice'}

class TitleUpdate(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='strata-title-update-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.parent = self.root / 'homebrew'; self.parent.mkdir()
        self.live = self.parent / TITLE
        for name, data in OLD.items():
            path = self.live / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
        # Another app must survive every result without any changes.
        self.other = self.parent / 'PPSA99000'; self.other.mkdir(); (self.other / 'keep').write_bytes(b'untouched')
        previous = ['#define STRATA_PREVIOUS_BUILD_ID "old-build"',
                    'struct title_expected_file { const char *name; size_t bytes; const char *sha256; };',
                    'static const struct title_expected_file previous_files[] = {']
        for name, data in OLD.items():
            previous.append('{' + json.dumps(name) + f', {len(data)}, "{hashlib.sha256(data).hexdigest()}"' + '},')
        previous.append('};')
        (self.root/'title_previous_config.h').write_text('\n'.join(previous))
        self.config = self.root / 'title_install_config.h'
        header = ['#include <stddef.h>', '#define STRATA_TITLE_ID "PPSA99584"', '#define STRATA_TITLE_BUILD_ID "new-build"',
                  '#define STRATA_INSTALL_PARENT ' + json.dumps(str(self.parent)),
                  'struct title_file { const char *name; const unsigned char *data; size_t bytes; const char *sha256; };']
        entries = []
        for i, (name, data) in enumerate(NEW.items()):
            header.append(f'static const unsigned char data_{i}[] = ' + '{' + ','.join(str(b) for b in data) + '};')
            entries.append('{' + json.dumps(name) + f', data_{i}, {len(data)}, "{hashlib.sha256(data).hexdigest()}"' + '}')
        header.append('static const struct title_file title_files[] = {' + ','.join(entries) + '};')
        self.config.write_text('\n'.join(header))
        # Injectable rename failure tests the actual production rollback path.
        (self.root/'helpers.c').write_text(r'''
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>
uint32_t sceLncUtilGetAppIdOfRunningBigApp(void) { return getenv("ACTIVE") ? 1 : UINT32_MAX; }
int sceLncUtilGetAppTitleId(uint32_t id, char *out) { (void)id; strcpy(out,"PPSA99584"); return 0; }
int test_rename(const char *from, const char *to) {
    if (getenv("FAIL_PUBLISH") && strstr(from,".stage")) { errno=EIO; return -1; }
    return rename(from,to);
}
''')
        subprocess.run(['cc','-D_GNU_SOURCE','-Drename=test_rename','-std=c11','-Wall','-Wextra','-Werror',
                        '-I',str(ROOT/'include'),'-I',str(self.root),'-c',str(ROOT/'src/title_update.c'),'-o',str(self.root/'update.o')],check=True)
        subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror',str(self.root/'helpers.c'),str(self.root/'update.o'),'-o',str(self.root/'update')],check=True)

    def run_update(self, success=False, **env):
        proc = subprocess.run([str(self.root/'update')],capture_output=True,text=True,env=dict(os.environ,**env),timeout=5)
        self.assertEqual(proc.returncode,0 if success else 1,proc.stdout+proc.stderr)
        result=json.loads(proc.stdout.split('STRATA_NATIVE_JSON_BEGIN')[1].split('STRATA_NATIVE_JSON_END')[0])
        self.assertEqual((self.other/'keep').read_bytes(),b'untouched')
        return result

    def assert_old(self):
        for name,data in OLD.items(): self.assertEqual((self.live/name).read_bytes(),data)

    def test_verified_update_and_backup_with_restrictive_umask(self):
        previous=os.umask(0o077)
        try: result=self.run_update(True)
        finally: os.umask(previous)
        self.assertTrue(result['published']); self.assertTrue(result['backup_retained'])
        for name,data in NEW.items():
            self.assertEqual((self.live/name).read_bytes(),data)
            self.assertEqual((self.live/name).stat().st_mode & 0o777,0o644)
        for name,data in OLD.items(): self.assertEqual((self.parent/result['backup_name']/name).read_bytes(),data)
        self.assertEqual(self.live.stat().st_mode & 0o777,0o755)

    def test_changed_old_refused(self):
        (self.live/'eboot.bin').write_bytes(b'user change')
        result=self.run_update(); self.assertFalse(result['published'])
        self.assertEqual((self.live/'eboot.bin').read_bytes(),b'user change')

    def test_extra_files_refused(self):
        (self.live/'user-file').write_bytes(b'preserve')
        self.run_update(); self.assert_old(); self.assertEqual((self.live/'user-file').read_bytes(),b'preserve')

    def test_subdirectory_symlink_refused(self):
        target=self.root/'runtime'; shutil.move(self.live/'sce_module',target)
        (self.live/'sce_module').symlink_to(target,target_is_directory=True)
        self.run_update(); self.assertEqual((target/'libc.prx').read_bytes(),OLD['sce_module/libc.prx'])

    def test_backup_collision_refused(self):
        backup=self.parent/'.strata-PPSA99584-old-build.backup'; backup.mkdir()
        (backup/'keep').write_bytes(b'keep')
        self.run_update(); self.assert_old(); self.assertEqual((backup/'keep').read_bytes(),b'keep')

    def test_stage_collision_refused(self):
        stage=self.parent/'.strata-PPSA99584-new-build.stage';stage.mkdir()
        self.run_update(); self.assert_old()

    def test_active_title_refused(self):
        self.run_update(ACTIVE='1');self.assert_old()

    def test_publish_failure_rolls_back(self):
        result=self.run_update(FAIL_PUBLISH='1');self.assert_old()
        self.assertFalse(result['published']);self.assertFalse(result['backup_retained']);self.assertEqual(result['rollback_errno'],0)

if __name__=='__main__': unittest.main()
