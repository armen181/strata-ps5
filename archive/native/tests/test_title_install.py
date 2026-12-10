#!/usr/bin/env python3
"""Exercise create-only deployment against real host files; never contacts PS5."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class InstallerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.parent = self.base / "homebrew"
        self.parent.mkdir()
        self.target = self.parent / "PPSA99584"

    def compile(self, wrong_hash=False):
        data = b"a small native executable fixture\0\xff"
        digest = "0" * 64 if wrong_hash else hashlib.sha256(data).hexdigest()
        header = (f'#define STRATA_INSTALL_PARENT {json.dumps(str(self.parent))}\n'
                  f'#define STRATA_INSTALL_ROOT {json.dumps(str(self.target))}\n'
                  '#define STRATA_TITLE_ID "PPSA99584"\n#define STRATA_TITLE_BUILD_ID "test"\n'
                  'struct title_file { const char *name; const unsigned char *data; size_t bytes; const char *sha256; };\n'
                  'static const unsigned char fixture[] = {' + ','.join(str(b) for b in data) + '};\n'
                  'static const struct title_file title_files[] = {{"eboot.bin",fixture,sizeof(fixture),"' + digest + '"}};\n')
        (self.base / "title_install_config.h").write_text(header)
        executable = self.base / "install-test"
        subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-D_DEFAULT_SOURCE", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-I", str(ROOT / "include"), "-I", str(self.base), str(ROOT / "src/title_install.c"),
                        "-o", str(executable)], check=True, capture_output=True)
        return executable, data

    def run_install(self, executable):
        r = subprocess.run([str(executable)], capture_output=True, text=True, timeout=5)
        report = json.loads(r.stdout.split("STRATA_NATIVE_JSON_BEGIN\n", 1)[1].split("\nSTRATA_NATIVE_JSON_END", 1)[0])
        return r, report

    def test_creates_and_verifies_file(self):
        executable, data = self.compile()
        r, report = self.run_install(executable)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(report["verified_files"], 1)
        self.assertFalse(report["registered"])
        self.assertEqual((self.target / "eboot.bin").read_bytes(), data)

    def test_existing_install_is_untouched(self):
        executable, _ = self.compile()
        self.target.mkdir()
        keep = self.target / "eboot.bin"; keep.write_bytes(b"keep existing application")
        r, report = self.run_install(executable)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(report["verified_files"], 0)
        self.assertEqual(keep.read_bytes(), b"keep existing application")

    def test_symlink_is_untouched(self):
        executable, _ = self.compile()
        other = self.base / "another-title"; other.mkdir()
        self.target.symlink_to(other, target_is_directory=True)
        r, _ = self.run_install(executable)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(list(other.iterdir()), [])

    def test_wrong_asset_hash_refused(self):
        executable, _ = self.compile(wrong_hash=True)
        r, report = self.run_install(executable)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(report["verified_files"], 0)
        self.assertFalse((self.target / "eboot.bin").exists())


if __name__ == "__main__":
    unittest.main()
