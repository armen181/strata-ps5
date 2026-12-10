#!/usr/bin/env python3
"""Host syntax and type check of the patched expert_source.cpp and verify.cpp, without ROCm (1 Dec 2026, read area).

  python3 -I syntax_check.py --serve-tree DIR WORK

  WORK         a patch-chain work folder printed by engine/tools/check_patch_chain.py (its v/... files are patched)
  --serve-tree the serve tree (Strata ffa80d7 + serve-base; on the PS5 /data/build/Strata-q38-serve-20261104)

Both files are host C++ (the recorded commands compile them with /usr/bin/c++ -std=c++20 -Wall -Wextra and the HIP
compat header). This runs g++ -fsyntax-only with the same defines, the same include overlays (tail-build's for
expert_source.cpp, large-hot-build's for verify.cpp) and hip_stub_runtime.h in place of <hip/hip_runtime.h>: every HIP
function is a variadic stub, so argument types of HIP calls are not checked, everything else is. Prints the errors and
warnings; r41 itself gives one warning (verify.cpp raise_flag: unused variable 'f', the Windows branch's). Exit 0: no
error. Not a replacement for the console build.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = [('v/t5/tail-build/expert_source.cpp', 'v/t5/tail-build/include'),
         ('v/t5/ecap-rank-build/verify.cpp', 'v/i1/large-hot-build/include')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--serve-tree', required=True, type=Path)
    ap.add_argument('work', type=Path)
    a = ap.parse_args()
    st = a.serve_tree
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / 'hip').mkdir()
        shutil.copy(HERE / 'hip_stub_runtime.h', Path(d) / 'hip' / 'hip_runtime.h')
        (Path(d) / 'hip' / 'hip_version.h').write_text('#pragma once\n#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 2\n')
        for src, inc in FILES:
            cmd = ['g++', '-fsyntax-only', '-I' + str(a.work / inc), '-DSTRATA_HAVE_DFLASH2=1', '-DSTRATA_HIP_ARCHS="gfx1013"',
                   '-DSTRATA_NATIVE_EXPERTS=1', '-DSTRATA_Q6K_EXPERTS=1', '-DSTRATA_USE_HIP=1', '-DSTRATA_VERIFY_MAX_T=16',
                   '-DSTRATA_VERSION="0.1.56"', '-DUSE_PROF_API=1', '-D__HIP_PLATFORM_AMD__=1', '-I' + str(st / 'include'),
                   '-I' + str(st / 'include/strata/hip_compat'), '-isystem', d, '-std=c++20', '-Wall', '-Wextra',
                   '-include', str(st / 'include/strata/hip_compat/cuda_runtime.h'), str(a.work / src)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            lines = [x for x in r.stderr.splitlines() if 'error' in x or 'warning:' in x]
            print(f'{src}: {"ok" if r.returncode == 0 else "ERRORS"}, {len(lines)} diagnostics')
            for x in lines[:40]:
                print('  ' + x)
            bad += r.returncode != 0
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
