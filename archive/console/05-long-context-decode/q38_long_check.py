#!/usr/bin/env python3
"""q38_quick_check.py with long fixtures and long timeouts (round-2 spec 05, 11 Nov 2026).

  q38_long_check.py LABEL --fixture p64k|p96k|p100k|p120k|p126k|... [--tokens 1000] [--timeout 1500] [--seed N]

Same request, same measurements and the same output files as q38_quick_check.py (it is imported and run unchanged);
this wrapper only adds fixtures (p48k, p96k, p126k) and a default timeout that fits a 128K prompt read on the chunked
path (~126,000 / 215 t/s = 586 s) plus 1,000 output tokens. Put it next to q38_quick_check.py on the console.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import q38_quick_check as Q  # noqa: E402

Q.SIZES.update(p48k=49152, p96k=98304, p126k=126000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('label')
    ap.add_argument('--fixture', choices=['short', 'reason', *Q.SIZES], default='p64k')
    ap.add_argument('--tokens', type=int, default=1000)
    ap.add_argument('--timeout', type=int, default=1500)
    ap.add_argument('--greedy', action='store_true')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--extra')
    ap.add_argument('--min-available-mib', type=int, default=512)
    ap.add_argument('--gtt-margin-mib', type=int, default=512)
    return Q.run(ap.parse_args())


if __name__ == '__main__':
    sys.exit(main())
