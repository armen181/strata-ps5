#!/usr/bin/env python3
"""gen_compare.py GEN_A.json GEN_B.json: the 20 greedy answers of two builds, exactly (character for character), with the first
differing position where they do not match, and each build's decode time."""
import json, sys
A, B = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
same = 0
for i, (a, b) in enumerate(zip(A, B)):
    eq = a["text"] == b["text"]
    same += eq
    if eq:
        print(f"{i + 1:2d}: identical  ({a['tokens']} tokens; {a['s']:.1f} s -> {b['s']:.1f} s)")
    else:
        k = next((j for j in range(min(len(a["text"]), len(b["text"]))) if a["text"][j] != b["text"][j]), min(len(a["text"]), len(b["text"])))
        print(f"{i + 1:2d}: DIFFERENT at char {k}: ...{a['text'][max(0, k - 30):k + 30]!r} vs ...{b['text'][max(0, k - 30):k + 30]!r}")
ta, tb = sum(x["s"] for x in A), sum(x["s"] for x in B)
print(f"{same}/{min(len(A), len(B))} answers identical; total time {ta:.0f} s -> {tb:.0f} s ({sum(x['tokens'] for x in A)} / {sum(x['tokens'] for x in B)} tokens)")
