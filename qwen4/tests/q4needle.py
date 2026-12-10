#!/usr/bin/env python3
"""Needle-in-a-haystack through the served API: a long prompt with one hidden fact, the answer, prompt speed, decode speed and memory.

    python3 q4needle.py --tokens 240000 [--depth 0.37] [--url http://127.0.0.1:8095] [--key KEY] [--out results/needle-240k.json]

The prompt length is counted with the server's own usage.prompt_tokens.  MemAvailable is sampled every 0.5 s while the request runs.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request

NEEDLE = "Important: the secret passphrase for the PlayStation server is MAGENTA-OTTER-4719. "
QUESTION = "\n\nWhat is the secret passphrase for the PlayStation server mentioned in the text above? Answer with the passphrase only."


def filler(n_tokens: int, tokens_per_sentence: float = 28.2) -> list[str]:
    topics = ["the harbour", "the old library", "a mountain road", "the night market", "a river barge", "the observatory", "an orchard", "the railway yard"]
    verbs = ["was repainted", "was measured", "was described", "was photographed", "was cleaned", "was mapped", "was visited", "was repaired"]
    return [f"Note {i}: in the year {1700 + (i * 7) % 300}, {topics[i % 8]} {verbs[(i // 8) % 8]} by a team of {3 + i % 11} people. "
            for i in range(int(n_tokens / tokens_per_sentence))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--depth", type=float, default=0.37)
    ap.add_argument("--url", default="http://127.0.0.1:8095")
    ap.add_argument("--key", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    parts = filler(a.tokens)
    parts.insert(int(len(parts) * a.depth), NEEDLE)
    prompt = "".join(parts) + QUESTION
    body = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}], "max_tokens": 64, "stream": True,
            "stream_options": {"include_usage": True}, "temperature": 0.0, "reasoning_effort": "off"}

    low = {"mib": 1 << 30}
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        low["mib"] = min(low["mib"], int(line.split()[1]) // 1024)
            stop.wait(0.5)

    threading.Thread(target=sample, daemon=True).start()
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {a.key}"} if a.key else {})})
    t0 = time.time()
    first = None
    text, n, usage = [], 0, None
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    first = first or time.time()
                    n += 1
                    text.append(piece)
    t1 = time.time()
    stop.set()
    answer = "".join(text).strip()
    ptok = (usage or {}).get("prompt_tokens")
    ctok = (usage or {}).get("completion_tokens") or n
    res = {"prompt_tokens": ptok, "ttft_s": round((first or t1) - t0, 1), "prefill_tok_s": round((ptok or 0) / max(1e-9, (first or t1) - t0), 1),
           "completion_tokens": ctok, "decode_tok_s": round((ctok - 1) / max(1e-9, t1 - (first or t1)), 2) if ctok > 1 else None,
           "answer": answer, "found": "MAGENTA-OTTER-4719" in answer, "depth": a.depth, "min_mem_available_mib": low["mib"]}
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return 0 if res["found"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
