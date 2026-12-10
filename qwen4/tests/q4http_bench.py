#!/usr/bin/env python3
"""End-to-end speed of the served model through the OpenAI API (streaming): time to first token and decode tok/s.

    python3 q4http_bench.py [--url http://127.0.0.1:8095] [--key KEY] [--effort off|low|high] [--max-tokens 512] [--runs 2] [--long 8000]

Decode tok/s counts the streamed tokens after the first one (usage.completion_tokens when the server reports it).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request

PROMPTS = {
    "code": "Write a Python function that merges two sorted lists into one sorted list, with a docstring and a short test.",
    "prose": "Describe Mount Ararat and its importance in Armenian culture in about 200 words.",
    "math": "A shop sells pens at 3 for 2 dollars. How much do 27 pens cost? Explain briefly.",
    "html": "Write a playable Snake game in one HTML file.",
}


def stream(url: str, key: str, body: dict):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    t0 = time.time()
    first = None
    n_chunks = 0
    text, reasoning = [], []
    usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or ""
                rpiece = d.get("reasoning_content") or d.get("reasoning") or ""
                if piece or rpiece:
                    if first is None:
                        first = time.time()
                    n_chunks += 1
                    text.append(piece)
                    reasoning.append(rpiece)
    t1 = time.time()
    toks = (usage or {}).get("completion_tokens") or n_chunks
    ptoks = (usage or {}).get("prompt_tokens")
    ttft = (first or t1) - t0
    dec = (toks - 1) / max(1e-9, t1 - (first or t1)) if toks > 1 else 0.0
    return {"ttft_s": round(ttft, 3), "completion_tokens": toks, "prompt_tokens": ptoks, "decode_tok_s": round(dec, 2),
            "wall_s": round(t1 - t0, 2), "text": "".join(text), "reasoning": "".join(reasoning)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8095")
    ap.add_argument("--key", default="")
    ap.add_argument("--effort", default="off")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--prompts", default="code,prose,math")
    ap.add_argument("--long", type=int, default=0, help="also send a prompt of about this many words")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    items = [(n, PROMPTS[n]) for n in a.prompts.split(",") if n]
    if a.long:
        filler = " ".join(f"Sentence {i}: the console streams experts from its SSD and keeps the hottest ones in memory." for i in range(a.long // 14))
        items.append((f"long{a.long}", filler + "\n\nWhat is the sentence number of the last sentence above? Answer with the number only."))
    import threading
    low = {"mib": 1 << 30}
    stop = threading.Event()

    def sample():   # lowest MemAvailable while the requests run (the PS5 has 14 GiB for the OS, the server and the engine)
        while not stop.is_set():
            try:
                with open("/proc/meminfo") as f:
                    for line in f:
                        if line.startswith("MemAvailable:"):
                            low["mib"] = min(low["mib"], int(line.split()[1]) // 1024)
            except OSError:
                pass
            stop.wait(0.25)

    threading.Thread(target=sample, daemon=True).start()
    results = []
    for run in range(a.runs):
        for name, prompt in items:
            body = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens, "stream": True,
                    "stream_options": {"include_usage": True}, "temperature": 0.7 if a.effort == "off" else 1.0, "top_p": 0.8 if a.effort == "off" else 0.95,
                    "reasoning_effort": a.effort}
            r = stream(a.url, a.key, body)
            r.update({"name": name, "run": run})
            results.append(r)
            print(f"run {run} {name:>9}: prompt {r['prompt_tokens']}, ttft {r['ttft_s']:6.2f} s, {r['completion_tokens']:5d} tokens, "
                  f"decode {r['decode_tok_s']:6.2f} tok/s  | {r['text'][:90]!r}", flush=True)
    by = {}
    for r in results:
        if r["run"] > 0 or a.runs == 1:
            by.setdefault(r["name"], []).append(r["decode_tok_s"])
    stop.set()
    print("median decode tok/s (warm runs):", {k: statistics.median(v) for k, v in by.items()})
    print(f"lowest MemAvailable during the requests: {low['mib']} MiB")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
