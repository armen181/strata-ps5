#!/usr/bin/env python3
"""One profiled greedy request against the native title; prints a speed summary.

Saves the full response JSON so every number can be traced back. Decode rate is
(completion_tokens - 1) / decode seconds as the engine reports them; the first
token comes from prefill.
"""
import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPT = ("Write a Python function that parses a CSV file of orders (id, customer, amount, date) "
          "and returns the total amount per customer per month. Explain each step.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="<ps5-ip>")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--prompt-file")
    p.add_argument("--profile", default="phases")
    p.add_argument("--speculation", help='JSON, e.g. {"kind":"mtp","max_draft_tokens":4}')
    p.add_argument("--extra", help="JSON merged into the request")
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--out", required=True, help="response JSON path (must not exist)")
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    prompt = Path(a.prompt_file).read_text() if a.prompt_file else a.prompt
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens,
            "temperature": 0, "top_k": 1, "seed": 1, "ignore_eos": True, "stream": False,
            "profile": a.profile}
    if a.speculation:
        body["speculation"] = json.loads(a.speculation)
    if a.extra:
        body.update(json.loads(a.extra))
    req = urllib.request.Request(f"http://{a.host}:8080/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=a.timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as error:
        raise SystemExit(f"HTTP {error.code}: {error.read()[:2000].decode(errors='replace')}")
    wall = time.monotonic() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw)
    d = json.loads(raw)
    s = d.get("strata", {})
    u = d.get("usage", {})
    n = u.get("completion_tokens", 0)
    summary = {"build": s.get("build"), "wall_s": round(wall, 2), "prompt_tokens": u.get("prompt_tokens"),
               "completion_tokens": n}
    for k in ("prefill_ms", "decode_ms", "ttft_ms", "total_ms", "queue_ms"):
        if k in s:
            summary[k] = s[k]
    dec = s.get("decode_ms")
    if dec and n > 1:
        summary["decode_tps"] = round((n - 1) / (dec / 1000), 4)
    if s.get("prefill_ms") and u.get("prompt_tokens"):
        summary["prefill_tps"] = round(u["prompt_tokens"] / (s["prefill_ms"] / 1000), 3)
    for k in ("model_read_bytes", "dispatches", "submits", "head_evaluations", "cache_hits", "cache_misses",
              "route_policy", "storage_ms", "trunk_ms", "head_ms", "speculation"):
        if k in s:
            summary[k] = s[k]
    if s.get("model_read_bytes") and n:
        summary["read_MB_per_token"] = round(s["model_read_bytes"] / max(1, n + u.get("prompt_tokens", 0)) / 1e6, 1)
    prof = s.get("profile") or {}
    iv = prof.get("intervals") or {}
    summary["intervals_s"] = {k: (round(v.get("s", v.get("seconds", 0)), 3) if isinstance(v, dict) else v)
                              for k, v in iv.items()}
    summary["counters"] = prof.get("counters")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
