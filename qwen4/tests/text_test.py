#!/usr/bin/env python3
"""text_test.py: one greedy text request to the local server; prints the sha1 of the answer, its length and the time."""
import hashlib, json, sys, time, urllib.request
q = sys.argv[1] if len(sys.argv) > 1 else "Write a Python function that merges two sorted lists, with a short explanation."
body = {"model": "qwen4", "max_tokens": 300, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": q}]}
t0 = time.time()
req = urllib.request.Request("http://127.0.0.1:8095/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=600))
a = r["choices"][0]["message"]["content"]
print(f"answer sha1 {hashlib.sha1(a.encode()).hexdigest()[:12]}, {r['usage']['completion_tokens']} tokens, {time.time() - t0:.1f} s")
