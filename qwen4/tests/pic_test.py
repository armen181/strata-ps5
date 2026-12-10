#!/usr/bin/env python3
"""pic_test.py PICTURE QUESTION: one picture + question to the local Qwen4 server, greedy; prints time, answer, usage
and the lowest MemAvailable seen while the request ran."""
import base64, json, sys, threading, time, urllib.request

pic, q = sys.argv[1], sys.argv[2]
b64 = base64.b64encode(open(pic, "rb").read()).decode()
body = {"model": "qwen4", "max_tokens": 200, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                                                   {"type": "text", "text": q}]}]}


def mem():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) // 1024


low = [mem()]
done = threading.Event()


def watch():
    while not done.is_set():
        low[0] = min(low[0], mem())
        time.sleep(0.2)


threading.Thread(target=watch, daemon=True).start()
t0 = time.time()
try:
    req = urllib.request.Request("http://127.0.0.1:8095/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    ans = r["choices"][0]["message"]["content"]
    print(f"{time.time() - t0:.1f} s | {ans[:400]!r} | usage {r.get('usage')} | lowest MemAvailable {low[0]} MiB")
except Exception as e:
    print(f"{time.time() - t0:.1f} s | FAILED: {e} | lowest MemAvailable {low[0]} MiB")
finally:
    done.set()
