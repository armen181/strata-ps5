#!/usr/bin/env python3
"""gen_run.py OUT.json [url]: the 20 fixed prompts through the served API, greedy (temperature 0), 256 tokens each; the text of every
answer saved for an exact comparison between builds."""
import json, sys, time, urllib.request
out = sys.argv[1]
url = (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8095") + "/v1/chat/completions"
prompts = json.load(open(sys.argv[3] if len(sys.argv) > 3 else "gen_prompts.json"))
res = []
for i, p in enumerate(prompts):
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": p}], "max_tokens": 256, "temperature": 0,
                       "reasoning_effort": "none"}).encode()
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=900))
    txt = r["choices"][0]["message"]["content"]
    ct = r.get("usage", {}).get("completion_tokens", 0)
    res.append({"prompt": p, "text": txt, "tokens": ct, "s": round(time.time() - t0, 2)})
    print(f"{i + 1:2d}: {ct} tokens in {time.time() - t0:.1f} s", flush=True)
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
