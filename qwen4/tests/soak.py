#!/usr/bin/env python3
"""soak.py MINUTES [--seed 1] [--port 8095] [--big 1]: does the server survive mixed use?  Random steps against one running server:
chat turns in a growing conversation, new prompts of 1K-60K tokens, pictures (their text is checked), a picture followed at once by a
long prompt, clients that leave while the prompt is read or while the answer streams, three requests at once, pauses longer than the
picture reader's idle time, and --big prompts of 250K tokens.  After every step: the engine is the same process, the server answers,
37*43 is 1591 (every 4th step).  One line a step; exit code 1 on any failure.  --seed repeats the same order."""
import argparse, base64, http.client, json, random, subprocess, sys, threading, time

ap = argparse.ArgumentParser(); ap.add_argument("minutes", type=float); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--port", type=int, default=8095); ap.add_argument("--big", type=int, default=1)
ap.add_argument("--pics", default="/data/build/q4/Strata-v0229/terminal/tools/qwen35/pictures")
a = ap.parse_args(); R = random.Random(a.seed)
W = "console drive station value bridge river light engine window copper garden signal north paper winter bottle music harbor stone cloud".split()
ASK = ["Summarize the text above in five sentences.", "Write a Python function that parses such lines, with tests.", "Tell a short story with these words.",
       "Explain how a suspension bridge carries load.", "Which words appear most often? Explain.", "Erkläre auf Deutsch, worum es geht."]
fails, low = [], [10**9]


def mem():
    return next(int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))


def watch():
    while True:
        low[0] = min(low[0], mem()); time.sleep(0.3)


def pid():
    return subprocess.run(["pgrep", "-x", "strata-host"], capture_output=True, text=True).stdout.split()


def text(tokens):
    n, out = 0, []
    while n < tokens:
        out.append(f"Note {R.randrange(10**6)}: " + " ".join(R.choice(W) for _ in range(12)) + "."); n += 20
    return "\n".join(out)


def ask(messages, n=300, temp=0.7, leave=None):
    """leave: None, ("prompt", s) = close s seconds after sending, ("answer", k) = close after k pieces of the answer"""
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=900)
    try:
        c.request("POST", "/v1/chat/completions", json.dumps({"model": "qwen4", "messages": messages, "max_tokens": n, "temperature": temp, "stream": True,
                  "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}), {"Content-Type": "application/json"})
        if leave and leave[0] == "prompt":
            time.sleep(leave[1]); return "(left)", 0, 0
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status} {r.read()[:200]}")
        out, k, used, last, gap = "", 0, 0, None, 0.0
        for line in r:
            if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("error"):
                raise RuntimeError(str(d["error"])[:200])
            used = (d.get("usage") or {}).get("prompt_tokens", used)
            t = (d["choices"][0].get("delta") or {}).get("content") if d.get("choices") else None
            if t:
                now = time.time(); gap = max(gap, now - last) if last else 0.0; last = now; out += t; k += 1
                if leave and k >= leave[1]:
                    return "(left)", used, gap
        if not out.strip():
            raise RuntimeError("empty answer")
        return out, used, gap
    finally:
        c.close()


def pic(name, want):
    b = base64.b64encode(open(f"{a.pics}/{name}", "rb").read()).decode()
    return [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}}, {"type": "text", "text": "What text is written in the picture?"}], want


PICS = [("shapes.png", "42"), ("code4217.png", "4217")]
talk = []


def s_chat():
    global talk
    if not talk or len(json.dumps(talk)) > 350000:
        talk = [{"role": "user", "content": text(R.choice([500, 3000, 12000])) + "\n\n" + R.choice(ASK)}]
    else:
        talk.append({"role": "user", "content": R.choice(ASK) + (" " + text(R.choice([100, 2000])) if R.random() < 0.4 else "")})
    o, u, g = ask(talk, R.choice([100, 300, 700])); talk.append({"role": "assistant", "content": o}); return u, g


def s_new(): return ask([{"role": "user", "content": text(R.choice([1000, 5000, 20000, 60000])) + "\n\n" + R.choice(ASK)}], 250)[1:]


def s_picture():
    global talk
    p, want = pic(*R.choice(PICS)); m = (talk if talk and R.random() < 0.5 else []) + [{"role": "user", "content": p}]
    o, u, g = ask(m, 80, 0)
    if want not in o: raise RuntimeError(f"wrong picture answer: {o[:80]!r}")
    if len(m) > 1: talk = m + [{"role": "assistant", "content": o}]
    return u, g


def s_picture_long(): s_picture(); return ask([{"role": "user", "content": text(R.choice([40000, 90000])) + "\n\n" + R.choice(ASK)}], 200)[1:]


def s_leave():
    for _ in range(3):
        ask([{"role": "user", "content": text(R.choice([2000, 30000])) + "\n\n" + R.choice(ASK)}], 400, leave=R.choice([("prompt", R.uniform(0.2, 12)), ("answer", R.randrange(1, 60))]))
    return 0, 0


def s_three():
    jobs, res = [[{"role": "user", "content": text(R.choice([300, 8000])) + "\n\n" + R.choice(ASK)}] for _ in range(3)], []
    def one(m):
        try: res.append(ask(m, 200))
        except Exception as e: res.append(e)
    ts = [threading.Thread(target=one, args=(m,)) for m in jobs]; [t.start() for t in ts]; [t.join() for t in ts]
    for r in res:
        if isinstance(r, Exception): raise r
    return max(r[1] for r in res), max(r[2] for r in res)


def s_pause(): time.sleep(R.choice([20, 135])); return 0, 0


def s_big():
    o, u, g = ask([{"role": "user", "content": text(102000) + "\nThe secret code is AMBER-FALCON-8265.\n" + text(116000) + "\n\nWhat is the secret code? Only the code."}], 30, 0)
    if "AMBER-FALCON-8265" not in o: raise RuntimeError(f"needle not found: {o[:80]!r}")
    if not 240000 < u < 262000: raise RuntimeError(f"the test prompt had {u} tokens, not about 250K")
    return u, g


STEPS = [(s_chat, 10), (s_new, 4), (s_picture, 4), (s_picture_long, 2), (s_leave, 3), (s_three, 2), (s_pause, 1)]
threading.Thread(target=watch, daemon=True).start()
t0 = time.time(); p0 = pid(); n = 0; worst = (10**9, ""); count = {}; gaps = []
big_at = [a.minutes * 60 * (i + 1) / (a.big + 1) for i in range(a.big)]
while time.time() - t0 < a.minutes * 60:
    f = s_big if big_at and time.time() - t0 > big_at[0] else R.choices([s for s, _ in STEPS], [w for _, w in STEPS])[0]
    if f is s_big: big_at.pop(0)
    n += 1; low[0] = mem(); t = time.time(); err = ""; u = g = 0
    try:
        u, g = f()
        if n % 4 == 0 and "1591" not in (o := ask([{"role": "user", "content": "What is 37*43? Only the number."}], 10, 0)[0]): err = f"37*43 gave {o[:40]!r}"
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    p = pid()
    if p != p0: err += f" THE ENGINE PROCESS CHANGED {p0} -> {p}"; p0 = p
    count[f.__name__[2:]] = count.get(f.__name__[2:], 0) + 1; gaps.append(g)
    if low[0] < worst[0]: worst = (low[0], f"step {n} {f.__name__[2:]}")
    print(f"{int(time.time() - t0):5d} s  {n:3d} {f.__name__[2:]:13s} {time.time() - t:6.1f} s  prompt {u:6d}  longest gap {g:4.1f} s  lowest RAM {low[0]:5d} MiB  {'FAILED ' + err if err else 'ok'}", flush=True)
    if err: fails.append((n, err)); time.sleep(20)
    if len(fails) >= 5: break
print(f"SOAK: {n} steps in {(time.time() - t0) / 60:.0f} min {count}; {len(fails)} failed; lowest RAM {worst[0]} MiB ({worst[1]}); longest gap in an answer {max(gaps):.1f} s")
sys.exit(1 if fails else 0)
