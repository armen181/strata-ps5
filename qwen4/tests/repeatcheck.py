#!/usr/bin/env python3
"""repeatcheck.py CONFIG.json TAG [--n 40] [--tokens 48] [--env K=V ...] [--restart-every 0] [--src STRATA_TREE] [--lines 440] [--follow DIR]

Does the same prompt give bit-identical results every time?  One server with CONFIG.json (no pictures, prompt cache off); the same ~8K-token
prompt --n times.  The first request's answer is recorded (STRATA_DUMP_TOKENS_DIR); every later one is forced to the same tokens
(STRATA_FOLLOW_DIR) and logs a hash of every row's full logits (STRATA_FOLLOW_LOGPOS + STRATA_LOGPOS_HASH).  Prints, per request,
the first position whose hash differs from the majority's.  Nothing else may use the GPU meanwhile (stop qwen4.service first).
Exit code 0: all identical.  --env STRATA_PLE_FENCE=0 --env STRATA_TEST_PLE_DELAY_US=4000 shows the bug this test was written for
(every request wrong, so compare its rows.tsv with a good run's).
"""
import argparse, collections, json, os, shutil, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("tag"); ap.add_argument("--n", type=int, default=40); ap.add_argument("--tokens", type=int, default=48)
ap.add_argument("--env", action="append", default=[]); ap.add_argument("--restart-every", type=int, default=0)
ap.add_argument("--src", default="/data/build/q4/Strata-v0229"); ap.add_argument("--args", default="")
ap.add_argument("--lines", type=int, default=440)   # of the prompt, ~20 tokens each
ap.add_argument("--follow", default="")             # an earlier run's directory: the same forced answer, to compare two configs
a = ap.parse_args()
P = "/data/build/q4/ps5"; D = f"{P}/results/repeat/{a.tag}-{int(time.time())}"; os.makedirs(D + "/follow")
if a.follow: shutil.copytree(a.follow + "/follow", D + "/follow", dirs_exist_ok=True)
c = json.load(open(a.base))
c["env"].update({"STRATA_DUMP_TOKENS_DIR": D + "/follow", "STRATA_FOLLOW_DIR": D + "/follow", "STRATA_FOLLOW_LOGPOS": D + "/rows.tsv",
                 "STRATA_LOGPOS_TOPK": "3", "STRATA_LOGPOS_HASH": "1"})
for kv in a.env:
    k, v = kv.split("=", 1); c["env"][k] = v
g = c["args"]; g[g.index("--prompt-cache") + 1] = "0"; g += a.args.split()
c["log"] = D + "/engine.log"; c.pop("vision", None)
if "--vision" in g: g.remove("--vision")
cfg = D + "/config.json"; json.dump(c, open(cfg, "w"), indent=1)
env = dict(os.environ, Q4_SRC=a.src)
def serve(x): return subprocess.run([P + "/q4serve.sh", x] + ([cfg] if x == "start" else []), env=env, capture_output=True, text=True)
w = ("the engine reads experts from its drive while a station keeps measured values near bridge river light and the user asks for a "
     "short summary of every line with numbers dates names and units so that nothing is lost between two pages of the report").split()
doc = "\n".join(f"{i}: " + " ".join(w[(i * 7 + 3 * j * j + i * i % 11) % len(w)] for j in range(9)) + f" = {i * 37 % 1009}." for i in range(a.lines))
body = json.dumps({"model": "x", "messages": [{"role": "user", "content": doc + "\n\nWrite a detailed summary of this list in several sentences."}],
                   "max_tokens": a.tokens, "temperature": 0, "reasoning_effort": "off"}).encode()
def ask():
    t = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8095/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=1800).read())
    return round(time.time() - t, 1), r["usage"]["prompt_tokens"]
def groups():   # rows per request: a new request starts where the position falls back
    out, last = [], 10 ** 12
    for l in open(D + "/rows.tsv") if os.path.exists(D + "/rows.tsv") else []:
        f = l.rstrip("\n").split("\t"); p = int(f[0])
        if p <= last: out.append([])
        out[-1].append((p, f[-1], f[1], f[3], f[8:-1])); last = p
    return out
s = serve("start"); print(s.stdout.strip().splitlines()[-1][:120] if s.stdout else s.stderr[-300:], flush=True)
if s.returncode: sys.exit(2)
try:
    for i in range(a.n):
        if a.restart_every and i and i % a.restart_every == 0: serve("stop"); serve("start")
        sec, pt = ask()
        if i < 2: print(f"request {i}: {sec} s, {pt} prompt tokens", flush=True)
finally:
    serve("stop")
G = groups(); col = collections.defaultdict(collections.Counter)
for r in G:
    for p, h, *_ in r: col[p][h] += 1
bad = 0
for k, r in enumerate(G):
    d = [(p, t, top) for p, h, tgt, am, *t in r for top in [t] if h != col[p].most_common(1)[0][0]]
    if d: bad += 1; print(f"request {k + 1}: {len(d)} of {len(r)} rows differ, first at position {d[0][0]}: {d[0][1]}")
print(f"RESULT {a.tag}: {len(G)} forced requests, {bad} not bit-identical; rows per request {sorted(set(len(r) for r in G))}; dir {D}")
sys.exit(1 if bad or not G else 0)
