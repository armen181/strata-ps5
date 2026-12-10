#!/usr/bin/env python3
"""Fast speed check (about 1-2 minutes): decode-only cost per token.

Runs the probe prompt twice on the running title: once with max_tokens 1
(prefill only) and once with max_tokens N+1. The difference of the two
profiles is N decode tokens. Run it right after a relaunch so both requests
start from the same cache state as earlier checks.

Prints decode t/s, ms per token, the stage split per token, cache hit rate,
expert misses per token, predictions, and the first words of the answer (the
answer must not change for an exact-routing change).
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def wait_loaded(host, timeout=300):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            with urllib.request.urlopen(f"http://{host}:8080/health", timeout=5) as r:
                h = json.loads(r.read())
            if "memory_plan" in h:
                return h
        except Exception:
            pass
        time.sleep(2)
    raise SystemExit("title did not finish loading")


def probe(host, tokens, out, prompt_file, speculation=None):
    cmd = [sys.executable, str(HERE / "probe.py"), "--host", host, "--max-tokens", str(tokens), "--out", str(out)]
    if prompt_file:
        cmd += ["--prompt-file", prompt_file]
    if speculation:
        cmd += ["--speculation", speculation]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"probe failed: {r.stdout[-800:]} {r.stderr[-800:]}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True)
    p.add_argument("--host", default="<ps5-ip>")
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--prompt-file")
    p.add_argument("--speculation", help='JSON for the request, e.g. {"kind":"mtp","max_draft_tokens":2}')
    p.add_argument("--out-dir", default=str(HERE.parents[1] / "results" / "perf-2026-11-10"))
    a = p.parse_args()
    out = Path(a.out_dir)
    pre, full = out / f"{a.label}-prefill-only.json", out / f"{a.label}-decode{a.tokens}.json"
    for f in (pre, full):
        if f.exists():
            raise SystemExit(f"{f} exists; choose a new --label")
    h = wait_loaded(a.host)
    probe(a.host, 1, pre, a.prompt_file)
    probe(a.host, a.tokens + 1, full, a.prompt_file, a.speculation)
    A = json.loads(pre.read_text())["strata"]
    full_json = json.loads(full.read_text())
    B = full_json["strata"]
    n = full_json["usage"]["completion_tokens"] - 1
    I = lambda s, k: s["profile"]["intervals"].get(k, {}).get("total_s", 0.0)
    wall = I(B, "request.total") - I(A, "request.total")
    per = lambda k: 1000 * (I(B, k) - I(A, k)) / n
    d = lambda k: B.get(k, 0) - A.get(k, 0)
    hits, misses = d("cache_hits"), d("cache_misses")
    print(f"{a.label}: build {B.get('build')}  decode {n / wall:.3f} t/s  {1000 * wall / n:.0f} ms/token")
    print("  per token ms: " + "  ".join(f"{k.split('.')[-1].replace('_s', '')} {per(k):.0f}" for k in (
        "moe.wait_s", "gpu.busy_s", "gpu.fence_wait_s", "trunk.hc_s", "trunk.gdn_s", "trunk.qsa_s",
        "moe.experts_s", "moe.cpu_s", "engine.head_s")))
    print(f"  cache hit {100 * hits / max(1, hits + misses):.1f}%  misses/token {misses / n:.0f}  "
          f"predicted/token {d('cache_prediction_submitted') / n:.0f}  used/token {d('cache_prediction_hits') / n:.0f}  "
          f"submits/token {d('submits') / n:.0f}")
    if a.speculation:
        print(f"  speculation {json.dumps(B.get('speculation'))[:300]}")
    print(f"  prefill {A.get('prefill_tps', 0):.2f} t/s  slots {B.get('expert_cache_slots')}  "
          f"text {full_json['choices'][0]['message']['content'][:60]!r}")


if __name__ == "__main__":
    main()
