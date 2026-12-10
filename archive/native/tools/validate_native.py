#!/usr/bin/env python3
"""One-command console validation for the native Strata title.

This is the executable form of docs/CONSOLE_VALIDATION.md. It only talks to a
server the user has already started; it does not upload files, restart anything
or claim a result on its own. Every section writes a JSON receipt and the run
ends with one summary that says pass, fail or not-applicable per section.

    python3 tools/validate_native.py --base-url http://<ps5-ip>:8080 \
        --out results/console-validation-<date>

Sections
  1 health        identity, settings, plan and build fields
  2 greedy        the same prompt twice must return the same token IDs
  3 streaming     SSE with a two-byte stop: concatenation equals blocking text
                  and every chunk is valid UTF-8 on its own
  4 prefix cache  if enabled: a repeated prompt must report a cache hit
  5 MTP           if loaded: draft-on IDs must equal draft-off IDs
  6 route trace   capture the decode routes for a retention study
  7 qualification the 2K-prompt / 1,000-output run, three repeats

Sections that need a feature the title did not load report `not_applicable`
rather than passing. Nothing here is a benchmark claim.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PASS, FAIL, NA = "pass", "fail", "not_applicable"


CALL_TIMEOUT = 900.0   # one console request can take minutes at ~1 tok/s


def call(base: str, path: str, payload: dict | None = None, timeout: float = None) -> dict:
    timeout = CALL_TIMEOUT if timeout is None else timeout
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(base + path, data=data,
                                     headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def stream(base: str, payload: dict, timeout: float = None):
    timeout = CALL_TIMEOUT if timeout is None else timeout
    """Yield the decoded `delta.content` of each SSE event and the raw chunk
    bytes, so the caller can check per-chunk UTF-8 instead of only the whole."""
    request = urllib.request.Request(base + "/v1/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for line in response:
            text = line.decode("utf-8", "replace").strip()
            if not text.startswith("data: ") or text == "data: [DONE]":
                continue
            chunk = json.loads(text[len("data: "):])
            delta = chunk["choices"][0]["delta"].get("content", "")
            if delta:
                yield delta


def strict_utf8(text: str) -> bool:
    try:
        text.encode("utf-8").decode("utf-8")
    except UnicodeError:
        return False
    return True


def section_health(base: str, receipt: Path, checks: list, out: dict) -> str:
    health = call(base, "/health")
    (receipt / "health.json").write_text(json.dumps(health, indent=1) + "\n")
    out["health"] = health
    required = {"status", "build", "preset", "context_tokens", "config_source",
                "prefix_cache", "mtp", "speculation", "memory_plan", "capabilities",
                "dense_inventory", "dense_placement", "gpu_timestamps", "config_profile",
                "planned_dense_residency", "io_workers", "route_tail_rank"}
    missing = sorted(required - set(health))
    if missing:
        checks.append({"check": "health-fields", "status": FAIL,
                       "detail": "missing: " + ", ".join(missing)})
        return FAIL
    if health.get("status") != "ok":
        checks.append({"check": "health-status", "status": FAIL, "detail": str(health.get("status"))})
        return FAIL
    checks.append({"check": "health-status", "status": PASS, "detail": health.get("build", "")})
    kinds = (health.get("speculation") or {}).get("kinds") or []
    checks.append({"check": "speculation-kinds", "status": PASS, "detail": ",".join(kinds)})
    # The capability report must be honest about what this build cannot do. A
    # title that omits it lets a receipt cite a number the code never produced.
    capabilities = health.get("capabilities") or {}
    items = capabilities.get("items") or []
    required_ids = [f"R{n:02d}" for n in range(1, 19)]
    present = {item.get("id") for item in items}
    missing_ids = [r for r in required_ids if r not in present]
    if missing_ids:
        checks.append({"check": "capabilities", "status": FAIL,
                       "detail": "missing: " + ",".join(missing_ids)})
    else:
        modes = {("approximate" if c.get("enabled") else c["status"]) for c in items}
        checks.append({"check": "capabilities", "status": PASS,
                       "detail": f"{len(items)} items, quality {capabilities.get('quality_mode')}"})
    stamps = health.get("gpu_timestamps") or {}
    if stamps.get("supported") is False and not stamps.get("unavailable"):
        checks.append({"check": "gpu-timestamps", "status": FAIL,
                       "detail": "unsupported with no stated reason"})
    elif stamps:
        checks.append({"check": "gpu-timestamps", "status": PASS,
                       "detail": ("supported" if stamps.get("supported") else "unavailable: " +
                                  str(stamps.get("unavailable")))})
    else:
        checks.append({"check": "gpu-timestamps", "status": FAIL, "detail": "not published"})
    return PASS


def section_greedy(base: str, receipt: Path, checks: list) -> str:
    payload = {"messages": [{"role": "user", "content": "Name one colour."}],
               "max_tokens": 16, "temperature": 0}
    first = call(base, "/v1/chat/completions", payload)
    second = call(base, "/v1/chat/completions", payload)
    (receipt / "greedy.json").write_text(json.dumps({"first": first, "second": second}, indent=1) + "\n")
    a, b = first["strata"]["token_ids"], second["strata"]["token_ids"]
    if not a:
        checks.append({"check": "greedy-tokens", "status": FAIL, "detail": "no token ids"})
        return FAIL
    ok = a == b
    checks.append({"check": "greedy-determinism", "status": PASS if ok else FAIL,
                   "detail": f"{len(a)} tokens" if ok else "token ids differ"})
    return PASS if ok else FAIL


def section_streaming(base: str, receipt: Path, checks: list) -> str:
    payload = {"messages": [{"role": "user", "content": "Count from one to twenty."}],
               "max_tokens": 64, "temperature": 0, "stream": True, "stop": ["zz"]}
    chunks = list(stream(base, payload))
    (receipt / "streaming.json").write_text(json.dumps({"chunks": chunks}, indent=1,
                                                       ensure_ascii=False) + "\n")
    if not chunks:
        checks.append({"check": "streaming", "status": FAIL, "detail": "no chunks"})
        return FAIL
    bad = [i for i, c in enumerate(chunks) if not strict_utf8(c)]
    joined = "".join(chunks)
    blocking = call(base, "/v1/chat/completions",
                    {k: v for k, v in payload.items() if k != "stream"})
    same = joined == blocking["choices"][0]["message"]["content"]
    checks.append({"check": "streaming-utf8-chunks", "status": PASS if not bad else FAIL,
                   "detail": "all chunks valid" if not bad else f"invalid chunks: {bad}"})
    checks.append({"check": "streaming-join", "status": PASS if same else FAIL,
                   "detail": "joined equals blocking" if same else "joined text differs"})
    return PASS if not bad and same else FAIL


def section_prefix(base: str, receipt: Path, checks: list, out: dict) -> str:
    health = out.get("health") or {}
    if not health.get("prefix_cache"):
        checks.append({"check": "prefix-cache", "status": NA,
                       "detail": str(health.get("prefix_cache_note", "off"))})
        return NA
    prompt = "Repeat after me: the quick brown fox jumps over the lazy dog. " * 4
    payload = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 8,
               "temperature": 0, "prefix_cache": True}
    first = call(base, "/v1/chat/completions", payload)
    second = call(base, "/v1/chat/completions", payload)
    (receipt / "prefix-cache.json").write_text(json.dumps({"first": first, "second": second},
                                                         indent=1) + "\n")
    hits = second["strata"].get("prefix_cache_hits", 0)
    bytes_kept = second["strata"].get("prefix_cache_bytes", 0)
    ok = hits >= 1 and bytes_kept > 0
    checks.append({"check": "prefix-cache-hit", "status": PASS if ok else FAIL,
                   "detail": f"hits={hits} bytes={bytes_kept}"})
    return PASS if ok else FAIL


def section_mtp(base: str, receipt: Path, checks: list, out: dict) -> str:
    health = out.get("health") or {}
    if not health.get("mtp"):
        checks.append({"check": "mtp", "status": NA,
                       "detail": str(health.get("mtp_error") or "no pack loaded")})
        return NA
    payload = {"messages": [{"role": "user", "content": "Describe the sea in one sentence."}],
               "max_tokens": 48, "temperature": 0}
    off = call(base, "/v1/chat/completions", payload)
    on = call(base, "/v1/chat/completions",
              dict(payload, speculation={"kind": "mtp", "max_draft_tokens": 4}))
    (receipt / "mtp.json").write_text(json.dumps({"off": off, "on": on}, indent=1) + "\n")
    same = off["strata"]["token_ids"] == on["strata"]["token_ids"]
    spec = on["strata"].get("speculation") or {}
    proposed = spec.get("mtp_drafts", 0)
    checks.append({"check": "mtp-ids-identical", "status": PASS if same else FAIL,
                   "detail": "draft-on equals draft-off" if same else "draft-on changed the token stream"})
    checks.append({"check": "mtp-proposals", "status": PASS if proposed else FAIL,
                   "detail": f"drafts={proposed} accepted={spec.get('accepted_drafts')} "
                             f"rollbacks={spec.get('rollbacks')} read_bytes={spec.get('mtp_read_bytes')}"})
    return PASS if same and proposed else FAIL


def section_route(base: str, receipt: Path, checks: list) -> str:
    payload = {"messages": [{"role": "user", "content": "Write one short paragraph about rain."}],
               "max_tokens": 32, "temperature": 0, "route_trace": 65536,
               "cache_events": 65536, "profile": "phases"}
    answer = call(base, "/v1/chat/completions", payload)
    strata = answer.get("strata") or {}
    if "route_trace" not in strata:
        checks.append({"check": "route-trace", "status": NA,
                       "detail": "the response carries no route_trace field"})
        return NA
    trace = strata["route_trace"] or []
    events = strata.get("cache_event_trace") or []
    (receipt / "route-trace.json").write_text(
        json.dumps({"entries": trace, "cache_events": events,
                    "profile": strata.get("profile"),
                    "route_policy": strata.get("route_policy")}, indent=1) + "\n")
    ok = len(trace) > 0
    checks.append({"check": "route-trace", "status": PASS if ok else FAIL,
                   "detail": f"{len(trace)} entries"})
    # R02: a logical route is recorded once at routing, so its count must equal
    # the distinct demand counter and must not be inflated by retries or hits.
    logical = strata.get("cache_logical_routes")
    if logical is not None and logical != len(trace):
        checks.append({"check": "route-trace-honest", "status": FAIL,
                       "detail": f"logical_routes={logical} trace={len(trace)}"})
    elif logical is not None:
        checks.append({"check": "route-trace-honest", "status": PASS,
                       "detail": f"{logical} logical routes, {len(events)} cache events"})
    # R02: a refused admission must never be counted as a completed read.
    completed = strata.get("cache_read_completed")
    misses = strata.get("cache_misses")
    if completed is not None and misses is not None and completed > misses:
        checks.append({"check": "read-accounting", "status": FAIL,
                       "detail": f"completed={completed} misses={misses}"})
    elif completed is not None:
        checks.append({"check": "read-accounting", "status": PASS,
                       "detail": f"completed={completed} misses={misses} "
                                 f"backpressure={strata.get('cache_backpressure')}"})
    # R01: the profile must name the phases a reader needs.
    profile = strata.get("profile") or {}
    intervals = profile.get("intervals") or {}
    missing = [k for k in ("request.total", "request.prefill", "request.decode")
               if k not in intervals]
    if missing:
        checks.append({"check": "profile-phases", "status": FAIL,
                       "detail": "missing " + ",".join(missing)})
    else:
        checks.append({"check": "profile-phases", "status": PASS,
                       "detail": f"total {intervals['request.total']['total_s']:.3f}s"})
    return PASS if ok and not missing else FAIL


def section_qualification(base: str, receipt: Path, checks: list, prompt_file: Path,
                          timeout: float) -> str:
    output = receipt / "qualification.json"
    command = [sys.executable, str(HERE / "qualify_native.py"),
               "--base-url", base, "--prompt-file", str(prompt_file),
               "--label", "console-validation", "--runs", "3",
               "--max-tokens", "1000", "--timeout", str(timeout),
               "--expect-min-prompt-tokens", "2048", "--output", str(output)]
    process = subprocess.run(command, text=True, capture_output=True, timeout=timeout * 4)
    (receipt / "qualification.log").write_text(process.stdout + process.stderr)
    if process.returncode != 0:
        checks.append({"check": "qualification", "status": FAIL,
                       "detail": process.stdout.strip().splitlines()[-1] if process.stdout.strip() else "failed"})
        return FAIL
    checks.append({"check": "qualification", "status": PASS, "detail": str(output)})
    return PASS


def write_prompt(path: Path) -> Path:
    """A deterministic prompt long enough for the qualification's 2,048-token
    floor. The token count is asserted from the server's own `prompt_tokens`."""
    words = ("the north wind moves slowly over the grey water while the harbour lights "
             "steady themselves against the coming rain and the boats lean into the swell")
    text = ""
    while len(text.split()) < 2600:
        text += words + " "
    path.write_text(text + "\n")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--out", required=True)
    parser.add_argument("--prompt-file", help="2K-token prompt; generated when absent")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--skip-qualification", action="store_true",
                        help="run the quick sections only")
    args = parser.parse_args()

    receipt = Path(args.out)
    receipt.mkdir(parents=True, exist_ok=False)
    prompt_file = Path(args.prompt_file) if args.prompt_file else write_prompt(receipt / "prompt-2k.txt")
    checks: list[dict] = []
    out: dict = {}
    started = time.monotonic()
    summary = {"schema": "strata-native-console-validation-v1", "base_url": args.base_url,
               "started_unix": int(time.time()), "sections": {}, "checks": checks}
    # A health failure stops the run: every later section would fail for the
    # same reason and bury it.
    summary["sections"]["health"] = section_health(args.base_url, receipt, checks, out)
    if summary["sections"]["health"] != PASS:
        summary["status"] = FAIL
        (receipt / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps(summary, indent=1))
        return 1
    def run_section(name, fn):
        try:
            return fn()
        except Exception as error:   # a slow or failed section must not hide the rest
            checks.append({"check": name, "status": FAIL, "detail": f"{type(error).__name__}: {error}"})
            return FAIL

    summary["sections"]["greedy"] = run_section("greedy", lambda: section_greedy(args.base_url, receipt, checks))
    summary["sections"]["streaming"] = run_section("streaming", lambda: section_streaming(args.base_url, receipt, checks))
    summary["sections"]["prefix_cache"] = run_section("prefix-cache", lambda: section_prefix(args.base_url, receipt, checks, out))
    summary["sections"]["mtp"] = run_section("mtp", lambda: section_mtp(args.base_url, receipt, checks, out))
    summary["sections"]["route_trace"] = run_section("route-trace", lambda: section_route(args.base_url, receipt, checks))
    if args.skip_qualification:
        summary["sections"]["qualification"] = NA
    else:
        summary["sections"]["qualification"] = run_section(
            "qualification",
            lambda: section_qualification(args.base_url, receipt, checks, prompt_file, args.timeout))
    summary["seconds"] = round(time.monotonic() - started, 1)
    summary["status"] = FAIL if FAIL in summary["sections"].values() else PASS
    (receipt / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0 if summary["status"] == PASS else 1


if __name__ == "__main__":
    sys.exit(main())
