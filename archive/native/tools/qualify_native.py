#!/usr/bin/env python3
"""Repeatable native Strata qualification receipt.

The tool is intentionally passive: it only sends requests to a server the user
has already started. It does not contact the console, upload files or claim a
result on its own. Every run records the build identifier, prompt/completion
token counts, raw token IDs, stop reason, timings, cache/read/dispatch counters
and memory figures from the response's `strata` object.

Example:
  python3 tools/qualify_native.py --base-url http://<ps5-ip>:8080 \
      --prompt-file prompts/two-k.txt --label native-candidate --runs 3 \
      --output results/qualification-native-candidate.json

Use `ignore_eos:true` so a nominal 1,000-token request really runs 1,000
evaluations unless a stop string ends it. The receipt marks that field.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone


def request(base_url, payload, timeout):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
    elapsed = time.monotonic() - started
    return raw, elapsed


def health(base_url, timeout):
    with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=timeout) as response:
        return json.loads(response.read())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--prompt-file", help="prompt text file (UTF-8)")
    parser.add_argument("--prompt", help="inline prompt text")
    parser.add_argument("--label", default="unlabelled")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=1000)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--expect-build", help="reject a different build id")
    parser.add_argument("--expect-model", help="reject a different model name")
    parser.add_argument("--expect-preset", default="any",
                        help="require this effective GPU preset (or 'any')")
    parser.add_argument("--expect-prompt-tokens", type=int, default=0,
                        help="require exactly this many prompt tokens (the Linux fixture uses 2048)")
    parser.add_argument("--expect-min-prompt-tokens", type=int, default=2048,
                        help="minimum prompt tokens; superseded by --expect-prompt-tokens")
    parser.add_argument("--profile", default="phases",
                        help="profile detail per request: off, counters or phases")
    parser.add_argument("--route-trace", type=int, default=0,
                        help="capture this many logical route records per run (0 disables)")
    parser.add_argument("--cache-events", type=int, default=0,
                        help="capture this many cache-event records per run (0 uses the title default)")
    parser.add_argument("--expect-route-policy", default="full",
                        help="require this effective route policy label (or 'any')")
    parser.add_argument("--allow-short", action="store_true",
                        help="record but do not fail a short prompt or an early stop")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.prompt_file:
        prompt = open(args.prompt_file, encoding="utf-8").read()
    elif args.prompt:
        prompt = args.prompt
    else:
        parser.error("one of --prompt-file or --prompt is required")
    if not prompt:
        parser.error("prompt is empty")
    if args.max_tokens <= 0 or args.max_tokens > 1000:
        parser.error("--max-tokens must be 1..1000 for qualification")

    receipt = {
        "schema": "strata-native-qualification-v1",
        "label": args.label,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url,
        "requested": {
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "top_k": 1,
            "seed": args.seed,
            "ignore_eos": True,
            "runs": args.runs,
            "expect_min_prompt_tokens": args.expect_min_prompt_tokens,
            "expect_prompt_tokens": args.expect_prompt_tokens,
            "profile": args.profile,
            "route_trace": args.route_trace,
            "cache_events": args.cache_events,
        },
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "runs": [],
    }

    status = health(args.base_url, args.timeout)
    receipt["health"] = status
    build = status.get("build", "")
    if args.expect_build and build != args.expect_build:
        print(f"build mismatch: expected {args.expect_build}, got {build}", file=sys.stderr)
        return 2
    if args.expect_model and status.get("model") != args.expect_model:
        print(f"model mismatch: expected {args.expect_model}, got {status.get('model')}", file=sys.stderr)
        return 2
    # The effective device-stage selection must be reported by the running
    # title. Requiring it makes a receipt name the configuration it measured
    # instead of relying on an out-of-band note.
    preset = status.get("preset")
    receipt["preset"] = preset
    receipt["gpu_stages"] = {key: status.get(key) for key in (
        "gpu_qsa_norm", "gpu_qsa_pool", "gpu_qsa_scores", "gpu_qsa_select",
        "gpu_qsa_attention", "gpu_hc", "gpu_ple") if key in status}
    if args.expect_preset != "any" and preset != args.expect_preset:
        print(f"preset mismatch: expected {args.expect_preset}, got {preset}", file=sys.stderr)
        return 2
    receipt["model"] = status.get("model")
    receipt["model_sha256"] = status.get("model_sha256")

    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "top_k": 1,
        "seed": args.seed,
        "ignore_eos": True,
        "stream": False,
    }
    if args.profile in ("off", "counters", "phases"):
        payload["profile"] = args.profile
    if args.route_trace:
        payload["route_trace"] = args.route_trace
    if args.cache_events:
        payload["cache_events"] = args.cache_events

    failed = False
    for index in range(args.runs):
        started = datetime.now(timezone.utc).isoformat()
        try:
            raw, elapsed = request(args.base_url, payload, args.timeout)
            answer = json.loads(raw)
            strata = answer.get("strata", {})
            usage = answer.get("usage", {})
            choice = (answer.get("choices") or [{}])[0]
            ids = strata.get("token_ids", [])
            run = {
                "index": index,
                "started_utc": started,
                "build": strata.get("build", build),
                "preset": strata.get("preset", preset),
                "model": answer.get("model"),
                "finish_reason": choice.get("finish_reason"),
                "stop": strata.get("stop"),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "evaluated_tokens": strata.get("evaluated_tokens"),
                "committed_tokens": strata.get("committed_tokens"),
                "token_ids": ids,
                "token_ids_count": len(ids),
                "token_ids_sha256": hashlib.sha256(
                    ",".join(str(v) for v in ids).encode()).hexdigest(),
                "wall_s": elapsed,
                "response_sha256": hashlib.sha256(raw).hexdigest(),
                "strata": strata,
            }
            problems = []
            if run["build"] != build:
                problems.append("response build differs from /health")
            if args.expect_preset != "any" and run["preset"] != args.expect_preset:
                problems.append("response preset differs from /health")
            if args.expect_prompt_tokens:
                # An exact count is what makes two runs comparable: a chat
                # template change moves the prompt by a few tokens, and a
                # minimum-only check cannot see that.
                if run["prompt_tokens"] != args.expect_prompt_tokens and not args.allow_short:
                    problems.append("prompt token count differs from the exact expectation")
            elif run["prompt_tokens"] < args.expect_min_prompt_tokens and not args.allow_short:
                problems.append("prompt is shorter than requested")
            # The quality mode must be named, not inferred from speed.
            if args.expect_route_policy != "any":
                if strata.get("route_policy") != args.expect_route_policy:
                    problems.append("route policy differs from the expectation")
            # A profile receipt must be present when asked for, and it must name
            # the phases a reader needs.
            if args.profile == "phases":
                profile = strata.get("profile")
                if not isinstance(profile, dict):
                    problems.append("no profile object in the response")
                else:
                    for key in ("request.total", "request.prefill", "request.decode"):
                        if key not in (profile.get("intervals") or {}):
                            problems.append("profile lacks " + key)
            # GPU timestamps are reported as unavailable with a reason, never as
            # zero shader time.
            stamps = strata.get("gpu_timestamps") or {}
            if stamps.get("supported") is True:
                if not stamps.get("period_ns"):
                    problems.append("GPU timestamps claim support without a period")
            elif stamps and not stamps.get("unavailable"):
                problems.append("GPU timestamps are unsupported with no reason")
            if run["completion_tokens"] != args.max_tokens:
                problems.append("completion did not reach max_tokens")
            if len(ids) != run["completion_tokens"]:
                problems.append("raw token ID count differs from completion_tokens")
            if run["stop"] != "length" and not args.allow_short:
                problems.append("finish was not length")
            # The engine reports how many emitted tokens advanced the trunk.
            # Prompt + that count must equal the committed length; the final
            # sampled token is deliberately unevaluated.
            if run["evaluated_tokens"] is not None and run["committed_tokens"] is not None:
                if run["prompt_tokens"] + run["evaluated_tokens"] != run["committed_tokens"]:
                    problems.append("prompt + evaluated tokens differs from committed tokens")
            # Streaming and stop matching depend on the service being able to
            # release text incrementally; a receipt that never sees the flag
            # cannot tell which service it measured.
            if status.get("streaming") is not True:
                problems.append("health response has no streaming capability flag")
            run["route_policy"] = strata.get("route_policy")
            run["route_approximate_dropped"] = strata.get("route_approximate_dropped")
            run["route_tail_skipped"] = strata.get("route_tail_skipped")
            run["profile"] = strata.get("profile")
            run["gpu_timestamps"] = strata.get("gpu_timestamps")
            run["problems"] = problems
            if problems:
                failed = True
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            run = {
                "index": index,
                "started_utc": started,
                "error": f"{type(error).__name__}: {error}",
            }
            problems = ["request failed"]
            failed = True
        receipt["runs"].append(run)
        print(json.dumps({"index": index, "ok": not problems, "run": {
            k: run.get(k) for k in ("prompt_tokens", "completion_tokens", "stop",
                                    "wall_s", "token_ids_count", "problems", "error")
            if k in run}}), flush=True)

    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    receipt["status"] = "error" if failed else "ok"
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")
    print(f"wrote {args.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
