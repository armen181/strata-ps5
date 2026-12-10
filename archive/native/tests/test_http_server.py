#!/usr/bin/env python3
"""Host check for the Strata HTTP surface with a stub generator."""
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import unittest

BINARY = sys.argv.pop(1)


class Http(unittest.TestCase):
    def test_endpoints(self):
        process = subprocess.Popen([BINARY], stdout=subprocess.PIPE, text=True)
        try:
            report = json.loads(process.stdout.readline())
            self.assertEqual(report["status"], "ok")
            base = f"http://127.0.0.1:{report['port']}"
            for _ in range(50):
                try:
                    with urllib.request.urlopen(base + "/health", timeout=1) as response:
                        health = json.loads(response.read())
                    break
                except Exception:
                    time.sleep(0.05)
            else:
                self.fail("server did not answer /health")
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["build"], "native-dev")
            self.assertIn("queued_bytes", health)
            self.assertEqual(health["speculation"], {"kinds": ["off", "suffix"], "default": "off"})
            self.assertIs(health["streaming"], True)
            # The title publishes the effective GPU preset and the applied
            # memory plan so a receipt can name the configuration it measured.
            self.assertEqual(health["preset"], "reference")
            self.assertIs(health["gpu_hc"], False)
            self.assertEqual(health["memory_plan"]["required_bytes"], 123)
            with urllib.request.urlopen(base + "/v1/models", timeout=2) as response:
                models = json.loads(response.read())
            self.assertEqual(models["data"][0]["id"], "strata")

            def chat(payload, timeout=5):
                body = json.dumps(payload).encode()
                request = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                                 headers={"Content-Type": "application/json"})
                return urllib.request.urlopen(request, timeout=timeout)

            with chat({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}) as response:
                answer = json.loads(response.read())
            self.assertEqual(answer["choices"][0]["message"]["content"], "echo:hi/direct/stop=0")
            self.assertEqual(answer["usage"]["total_tokens"], 5)
            self.assertIn("strata", answer)
            self.assertEqual(answer["strata"]["build"], "native-dev")
            self.assertEqual(answer["strata"]["token_ids"], [11, 22])
            self.assertEqual(answer["choices"][0]["finish_reason"], "length")

            with chat({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
                       "stop": ["x", "y"]}) as response:
                answer = json.loads(response.read())
            self.assertTrue(answer["choices"][0]["message"]["content"].endswith("/stop=2"))

            with chat({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
                       "enable_thinking": True}) as response:
                answer = json.loads(response.read())
            self.assertEqual(answer["choices"][0]["message"]["content"], "echo:hi/think/stop=0")

            # Saturation: eight chats block eight connection workers in the
            # serialized generation queue; health must still find a control
            # worker (the pool has twelve).
            sat_errors = []

            def sat_slow():
                try:
                    with chat({"messages": [{"role": "user", "content": "slow"}], "max_tokens": 1}) as response:
                        json.loads(response.read())
                except Exception as error:  # pragma: no cover
                    sat_errors.append(error)

            sat_workers = [threading.Thread(target=sat_slow) for _ in range(8)]
            for worker_thread in sat_workers:
                worker_thread.start()
            time.sleep(0.10)
            sat_started = time.monotonic()
            with urllib.request.urlopen(base + "/health", timeout=2) as response:
                self.assertEqual(json.loads(response.read())["status"], "ok")
            sat_elapsed = time.monotonic() - sat_started
            for worker_thread in sat_workers:
                worker_thread.join(timeout=6)
            self.assertFalse(sat_errors, sat_errors)
            self.assertLess(sat_elapsed, 0.25, "health was starved by saturated generation")

            # Health must stay responsive while the single stub generation is busy.
            errors = []

            def slow():
                try:
                    with chat({"messages": [{"role": "user", "content": "slow"}], "max_tokens": 1}) as response:
                        json.loads(response.read())
                except Exception as error:  # pragma: no cover
                    errors.append(error)

            worker = threading.Thread(target=slow)
            worker.start()
            time.sleep(0.05)
            started = time.monotonic()
            with urllib.request.urlopen(base + "/health", timeout=2) as response:
                self.assertEqual(json.loads(response.read())["status"], "ok")
            elapsed = time.monotonic() - started
            worker.join(timeout=3)
            self.assertFalse(errors, errors)
            self.assertLess(elapsed, 0.25, "health was blocked by generation")

            with chat({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
                       "temperature": 0,
                       "speculation": {"kind": "suffix", "max_draft_tokens": 4}}) as response:
                answer = json.loads(response.read())
            self.assertEqual(answer["strata"]["speculation"]["kind"], "suffix")
            self.assertEqual(answer["strata"]["speculation"]["steps"], 0)

            # MTP is offered only when a pack is loaded; this server has none.
            with self.assertRaises(urllib.error.HTTPError) as refused:
                chat({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
                      "temperature": 0, "speculation": {"kind": "mtp"}})
            self.assertEqual(refused.exception.code, 400)
            self.assertIn(b"MTP drafter is not loaded", refused.exception.read())

            for payload in (
                {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.7,
                 "speculation": {"kind": "suffix", "max_draft_tokens": 4}},
                {"messages": [{"role": "user", "content": "hi"}], "temperature": 0,
                 "speculation": {"kind": "unknown", "max_draft_tokens": 4}},
                {"messages": [{"role": "user", "content": "hi"}], "n": 2},
                {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": True,
                 "thinking": False},
                {"messages": [{"role": "user", "content": "hi"}], "route_trace": -1},
            ):
                with self.assertRaises(urllib.error.HTTPError) as refused:
                    chat(payload)
                self.assertEqual(refused.exception.code, 400)

            # Prefix reuse and route capture are opt-in and accepted when the
            # server enables them.
            with chat({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
                       "prefix_cache": True, "route_trace": 16}) as response:
                answer = json.loads(response.read())
            self.assertIn("prefix_cache_hits", answer["strata"])
            self.assertIn("prefix_cache_bytes", answer["strata"])

            # SSE streaming: the header and one event per released text chunk,
            # then a final metric chunk and [DONE].
            with chat({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
                       "stream": True}) as response:
                self.assertEqual(response.headers.get("Content-Type"), "text/event-stream")
                stream_body = response.read().decode()
            self.assertIn("chat.completion.chunk", stream_body)
            self.assertIn("data: [DONE]", stream_body)
            streamed = ""
            for line in stream_body.splitlines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[len("data: "):])
                delta = chunk["choices"][0]["delta"]
                streamed += delta.get("content", "")
            self.assertEqual(streamed, "echo:hi/direct/stop=0")
        finally:
            process.terminate()
            process.wait(timeout=5)

    def test_mtp_available(self):
        """With a pack loaded, /health offers MTP and a request that asks for it
        gets it; the stub reports the drafts the drafter proposed."""
        process = subprocess.Popen([BINARY, "--mtp"], stdout=subprocess.PIPE, text=True)
        try:
            report = json.loads(process.stdout.readline())
            self.assertEqual(report["status"], "ok")
            base = f"http://127.0.0.1:{report['port']}"
            health = None
            for _ in range(50):
                try:
                    with urllib.request.urlopen(base + "/health", timeout=1) as response:
                        health = json.loads(response.read())
                    break
                except Exception:
                    time.sleep(0.05)
            self.assertIsNotNone(health, "server did not answer /health")
            self.assertEqual(health["speculation"],
                             {"kinds": ["off", "suffix", "mtp"], "default": "off"})
            payload = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
                       "temperature": 0, "speculation": {"kind": "mtp", "max_draft_tokens": 3}}
            with urllib.request.urlopen(urllib.request.Request(
                    base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"}), timeout=5) as response:
                answer = json.loads(response.read())
            speculation = answer["strata"]["speculation"]
            self.assertEqual(speculation["kind"], "mtp")
            self.assertEqual(speculation["mtp_drafts"], 7)
        finally:
            process.terminate()
            process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
