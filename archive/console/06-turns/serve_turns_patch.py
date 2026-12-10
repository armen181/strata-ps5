#!/usr/bin/env python3
"""Round-2 spec 06: the server side of follow-up turns, as exact edits of serve/server.py (commit ffa80d7).

  serve_turns_patch.py overlay SRC_ROOT DST_ROOT   # copy serve/ tools/ strata_control/ strata_cli/ of SRC_ROOT to
                                                   # DST_ROOT (new folder) and patch DST_ROOT/serve/server.py
  serve_turns_patch.py check SERVER_PY             # count every anchor (each must occur once)
  serve_turns_patch.py diff SERVER_PY OUT.diff     # the patch as a unified diff, for review

SRC_ROOT is never written. On the console: SRC_ROOT=/home/ps5/Strata-0210 (the stock serve/ of ffa80d7) and
DST_ROOT=/data/build/q38-turns/root; run the server from DST_ROOT (q38_serve_v2.py copy with Q38_SERVE_ROOT).

Two opt-in modes, read from the SERVER's environment (not the engine config's "env"):

  STRATA_TURN_CLOSE=1      mode C, "close the turn": after a thinking reply that ended at its stop token, the server
                           sends the engine a prefill-only request (GEN 0 prefill=1) with the history as the NEXT turn
                           will render it (this reply's content, its reasoning left out, as the template and the web
                           page do) plus one held-back newline id.  The engine resumes it from its checkpoint and keeps
                           it as its live session (no new checkpoint), so the follow-up reads only its new message.
                           The follow-up's tokens are unchanged: the model sees what it sees today.
  STRATA_KEEP_REASONING=1  mode K, "keep the processed form": when a request continues the conversation of the last
                           reply (same earlier messages, same settings, that reply's content), its ids are the last
                           request's ids + the generated ids (reasoning included, the stop token left out) + the new
                           turn.  The engine continues from its live session.  This changes the model's input (it sees
                           its earlier reasoning); it needs the quality gate.  It wins over STRATA_TURN_CLOSE.

Unset, every new path returns at its first line: the server behaves as ffa80d7.
"""
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import sys

# ------------------------------------------------------------------------------------------------- new code
TURN_TAP = r'''

class TurnTap:
    """STRATA_TURN_CLOSE (round-2 spec 06): passes an OpenAI reply's chunks through unchanged, noting its content, tool
    calls and finish; done() starts the turn close once the reply is out."""

    def __init__(self, svc, chunks, messages, tools, kw, thinking, use_mcp, req):
        self.svc, self.chunks = svc, chunks
        self.messages, self.tools, self.kw = list(messages), tools, dict(kw)
        self.thinking, self.use_mcp, self.req = thinking, use_mcp, req
        self.content, self.finish, self.calls = [], None, False

    def __iter__(self):
        for c in self.chunks:
            if isinstance(c, dict):
                for ch in c.get("choices") or []:
                    d = ch.get("delta") or ch.get("message") or {}
                    if isinstance(d.get("content"), str):
                        self.content.append(d["content"])
                    if d.get("tool_calls"):
                        self.calls = True
                    if ch.get("finish_reason"):
                        self.finish = ch["finish_reason"]
            yield c

    def close(self):
        close = getattr(self.chunks, "close", None)
        if close is not None:
            close()

    def done(self):
        text = "".join(self.content)
        if (not self.thinking or self.use_mcp or self.calls or self.finish != "stop" or not text.strip()
                or self.req.get("response_format") or self.req.get("n") not in (None, 1)):
            return
        try:
            ids = self.svc.turn_close_ids(self.messages, self.tools, self.kw, text)
        except Exception as e:                          # noqa: BLE001 - an optimization: never fails the request
            print(f"[strata] turn close: not done ({e})", flush=True)
            return
        if ids is not None:
            self.svc.turn_close(ids)


def turn_sig(messages, tools, kwargs) -> str:
    """STRATA_KEEP_REASONING: one conversation state - its messages, tools and template settings."""
    return hashlib.sha256(json.dumps([messages, tools, kwargs], sort_keys=True, default=str).encode()).hexdigest()
'''

SERVICE_METHODS = r'''    # ---- round-2 spec 06 (PS5): follow-up turns, both opt-in (see TurnTap / turn_sig).  Unset: nothing here runs.
    def turn_tap(self, chunks, messages, tools, kw, thinking, use_mcp, req):
        """STRATA_TURN_CLOSE=1: the reply's chunks, watched for the close (None: off, or mode K is on)."""
        if os.environ.get("STRATA_TURN_CLOSE") != "1" or os.environ.get("STRATA_KEEP_REASONING") == "1":
            return None
        return TurnTap(self, chunks, messages, tools, kw, thinking, use_mcp, req)

    def turn_close_ids(self, messages, tools, kw, content):
        """The ids the next turn of this chat starts with - the history and this reply as the template renders them
        (no reasoning) - plus one id the engine holds back (a prefill-only request reads up to its last id).  That id
        is a newline, not <|im_start|>: with no turn boundary after the resume point the engine saves no checkpoint
        for the close, so the closed turn lives in the live session and the two --prompt-cache slots keep the
        prompt-end checkpoints a regenerate and an edited question need.  None when this server or request is not
        one the close is for."""
        if (getattr(self.engine, "batch", 0) or getattr(self.engine, "split_engine", False) or self.family == "deepseek41"
                or self.effort_end or images_of(messages) or not hasattr(self.engine, "alive")):
            return None
        reply = {"role": "assistant", "content": content}
        ids = self.encode_prompt(list(messages) + [reply], tools, {**kw, "add_generation_prompt": False}, store=False)
        held = self.tok.encode("\n", parse_special=False)
        if len(held) != 1 or not ids:
            return None
        ids = list(ids) + list(held)
        if len(ids) + CTX_SLACK >= int(getattr(self.engine, "max_context", 0) or 0):
            return None
        return ids

    def turn_close(self, ids):
        """The close on a background thread: it takes the engine only when it is free, and never fails a request."""
        def run():
            with self.status_lock:
                waiting = int(self.status.get("queued") or 0)
            if waiting or not self.fifo.acquire(timeout=0.5):
                print("[strata] turn close: skipped (a request has the engine)", flush=True)
                return
            try:
                if not self.loaded() or not self.engine.alive():
                    return
                t0 = time.monotonic()
                for _ in self.engine.generate(ids, 0, {}, threading.Event(), prefill_only=True):
                    pass
                last = getattr(self.engine, "last", None) or {}
                print(f"[strata] turn close: the next turn's first {len(ids) - 1} tokens are the live session "
                      f"({last.get('reused')} reused, {last.get('prompt_read')} read) in {time.monotonic() - t0:.2f} s",
                      flush=True)
            except Exception as e:                       # noqa: BLE001 - the next turn reads its prompt as before
                print(f"[strata] turn close: not done ({e}); the next turn reads its prompt as before", flush=True)
            finally:
                self.fifo.release()
        threading.Thread(target=run, name="turn-close", daemon=True).start()

    def _turn_ctx(self):
        return self.__dict__.setdefault("_turn_local", threading.local())

    def keep_turn(self, ids, raw_ids, finish, passes, recoveries, thinking, emb):
        """STRATA_KEEP_REASONING=1: the reply as the engine processed it, for the next turn of the same conversation."""
        sig = getattr(self._turn_ctx(), "sig", None)
        self._turn_ctx().sig = None
        self.kept_turn = None
        if not sig or finish != "stop" or passes != 1 or recoveries or not thinking or emb or not raw_ids:
            return
        gen = list(raw_ids)
        if gen[-1] in self.stop_ids:
            gen = gen[:-1]
        text = self.tok.decode(gen)
        if THINK_END not in text:
            return
        self.kept_turn = {"sig": sig, "prompt": list(ids), "gen": gen, "content": text.split(THINK_END, 1)[1].strip()}

    def kept_ids(self, messages, tools, kwargs):
        """STRATA_KEEP_REASONING=1: this request's ids with the last reply in its processed form, or None."""
        self._turn_ctx().sig = turn_sig(messages, tools, kwargs)
        k = getattr(self, "kept_turn", None)
        if not k or len(messages) < 3 or images_of(messages):
            return None
        user, reply = messages[-1], messages[-2]
        if (not isinstance(user, dict) or not isinstance(reply, dict) or user.get("role") != "user"
                or reply.get("role") != "assistant" or reply.get("tool_calls") or not isinstance(reply.get("content"), str)
                or reply["content"].strip() != k["content"] or turn_sig(messages[:-2], tools, kwargs) != k["sig"]):
            return None
        marked, marked_tools, changed = mark_think_literals(messages, tools, self.literals)
        if changed:
            return None
        full = self.render_prompt(marked, marked_tools, kwargs)
        at = full.rfind("<|im_start|>user\n")
        if at < 0 or full[at:].count("<|im_start|>") != 2:
            return None
        tail = self.tok.encode("<|im_end|>\n" + full[at:], parse_special=True)
        return k["prompt"] + k["gen"] + list(tail)

'''

# ------------------------------------------------------------------------------------------------- the edits
EDITS = [
    # 1. module level: TurnTap and turn_sig, before the first function after the Service class
    ('\n\ndef prompt_tokens_seen(prompt_tokens: int, last: dict) -> int:\n',
     TURN_TAP + '\n\ndef prompt_tokens_seen(prompt_tokens: int, last: dict) -> int:\n'),
    # 2. Service methods, before forget_prompt
    ('    def forget_prompt(self, ids):\n',
     SERVICE_METHODS + '    def forget_prompt(self, ids):\n'),
    # 3. prepare(): mode K replaces the ids when the request continues the last reply's conversation
    ('        ids = encoded_ids = self.encode_prompt(messages, tools, kwargs)\n',
     '        ids = encoded_ids = self.encode_prompt(messages, tools, kwargs)\n'
     '        if os.environ.get("STRATA_KEEP_REASONING") == "1":   # round-2 spec 06, mode K (opt-in)\n'
     '            kept = self.kept_ids(messages, tools, kwargs)\n'
     '            if kept is not None:\n'
     '                print(f"[strata] keep reasoning: the last reply goes back as processed ({len(kept)} tokens; "\n'
     '                      f"{len(ids)} as rendered)", flush=True)\n'
     '                ids = kept\n'),
    # 4. _run(): mode K records the reply as processed
    ('        yield "done", done\n',
     '        if os.environ.get("STRATA_KEEP_REASONING") == "1":   # round-2 spec 06, mode K (opt-in)\n'
     '            self.keep_turn(ids, raw_ids, finish, len(segments), recovery_count, thinking, emb)\n'
     '        yield "done", done\n'),
    # 5. the OpenAI handler: watch the reply's chunks (mode C)
    ('            chunks = self._capture(chunks, "openai")\n'
     '            if not req.get("stream"):\n'
     '                return self._json(200, openai_collect(chunks))\n',
     '            chunks = self._capture(chunks, "openai")\n'
     '            tap = svc.turn_tap(chunks, messages, tools, kw, thinking, use_mcp, req)   # round-2 spec 06; None: off\n'
     '            if tap is not None:\n'
     '                chunks = tap\n'
     '            if not req.get("stream"):\n'
     '                body = openai_collect(chunks)\n'
     '                if tap is not None:\n'
     '                    tap.done()\n'
     '                return self._json(200, body)\n'),
    # 6. ... and close the turn once the stream is out
    ('                self.wfile.write(b"data: [DONE]\\n\\n")\n'
     '            except OSError:\n'
     '                self._note(outcome="disconnected")\n'
     '                svc.note_client_disconnect(cancel)           # client went away: stop the engine\n'
     '                chunks.close()\n',
     '                self.wfile.write(b"data: [DONE]\\n\\n")\n'
     '                if tap is not None:\n'
     '                    tap.done()\n'
     '            except OSError:\n'
     '                self._note(outcome="disconnected")\n'
     '                svc.note_client_disconnect(cancel)           # client went away: stop the engine\n'
     '                chunks.close()\n'),
    # 7. one start-up line per mode that is on
    ('    svc.effort_end = bool(effort_end)                   # #458: "effort_position": "end" with an engine that has it\n',
     '    svc.effort_end = bool(effort_end)                   # #458: "effort_position": "end" with an engine that has it\n'
     '    for var, words in (("STRATA_TURN_CLOSE", "after a thinking reply the next turn\'s history is read while the "\n'
     '                        "answer is read (mode C)"),\n'
     '                       ("STRATA_KEEP_REASONING", "a follow-up keeps the last reply as processed, its reasoning "\n'
     '                        "included (mode K)")):\n'
     '        if os.environ.get(var) == "1":   # round-2 spec 06\n'
     '            print(f"[strata] {var}=1: {words} (round-2 spec 06)", flush=True)\n'),
]


def patch_text(text):
    for old, new in EDITS:
        n = text.count(old)
        assert n == 1, f'anchor found {n} times: {old.strip().splitlines()[0][:80]!r}'
        text = text.replace(old, new)
    return text


def overlay(src_root, dst_root):
    src, dst = Path(src_root).resolve(), Path(dst_root).resolve()
    assert (src / 'serve/server.py').is_file(), f'{src}/serve/server.py missing'
    assert not dst.exists(), f'{dst} exists: choose a new folder'
    assert not str(dst).startswith(str(src) + '/'), 'the overlay must not be inside the stock tree'
    dst.mkdir(parents=True)
    for name in ('serve', 'tools', 'strata_control', 'strata_cli'):
        if (src / name).is_dir():
            shutil.copytree(src / name, dst / name, symlinks=True,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    server = dst / 'serve/server.py'
    before = server.read_text()
    server.write_text(patch_text(before))
    record = dict(src=str(src), stock_server_sha256=hashlib.sha256(before.encode()).hexdigest(),
                  patched_server_sha256=hashlib.sha256(server.read_bytes()).hexdigest(),
                  modes=['STRATA_TURN_CLOSE', 'STRATA_KEEP_REASONING'])
    (dst / 'OVERLAY.json').write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps(record, indent=1))


def main(argv):
    if len(argv) == 4 and argv[1] == 'overlay':
        overlay(argv[2], argv[3])
    elif len(argv) == 3 and argv[1] == 'check':
        text = Path(argv[2]).read_text()
        for old, _new in EDITS:
            print(text.count(old), old.strip().splitlines()[0][:90])
    elif len(argv) == 4 and argv[1] == 'diff':
        a = Path(argv[2]).read_text()
        b = patch_text(a)
        Path(argv[3]).write_text(''.join(difflib.unified_diff(a.splitlines(True), b.splitlines(True),
                                                               'a/serve/server.py', 'b/serve/server.py')))
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main(sys.argv)
