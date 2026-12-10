# 7. Start the server

The server is Strata's own Python server (`serve/` of `ffa80d7` in `/home/ps5/Strata-0210`). It speaks the OpenAI
and Anthropic APIs and serves a chat web page. `q38_serve_v2.py` starts it with a config, waits for `/health`, and
stops it if GPU memory (GTT) or free RAM gets too low.

Only one engine fits in RAM. Stop one before you start another.

## 7.1 The two configs

| Config | Model | Engine | Name the server reports |
| --- | --- | --- | --- |
| `xI5s4.json` | IQ2_XS | `r41` | `qwen3.8-flash-next-iq2_xs-ps5` |
| `xXm.json` | IQ3_S | `r39` | `qwen3.8-flash-next-iq3_s-ps5` |

Both: exact mode (every routed expert computed), thinking on, 128K context, K/V cache in 8/4 bits, MTP drafts. The
settings are explained in `console/n12-exact/SETUP.md` §5. The two differ only in the files, the engine, the expert
RAM cap (4,096 vs 4,608 MiB) and the draft length (3 vs 4 tokens).

## 7.2 Local (this console only, no key)

```sh
cd /data/build/q38-iq3s-rebuild-20261110
python3 q38_serve_v2.py stop
python3 q38_serve_v2.py start --config $PWD/xI5s4.json     # or xXm.json; 16-19 s
python3 q38_serve_v2.py status
```

It listens on `127.0.0.1:8080`. From your PC, use an SSH tunnel: `ssh -L 8080:127.0.0.1:8080 ps5@<ps5-ip>`, then
open `http://127.0.0.1:8080/`.

## 7.3 On your network (with an API key)

The served setup also "closes" each thinking turn, so a follow-up question does not re-read the whole conversation
(about 3.4 s to the first token on turn 2 instead of a full prefill). That needs a copy of the server with a small
patch, built once:

```sh
mkdir -p /data/build/q38-turns && cd /data/build/q38-turns
cp /data/build/q38-iq3s-rebuild-20261110/06-turns/{serve_turns_patch.py,test_serve_turns.py} .
cp /data/build/q38-iq3s-rebuild-20261110/q38_serve_v2.py .
python3 serve_turns_patch.py overlay /home/ps5/Strata-0210 /data/build/q38-turns/root   # copies, never edits the source
python3 test_serve_turns.py /data/build/q38-turns/root                                   # ALL OK
```

Then start it on all interfaces:

```sh
cd /data/build/q38-iq3s-rebuild-20261110
python3 q38_serve_v2.py stop
Q38_SERVE_ROOT=/data/build/q38-turns/root STRATA_TURN_CLOSE=1 \
  python3 /data/build/q38-turns/q38_serve_v2.py start --config $PWD/xI5s4.json --host 0.0.0.0 --warm
```

On the first LAN start the runner creates an API key in `/data/models/q38-iq3s-tune6-server/api_key` (mode 600).
Read it with `cat` on the console. Never put it in a repository. `--warm` sends one throwaway request, so the first real
request is not the slow cold one.

Do not open port 8080 to the internet. The kernel runs with `mitigations=off`.

## 7.4 Use it

```sh
KEY=$(cat /data/models/q38-iq3s-tune6-server/api_key)        # LAN mode only
curl -s http://<ps5-ip>:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model": "qwen3.8-flash-next-iq2_xs-ps5",
       "messages": [{"role": "user", "content": "Write a playable Snake game in one HTML file."}],
       "max_tokens": 4000, "temperature": 0.6, "reasoning_effort": "medium"}'
```

- Web page: `http://<ps5-ip>:8080/`.
- Any OpenAI-compatible app works with base URL `http://<ps5-ip>:8080/v1` and the key.
- A request that names another model is answered by the loaded one.

## 7.5 Logs and limits

- `/data/models/q38-iq3s-tune6-server/engine.log` (the engine, appended), `server.log`, `state.json`.
- The runner stops the server if GTT gets too close to its size, or `MemAvailable` falls under its floor. Free RAM in
  the measured runs stayed at 776-813 MiB.
- Never raise `STRATA_PS5_GTT_LIMIT_MIB` above 7150: it also decides whether long prompts are admitted, against the
  device's 7,218 MiB.
- Before a download, a pack build or an engine build: `python3 q38_serve_v2.py stop`.
