# 7. Start the server, as a service at boot

## 7.1 Put the files in place

```sh
mkdir -p /data/build/q4/ps5/results /data/build/q4/server
cd ~/strata-ps5/qwen4
cp config/q4-default.json scripts/q4serve.sh /data/build/q4/ps5/
cp tests/*.sh tests/*.py /data/build/q4/ps5/
cp -r tests/exact tests/quality /data/build/q4/ps5/
```

## 7.2 Start it

```sh
sudo systemctl start qwen4            # the service of the SSD system; it also starts at every boot
systemctl status qwen4                # "active (running)" once the model is loaded: 1-3 minutes
/data/build/q4/ps5/q4serve.sh status  # health, engine process, free RAM
```

Open **http://&lt;ps5-ip&gt;:8095** in a browser on your network: Strata's chat page, with picture upload. The page shows
the K/V format ("8-bit") and the context size.

The service runs, as user `ps5`, `/usr/local/sbin/qwen4-start`, which waits for the GPU, removes a stale pid file and
runs `q4serve.sh start $QWEN4_CONFIG --lan-open`. `QWEN4_CONFIG` defaults to `/data/build/q4/ps5/q4-default.json`.
<a id="choose-the-model"></a>To boot with another config, for example another model size (`q4-q4ks.json` or `q4-iq2s.json`, [06](06-model.md#another-model-size)):

```sh
sudo systemctl edit qwen4          # add the two lines below, save
#   [Service]
#   Environment=QWEN4_CONFIG=/data/build/q4/ps5/<other>.json
sudo systemctl restart qwen4
```

| Command | What |
| --- | --- |
| `sudo systemctl stop qwen4` / `start` / `restart` | stop / start the server (stop runs `q4serve.sh stop`) |
| `sudo systemctl disable qwen4` | do not start at boot (`enable` to undo) |
| `journalctl -u qwen4` | what `q4serve.sh` printed |
| `/data/build/q4/server/server.log` | the server's log |
| `/data/build/q4/ps5/engine.log` | the engine's log (the config's `log`) |
| `/data/build/q4/ps5/q4serve.sh start CONFIG --lan-open` | start by hand (stop the service first: one server at a time) |

The service is not restarted automatically when it fails: a GPU fault needs a power cycle anyway.

## 7.3 Use it

OpenAI-compatible:

```sh
curl -s http://<ps5-ip>:8095/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Hello"}],"max_tokens":200}'
```

Anthropic-compatible: `POST /v1/messages`. Pictures: an `image_url` part with a `data:image/png;base64,...` URL in an
OpenAI message, as [`tests/pic_test.py`](../qwen4/tests/pic_test.py) sends it.

`--lan-open` listens on all addresses **without an API key**: anyone on your network can use it. For a key, change
`--lan-open` to `--lan` in `/usr/local/sbin/qwen4-start` (or start by hand with `--lan`): `q4serve.sh` creates a key in
`/data/build/q4/server/api_key`; clients send it as `Authorization: Bearer <key>`. Without either flag the server
listens on 127.0.0.1 only.

## 7.4 The configuration

[`qwen4/config/q4-default.json`](../qwen4/config/q4-default.json) is the configuration these pages
describe and measure. The main arguments:

| Argument | Value | What |
| --- | --- | --- |
| `--max-context` | 262144 | 256K-token window |
| `--kv` / `--kv-grow` | `int8` | the K/V cache in 8 bits, grown in 2 MiB steps as the conversation grows and trimmed after it |
| `--resident-budget-gib` | 3.3 | page-locked RAM for the middle tier of experts (the "RAM tier") |
| `--expert-cache` | 3000 | GPU memory for the hottest experts (with `--expert-profile` as the starting set), counted in experts of the largest size: 3000 x 1.35 MB = 3.78 GiB here |
| `--mtp` / `--spec` | drafter, 3 | Qwen's draft layer proposes 3 tokens per step; the model checks them in one pass |
| `--prefill` | 4096 | prompt chunk size |
| `--ple-row-cache` | 524288 | n-gram table rows kept in RAM (256 bytes each with the BF16 table, 136 with Q8_0). Changes speed and RAM, not results |
| `--pcie-mode direct`, `--pcie-frac 1` | | experts that are not in GPU memory are computed by the GPU straight from page-locked RAM |
| `--deterministic` | | the same prompt and settings give the same output (the exact-output tests depend on it) |
| `--prompt-cache 2`, `--conversation-cache-mib 0` | | keep two conversation checkpoints between requests (a follow-up message does not re-read the whole conversation); no RAM for parked conversations |
| `--vision` | | pictures, with the `vision` section |

The `vision` section: the reader of step 5 (`gpu: true`), `max_tokens` 1024 per picture, `elastic: true` (started with
the first picture, stopped after `elastic_idle_s` 120 s without one) and `elastic_mib` 3100: before the reader starts,
the engine frees up to 3.1 GiB of RAM for it (it gives back part of its RAM tier and its grown read buffers, and takes
them back when the reader is gone). The `env` section holds the engine's switches ([09](09-how-it-works.md)).

`shared_ram: true` protects a long conversation. With less than `stop_below_mib` (2,700 MiB) of RAM free the reader stops right
after each picture, so the next new picture waits ~5 s for it to start again. This console is under that limit from about 100K
tokens on. A picture that cannot be read at all is replaced by a short note to the model instead of stopping the service. The reader
also stops before any prompt of more than `stop_above_tokens` (65,536) tokens, and at the next request once it has been idle for
`elastic_idle_s`.

Without pictures: remove `--vision` and the `vision` section (saves nothing while no picture is sent; the reader only
runs on demand).
