# 8. Check speed, long context, pictures and exact output

All scripts are in `/data/build/q4/ps5` after step 7.1. The numbers below are this console's (10 Dec 2026, default
config). A long test should run with nothing else using RAM: no builds, no second engine. The API tests talk to
`http://127.0.0.1:8095` without an API key (the default `--lan-open`); with `--lan`, give `q4http_bench.py` and
`q4needle.py` `--key KEY`, or test with `--lan-open`.

## 8.1 Answer speed

With the server running:

```sh
cd /data/build/q4/ps5
python3 q4http_bench.py --effort off --max-tokens 512 --runs 3 --prompts code,prose,math --long 6000
```

`--long 6000` first sends a long prompt (~6,000 words), which brings the most used experts into GPU memory as normal use would;
a freshly started server without it is ~20 % slower for its first answers. Expected medians: **code ~75 tok/s, prose
~60 tok/s, math ~67 tok/s**. Speed depends on the text: the drafter guesses code well (~2.7 tokens per step) and
prose less well.

## 8.2 A 250K-token prompt

```sh
./needle-guard.sh 250000 results/needle-250k.txt      # ~9 minutes
```

`q4needle.py` builds a 250,000-token text with one fact hidden at 37 % depth and asks for it; `needle-guard.sh`
watches the free RAM every second and stops the server if it falls under 250 MiB (it never did with this config).
Expected: the needle **found**, prompt reading **~515 tok/s**, lowest free RAM **~1.2 GiB**.

## 8.3 Pictures

```sh
P=/data/build/q4/Strata-v0229/terminal/tools/qwen35/pictures      # test pictures that come with Strata
python3 pic_test.py $P/code4217.png "What is written in this picture?"
python3 pic_test.py $P/shapes.png "Which shapes and colors?"
python3 pic_test.py $P/big1024.png "Describe this picture in two sentences."
./vision-test.sh gpu          # the reader alone, without the server (stop the server first)
```

The first picture starts the reader and frees RAM for it, so its answer takes longer (~8 s more; right after a
250K-token prompt it took 20 s in all); then **4-8 s per picture answer**. After
120 s without a picture the reader stops and the engine takes its RAM back (`the picture reader is gone` in the
engine log).

## 8.4 Everything in one run

```sh
sudo systemctl stop qwen4
./validate.sh /data/build/q4/ps5/q4-default.json v1        # ~20 minutes
./q4serve.sh stop && sudo systemctl start qwen4
```

A fresh server from the config, then 8.1, 8.2, three follow-up chats, the three pictures of 8.3 (right after the 250K
prompt: the reader must find its RAM then), the reader idling out, the RAM at the end, the engine's memory events and
the number of GPU page faults in the kernel log (`sudo dmesg`; it asks for your password). This console, twice:
chat 74.6 / 59.9 / 66.8 and 74.3 / 62.0 / 68.2 tok/s, the needle found at 514.6 and 511.5 tok/s with at least 1,236 and
1,164 MiB free, all pictures answered (at least ~900 MiB free), no GPU page fault. The second run (10 Dec 2026) used an
engine, a picture reader and model files made from this repository from scratch: a fresh clone of Strata, the scripts of
steps 5 and 6, the config and scripts of step 7.

## 8.5 Exact output

The strongest check that your build behaves like this one: greedy decoding of three fixed prompts (a coding question,
a short question, an 8K-token prompt) on the command line, with the default config's switches, hashed.

```sh
sudo systemctl stop qwen4
/data/build/q4/ps5/exact/exact-check.sh        # ~3 minutes
sudo systemctl start qwen4
```

```
check-code: decode ..., out aad975d7, ...
check-capital: decode ..., out 8e69f350, ...
check-8k: decode ..., out 248d8b9d, ...
EXACT: all three outputs match the reference (code aad975d7, capital 8e69f350, 8k 248d8b9d)
```

Same engine source, same model files, same GPU: the same tokens, bit for bit. A mismatch means something differs (a
file, a switch, the build); find it before comparing speeds. The server's own answers are **not** a substitute: the
adaptive GPU cache changes which experts sit in GPU memory between requests, and that changes rounding, so the same
question can get a slightly different answer on a second request. Only the first answers of a freshly started server
are repeatable ([`seqtest.sh`](../qwen4/tests/seqtest.sh) uses that).

## 8.6 Quality proof (teacher forcing)

For a change that should not change the model's output, the exact check (8.5) is the first test. The deeper one runs
the server on a fixed text corpus with teacher forcing and logs, for every position, the log-probability of the real
next token, the top 64 tokens and a hash of all 248,320 logits; two logs are then compared row by row.

```sh
mkdir -p /data/build/q4/ps5/qproof && cp /data/build/q4/ps5/quality/* /data/build/q4/ps5/qproof/
cd /data/build/q4/ps5/qproof
python3 make_corpus.py corpus12                        # the fixed texts (code, prose, several languages, math, a long one)
sudo systemctl stop qwen4                              # tf_run2.sh starts and stops its own servers
CORPUS=corpus12 ./tf_run2.sh A /data/build/q4/ps5/q4-default.json     # -> lp-A.tsv (~1 h)
CORPUS=corpus12 ./tf_run2.sh B /data/build/q4/ps5/<your-changed-config>.json
python3 tf_compare_exact.py lp-A.tsv lp-B.tsv          # rows equal, largest differences, NLL, KL
sudo systemctl start qwen4
```

On 9 Dec 2026 this compared 60,842 positions of the speed switches in the default config against the config without
them: all identical; a run with one deliberately corrupted value (`STRATA_FORCE_FAULT`) was caught. The K/V format
comparison of [09](09-how-it-works.md) used the same tools against an fp16 K/V run. `gen_run.py` / `gen_compare.py`
do the same for 20 greedy answers through the API.
