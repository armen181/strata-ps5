# 8. Check speed, long context, pictures and exact output

All scripts are in `/data/build/q4/ps5` after step 7.1. The numbers below are this console's (default config;
10 Dec 2026, the long prompt and the exact output 17 Dec 2026). A long test should run with nothing else using RAM: no
builds, no second engine. The API tests talk to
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
prose less well. The other model sizes: Q4_K_S ~55 / ~51 (code / prose), IQ2_S ~84 / ~69.

## 8.2 A 250K-token prompt

```sh
./needle-guard.sh 250000 results/needle-250k.txt      # ~6 minutes
```

`q4needle.py` builds a 250,000-token text with one fact hidden at 37 % depth and asks for it; `needle-guard.sh`
watches the free RAM every second and stops the server if it falls under 250 MiB (it never did with this config).
Expected: the needle **found**, prompt reading **~735 tok/s**, lowest free RAM **~1.4 GiB**.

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

### Mixed use: does it stay up?

```sh
python3 soak.py 60 --big 2 --seed 11        # 60 minutes, two 250K-token prompts among the rest
```

`soak.py` sends random steps to the running server: turns of a growing chat, new prompts of 1K to 60K tokens, pictures (their
text is checked), a picture followed at once by a long prompt, clients that leave in the middle, three requests at once,
pauses, and 250K-token prompts with a hidden fact. After every step the engine must still be the same process; every fourth
step also asks for 37*43. One line a step, exit code 1 on any failure. It does not stop the server when RAM gets low. A
picture that the server leaves out to protect the RAM counts as a failure here.

This console, 17 Dec 2026, with the BF16 table: 161 minutes and 238 steps in all, **no crash, no hang, no wrong check answer, no GPU
page fault, no out-of-memory kill**; the longest pause inside an answer was 0.2 s.

| | Minutes | 250K prompts | Lowest free RAM |
| --- | --- | --- | --- |
| IQ3_XXS (default) | 80 | 2, both found | 599 MiB |
| Q4_K_S | 50 | 2, both found | 860 MiB |
| IQ2_S | 31 | 1, found | 583 MiB |

(Three more steps of the first runs sent 269K tokens by mistake; the server refused them with HTTP 400, as it should, and the
script was corrected.) Before that, IQ3_XXS ran the chat pattern of issue #2: 81 short turns, no hang.

## 8.5 Exact output

The strongest check that your build behaves like this one: greedy decoding of three fixed prompts (a coding question,
a short question, an 8K-token prompt) on the command line, with the default config's switches, hashed.

```sh
sudo systemctl stop qwen4
/data/build/q4/ps5/exact/exact-check.sh        # ~3 minutes
sudo systemctl start qwen4
```

```
n-gram table: Qwen4-35B-A3B-ngram-BF16.gguf
check-code: decode ..., out 9066aac3, ...
check-capital: decode ..., out c7a0c38d, ...
check-8k: decode ..., out 5c3a0684, ...
EXACT: all three outputs match the reference (code 9066aac3, capital c7a0c38d, 8k 5c3a0684)
```

With the Q8_0 n-gram table the references are `aad975d7`, `8e69f350` and `248d8b9d`; the script looks at the link and picks the right
ones.

Same engine source, same model files, same GPU: the same tokens, bit for bit. A mismatch means something differs (a
file, a switch, the build); find it before comparing speeds. With an engine built before 17 Dec 2026 the 8K prompt failed
about one run in ten (4 of 42) without any of that being wrong: see the next check.

### The same request again and again

```sh
sudo systemctl stop qwen4
cd /data/build/q4/ps5 && python3 ~/strata-ps5/qwen4/tests/repeatcheck.py q4-default.json mycheck --n 30     # ~9 minutes
sudo systemctl start qwen4
```

It sends one 8.7K-token prompt 30 times to one server (prompt cache off), forces every answer to the same tokens and
compares a hash of all logits at every position. The last line must say `0 not bit-identical`.

This console, 17 Dec 2026: 0 of 29 (the first request is the reference). The engine before that: 9 of 29. The bug depends on how
fast the M.2 answers, so there is also a harder test that delays those reads by 4 ms: with
`--env STRATA_TEST_PLE_DELAY_US=4000`, 0 of 7 requests differ, and 4 of 4 do when the fix is switched off
(`--env STRATA_PLE_FENCE=0`).

This page used to say that the moving GPU cache changes rounding and so makes answers differ. For short prompts that was
wrong: what we saw was the n-gram bug ([09](09-how-it-works.md#problems-found-and-fixed)). With the prompt cache on, two
requests can still differ in rounding, because a continued conversation is read in other chunk sizes than a new one.

**Known and not solved: very long prompts.** With `--n 4 --tokens 200 --lines 2500` (51K tokens) all results are identical.
With `--lines 5300` (110K tokens) they are not: the first, second and third request after a server start each give their own
result. It is not timing: a new server repeats the same first, second and third result, and the engine before 17 Dec gives
exactly the same ones, bit for bit (200 of 200 positions, three requests). Between two requests the log-probability of the
likeliest token moves by 0.01 on average (at most 0.2), and another token becomes the likeliest at 1-2 % of the positions.
Something in the engine's state after a long prompt depends on the requests before it; we have not found out what.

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
