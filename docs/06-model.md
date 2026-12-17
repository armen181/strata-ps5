# 6. Download and prepare the model

On the PS5, as `ps5`, after step 5 (the preparation uses the tools of the patched Strata tree). About 57 GB of
downloads, then the conversion. Read the model's license on its Hugging Face page first (the downloads need no
account).

```sh
screen -S model                                    # ~1.5 h at 11 MB/s; keeps running if SSH drops
~/strata-ps5/qwen4/scripts/get-model.sh            # resumable; run it again after an interruption
sudo systemctl stop qwen4 2>/dev/null              # the conversion needs the RAM
~/strata-ps5/qwen4/scripts/prepare-model.sh
```

## What is downloaded

Every file is pinned to a repository revision and checked against its SHA-256.

| File | From | Size | SHA-256 |
| --- | --- | ---: | --- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (the model, with Qwen's 7 Dec 2026 draft layer) | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) @ `57c1c9fe` | 15.5 GB | `6c9edd5e...0e5b033` |
| `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` (the n-gram embedding table = shard 2, full precision) | same @ `38e9fe26` | 41.0 GB | `7acac59c...5f70ad49` |
| or `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (the same table in 8 bits, with `NGRAM=q8 get-model.sh`) | same @ `57c1c9fe` | 21.8 GB | `537fac73...db067ba0e` |
| `mmproj-Qwen4-35B-A3B-BF16.gguf` (the picture tower, `qwen3vl_merger`, 447M parameters) | same | 0.9 GB | `93d26db1...ad123d69a` |
| `tokenizer/*` (5 files) | [strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) @ `e41f3637` | 18 MB | in `get-model.sh` |

Into `/data/models/qwen4-35b-a3b-gsq-rco/` (shard 2 is a link to the n-gram file) and
`/data/models/qwen4-35b-a3b/tokenizer/`. The full hashes are in [`get-model.sh`](../qwen4/scripts/get-model.sh).

## What is made from it

| File | Made by | What it is |
| --- | --- | --- |
| `iq3xxs-trunk40.gguf` (15.1 GB) | `qwen4_split_gguf.py` (Strata) | the 40 model layers without the draft layer |
| `pack-iq3xxs-eb/` (14 GB) | `iq_pack.py --compat-bf16 --experts-bin` (Strata) | the engine's pack: dense weights, and every expert as one contiguous `[gate \| up \| down]` blob in `experts.bin` (one M.2 read per expert instead of three); the experts stay in their IQ3_XXS / IQ2 / IQ1 form |
| `mtp-rt-en-q2k-d7/` (0.3 GB) | `mtp_qwen4_rt_ps5.py` (in the patch), `draft_vocab_en.bin` (Strata), [`mtp_requant.py`](../qwen4/scripts/mtp_requant.py) | the drafter: the draft layer (blk.40) as a Strata drafter runtime, a 40,525-token English draft vocabulary, its 256 experts re-quantized from Q4_K to Q2_K (180 MiB less; acceptance about the same). Drafts are only proposals: every drafted token is checked by the full model, so the drafter changes speed, not answers |
| `profile-strp-perbyte.bin` (80 KB) | copied from [`qwen4/model/`](../qwen4/model) | which experts start in GPU memory: ranked by how often they are used per byte of their size. [`make-profile.py`](../qwen4/scripts/make-profile.py) shows how it was made from strata-engine's usage table (needs their 11.5 GB `Compact.strata`; not needed now) |
| `/data/models/qwen4-35b-a3b/strata-tok/` | `strata_tokenizer.extract_hf` (Strata) | the tokenizer folder the server and engine read |

Disk use on `/data` after both steps: about 87 GB in `/data/models` (68 GB with the Q8_0 table). Only `iq3xxs-trunk40.gguf`, `pack-iq3xxs-eb/`,
the n-gram file, `mmproj-...gguf`, the profile, `mtp-rt-en-q2k-d7/` and `strata-tok/` are used at run time. Shard 1
(15.5 GB), `mtp-rt-d7/` and `mtp-rt-en-d7/` (its files are hard links that the drafter keeps) can be deleted afterwards
if you need the space; keep shard 1 if you may want to rebuild the trunk. After deleting, check with
`sha256sum -c --ignore-missing`.

## The n-gram table

Two versions of the same table; the configurations read the one that the shard 2 link points to. `get-model.sh` downloads the
BF16 version and sets the link to it, `NGRAM=q8 get-model.sh` does the same with the Q8_0 version; files that are already there are
only checked, so the same command switches between them. Both give the same speed (README, [model sizes](../README.md#choose-a-model-size)).
After switching, restart the server; the table that is no longer linked can be deleted.

## Another model size

IQ2_S (smaller) and Q4_K_S (larger) are other builds of the same model by the same authors ([comparison](../README.md#choose-a-model-size)).
They share the n-gram table, the picture tower, the tokenizer and the drafter with the standard model (their draft layer is byte
for byte the same), so install the standard model first. For Q4_K_S (use `iq2s` for IQ2_S):

```sh
~/strata-ps5/qwen4/scripts/get-model.sh q4ks         # 20.9 GB (iq2s: 13.4 GB), checked against its SHA-256
sudo systemctl stop qwen4                            # the conversion needs the RAM
~/strata-ps5/qwen4/scripts/prepare-model.sh q4ks     # ~2 minutes; the folder then takes ~60 GB (iq2s: ~38 GB)
cp ~/strata-ps5/qwen4/config/q4-q4ks.json /data/build/q4/ps5/
/data/build/q4/ps5/q4serve.sh start /data/build/q4/ps5/q4-q4ks.json --lan-open
```

To start it at boot instead of the standard model, see [07](07-service.md#choose-the-model). After the conversion the downloaded
file can be deleted (`/data/models/qwen4-35b-a3b-gsq-rco-q4ks/*-00001-of-00002.gguf`).

Each size needs its own memory settings, which is why each has its own configuration. Q4_K_S is much larger than the RAM: a small
fixed RAM tier (0.5 GiB) and a large pool of read buffers (up to 1,700, holding the most recently used experts) answered 15 to
18 % faster than the standard model's split. The standard model is fastest with its own settings (3.3 GiB and 768).

## Check the result

```sh
cd /data/models/qwen4-35b-a3b-gsq-rco && sha256sum -c ~/strata-ps5/qwen4/model/SHA256SUMS     # a few minutes
```

[`qwen4/model/SHA256SUMS`](../qwen4/model/SHA256SUMS) lists the downloads and every converted file as they are on this
setup's console (hashed on 10 Dec 2026, the BF16 n-gram table on 17 Dec). With the Q8_0 table its line fails; that one is checked by
`get-model.sh`. All `OK` means your model files are byte for byte the ones the exact test of
[08](08-tests.md) was run with. (`pack-iq3xxs-eb/compat-bf16.json` records the path of its source file, so it matches
only in the default folder.) On 10 Dec 2026 `get-model.sh` and `prepare-model.sh` were run from scratch into a test
folder on the console: every file matched, except that path line.

## How this differs from what the console did

The console downloaded shard 1 on 6 Dec 2026 (with the draft layer of 4 Dec), made the trunk and the pack from it, and
on 8 Dec brought a copy of it to the 7 Dec draft layer with Strata's `gsq_mtp_patch.py`; the drafter came from that
copy. That tool rewrites only the draft layer at the end of the file and checks the whole result against the new
file's SHA-256 (`6c9edd5e...`), so the file `get-model.sh` downloads is byte for byte the one the drafter was made from,
and the trunk, which leaves the draft layer out, reads the same bytes either way. The split tool of v0.2.29 differs from the one the console used (v0.2.28) only by an opt-in
flag (`--iq1s-as-iq1m`) that `prepare-model.sh` does not pass; `iq_pack.py` and the tokenizer tool are identical.
`make-profile.py` was re-run on 10 Dec 2026 and gave the published profile byte for byte.
