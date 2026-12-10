# 6. Download the models and build the packs

Model weights are not in this repository. They come from their publishers under their own licenses. Accept the license
on Hugging Face where it asks.

Stop any model server before a download or a pack build: a large download beside the server has pushed it into its
memory guard before, and the pack builds need the RAM.

## 6.1 What ends up on the M.2

```text
/data/models/
  qwen38-iq3-s/IQ3_S/...-IQ3_S-00001-of-00002.gguf     54,817,524,224 bytes
  qwen38-iq3-s/IQ3_S/...-IQ3_S-00002-of-00002.gguf     28,800,138,432 bytes (the PLE table, sha256 316b46f3…)
  qwen38-iq3-s/pack/                                    dense weights, index, tokenizer
  qwen38-iq3-s/contiguous-pack/experts.bin              50,292,326,400 bytes, sha256 ed9d0a872b4d9fb9…
  qwen38-iq2-xs/...-IQ2_XS-00001-of-00002.gguf          39,225,954,592 bytes, sha256 92cee27a…
  qwen38-iq2-xs/...-IQ2_XS-00002-of-00002.gguf          a hard link to the IQ3_S shard 2 (same file)
  qwen38-iq2-xs/pack/
  qwen38-iq2-xs/contiguous-pack/experts.bin             35,454,976,000 bytes, sha256 00cfaf10284a838e…
  q38-spec-assets/native-mtp/                           the MTP block (31 BF16 tensors, 5.21 GB) and rt/
  q38-speed-assets/dflash2/draft_vocab.bin              from Strata's data/
  q38-iq3s-tune6-server/                                server logs, state and the LAN API key
/data/build/Strata-q38-demand-20261104/data/expert-profile.bin    from Strata's data/
```

About 260 GB in all. Only IQ2_XS: about 120 GB.

## 6.2 Qwen3.8 Flash-Next IQ3_S

```sh
cd /data/build/q38-iq3s-rebuild-20261110
bash q38_download_iq3s.sh          # resumable; checks every file's SHA-256 at the end
```

The script pins the repository revision (`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` at `ed59f920…`) and the size and
SHA-256 of each file. It needs 85 GiB free. At 11 MB/s it takes about 2 hours. `q38_parallel_download.py` can split one
large file over several connections (it did not help on this console's line).

## 6.3 Qwen3.8 Flash-Next IQ2_XS

Shard 2 of IQ2_XS is byte-for-byte the IQ3_S shard 2. If you have IQ3_S, link it instead of downloading 28.8 GB again:

```sh
mkdir -p /data/models/qwen38-iq2-xs
ln /data/models/qwen38-iq3-s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf \
   /data/models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf
cd /data/build/q38-iq3s-rebuild-20261110
python3 dl_qwen38_iq2xs.py         # downloads what is missing, checks both SHA-256
```

## 6.4 The packs

The engine reads dense weights from `pack/` and experts from one contiguous `experts.bin`, with direct reads from the
M.2. Each script writes every expert, reads it back and compares it with the GGUF bytes, and refuses to overwrite.

```sh
cd /data/build/q38-iq3s-rebuild-20261110
python3 q38_iq3s_prepare_model_v2.py               # IQ3_S: needs ~65 GiB free; checks experts.bin = ed9d0a87…
python3 n12-exact/q38_iq2xs_prepare_model.py       # IQ2_XS: about 2 minutes after the download; experts.bin = 00cfaf10…
```

## 6.5 The drafter (MTP) and the small files

The GGUF files have no MTP head. Strata's `mtp_fetch.py` reads only the 31 MTP tensors out of the BF16 checkpoint
`Qwen/Qwen3.8-Flash-Next` with HTTP range requests (5.21 GB instead of 360 GB) and checks each against SHA-256.
`native/mtp-bf16/mtp-manifest.json` in this repository is the manifest of the copy that was used.

```sh
T=/home/ps5/Strata-0210
mkdir -p /data/models/q38-spec-assets/native-mtp /data/models/q38-speed-assets/dflash2 \
         /data/build/Strata-q38-demand-20261104/data /data/models/q38-iq3s-tune6-server
python3 $T/tools/mtp_fetch.py fetch  --out /data/models/q38-spec-assets/native-mtp
python3 $T/tools/mtp_fetch.py verify --out /data/models/q38-spec-assets/native-mtp

cp $T/data/draft_vocab.bin    /data/models/q38-speed-assets/dflash2/draft_vocab.bin
cp $T/data/expert-profile.bin /data/build/Strata-q38-demand-20261104/data/expert-profile.bin

cd /data/build/q38-iq3s-rebuild-20261110
python3 q38_prepare_mtp_v2.py      # Q2_0 experts, the runtime folder native-mtp/rt (and its draft_vocab.bin)
```

`q38_prepare_mtp_v2.py` refuses to run unless the block is the pinned one (31 tensors, 5,214,301,696 bytes).

The configs also read two files that are already in the console folder: `draft_vocab_en32.bin` (the drafter's
33,088-token shortlist) and `n12-exact/mtp_keep_mix256.txt` (the 256 experts the drafter keeps in RAM, measured on code
and prose prompts).

Both small files are tracked in Strata `ffa80d7`. The `expert-profile.bin` there (196,632 bytes, sha256 `8f59b4aa…`)
is byte-identical to the copy saved with the 7 Nov measurements. The profile only sets which experts are kept in RAM
first: a different profile changes speed, not answers.
