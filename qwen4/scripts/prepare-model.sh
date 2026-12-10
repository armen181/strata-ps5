#!/bin/bash
# Turn the downloads of get-model.sh into what the engine reads (on the PS5, as ps5; ~1 h, ~31 GB more on /data).
# Stop the server first. Uses the tools of the patched Strata tree (build-engine.sh made it).
#   iq3xxs-trunk40.gguf   the 40 layers without the draft layer (qwen4_split_gguf.py)
#   pack-iq3xxs-eb/       the engine's pack; every expert one contiguous blob in experts.bin (iq_pack.py)
#   mtp-rt-en-q2k-d7/     the drafter: the draft layer (blk.40) as a Strata drafter runtime, an English draft vocabulary,
#                         its 256 experts re-quantized to Q2_K (drafts only: every drafted token is verified)
#   profile-strp-perbyte.bin  which experts start in GPU memory (copied from this repository; make-profile.py made it)
#   /data/models/qwen4-35b-a3b/strata-tok/  the server's tokenizer folder
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${SRC:-/data/build/q4/Strata-v0229}
TOOLS=$SRC/terminal/tools
M=${M:-/data/models/qwen4-35b-a3b-gsq-rco}   # M=... T=... put the files elsewhere (tests)
T=${T:-/data/models/qwen4-35b-a3b}
S1=Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
cd "$M"
[ -f "$S1" ] || { echo "no $M/$S1: run get-model.sh first"; exit 1; }
step() { echo "[$(date +%T)] $*"; }

if [ ! -f iq3xxs-trunk40.gguf ]; then
  step "trunk: split"
  python3 "$TOOLS/qwen4_split_gguf.py" --gguf "$S1" --out iq3xxs-trunk40.gguf.part
  mv iq3xxs-trunk40.gguf.part iq3xxs-trunk40.gguf
fi
if [ ! -f pack-iq3xxs-eb/experts.bin ]; then
  step "pack with experts.bin"
  python3 "$TOOLS/iq_pack.py" --gguf iq3xxs-trunk40.gguf --out pack-iq3xxs-eb --compat-bf16 --experts-bin
fi
if [ ! -f mtp-rt-en-q2k-d7/experts.bin ]; then
  step "drafter: runtime from blk.40"
  python3 "$TOOLS/mtp_qwen4_rt_ps5.py" --gguf "$S1" --out mtp-rt-d7
  mkdir -p mtp-rt-en-d7
  cp mtp-rt-d7/dense.bin mtp-rt-d7/dense.txt mtp-rt-d7/experts.bin mtp-rt-d7/experts.txt mtp-rt-en-d7/
  cp "$SRC/terminal/data/draft_vocab_en.bin" mtp-rt-en-d7/draft_vocab.bin
  step "drafter: Q2_K experts"
  # mtp_requant.py hard-links dense.bin, dense.txt and draft_vocab.bin from mtp-rt-en-d7: keep that folder
  PYTHONPATH="$SRC/engine/third_party/strata-gguf-py" python3 "$HERE/mtp_requant.py" --src mtp-rt-en-d7 --out mtp-rt-en-q2k-d7 --type q2_k
fi
cp "$HERE/../model/profile-strp-perbyte.bin" .
echo "acb17c55b596d050865614db97594554455f1ab2c5caf4d032661b487182782f  profile-strp-perbyte.bin" | sha256sum -c --quiet -
if [ ! -f "$T/strata-tok/tokenizer/tokenizer.json" ]; then
  step "tokenizer folder"
  python3 -I -c "
import sys; sys.path.insert(0, '$TOOLS')
import strata_tokenizer as ST
r = ST.extract_hf('$T/tokenizer', '$T/strata-tok', pre='qwen35')
print({k: (v if not isinstance(v, (list, dict)) else len(v)) for k, v in r.items()})"
  cp "$T/tokenizer/chat_template.jinja" "$T/tokenizer/generation_config.json" "$T/tokenizer/tokenizer_config.json" "$T/strata-tok/"
fi
step "done"
ls -la "$M" "$M/pack-iq3xxs-eb" "$M/mtp-rt-en-q2k-d7" "$T/strata-tok/tokenizer"
