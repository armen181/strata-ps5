#!/bin/bash
# Download the model (resumable; every file is checked against its SHA-256). About 57 GB; run it in screen or with nohup.
#   /data/models/qwen4-35b-a3b-gsq-rco/   ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS: shard 1 (with Qwen's 7 Dec 2026 draft
#                                         layer), the n-gram table (shard 2), the picture tower (mmproj)
#   /data/models/qwen4-35b-a3b/tokenizer/ the tokenizer files of strata-engine/Qwen4-35B-A3B-Strata
#   NGRAM=q8 get-model.sh      the smaller n-gram table (Q8_0, 21.8 GB) instead of the full-precision one (BF16, 41 GB). Both can
#                              be installed; the last call decides which one the configurations use (through the shard 2 link).
#   get-model.sh q4ks | iq2s   another size of the same model, beside the standard one (docs/06-model.md, 6.5). It shares the
#                              n-gram table, the picture tower, the tokenizer and the drafter: get the standard model first.
# Both repositories are pinned to the revisions this setup was built from. Accept the model license on the model page first.
set -u
M=${M:-/data/models/qwen4-35b-a3b-gsq-rco}   # M=... T=... put the files elsewhere (tests)
T=${T:-/data/models/qwen4-35b-a3b}
ISTA=https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88
ISTA2=https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/38e9fe264223145a2c0b52e77d569da0a1161e9f
TOK=https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/e41f3637798568c4e0f7844bf14c217bbbe0f69e
fail=0
get() {   # get URL FILE SHA256
  local url=$1 f=$2 want=$3
  mkdir -p "$(dirname "$f")"
  if [ -f "$f" ] && echo "$want  $f" | sha256sum -c --quiet - 2>/dev/null; then echo "ok    $f"; return; fi
  for try in 1 2 3 4 5 6 7 8; do
    echo "[$(date +%T)] get $(basename "$f") (try $try)"
    curl -sSL --fail -C - --retry 5 --retry-delay 5 -o "$f.part" "$url" && break
    sleep 10
  done
  if echo "$want  $f.part" | sha256sum -c --quiet - 2>/dev/null; then mv -f "$f.part" "$f"; echo "OK    $f"
  else echo "BAD   $f (checksum mismatch; delete $f.part and run again)"; fail=1; fi
}
case "${1:-}" in
  "") ;;
  q4ks) get "$ISTA2/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf" "$M-q4ks/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf" \
            1176f80cdc04a581ce8490405217ee98112fd96fec488d02d8bd6d4f4390f374; exit $fail ;;
  iq2s) get "$ISTA2/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf" "$M-iq2s/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf" \
            d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11; exit $fail ;;
  *) echo "usage: $0 [q4ks | iq2s]"; exit 2 ;;
esac
get "$ISTA/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" "$M/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" \
    6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033
case "${NGRAM:-bf16}" in
  bf16) NG=Qwen4-35B-A3B-ngram-BF16.gguf; get "$ISTA2/ngram/$NG" "$M/ngram/$NG" 7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49 ;;
  q8)   NG=Qwen4-35B-A3B-ngram-Q8_0.gguf; get "$ISTA/ngram/$NG" "$M/ngram/$NG" 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e ;;
  *) echo "NGRAM must be bf16 or q8"; exit 2 ;;
esac
get "$ISTA/mmproj-Qwen4-35B-A3B-BF16.gguf" "$M/mmproj-Qwen4-35B-A3B-BF16.gguf" \
    93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a
# the n-gram table is the model's second shard; every configuration reads it through this link
[ -f "$M/ngram/$NG" ] && ln -sfn "ngram/$NG" "$M/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
get "$TOK/tokenizer/tokenizer.json" "$T/tokenizer/tokenizer.json" acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e
get "$TOK/tokenizer/chat_template.jinja" "$T/tokenizer/chat_template.jinja" 33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0
get "$TOK/tokenizer/tokenizer_config.json" "$T/tokenizer/tokenizer_config.json" 316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9
get "$TOK/tokenizer/generation_config.json" "$T/tokenizer/generation_config.json" fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc
get "$TOK/tokenizer/tiktoken.model" "$T/tokenizer/tiktoken.model" 0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315
[ $fail = 0 ] && echo "ALL OK" || { echo "SOME FILES FAILED"; exit 1; }
