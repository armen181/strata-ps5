#!/bin/bash
# Download the model (resumable; every file is checked against its SHA-256). About 38 GB; run it in screen or with nohup.
#   /data/models/qwen4-35b-a3b-gsq-rco/   ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS: shard 1 (with Qwen's 7 Dec 2026 draft
#                                         layer), the n-gram table (shard 2), the picture tower (mmproj)
#   /data/models/qwen4-35b-a3b/tokenizer/ the tokenizer files of strata-engine/Qwen4-35B-A3B-Strata
# Both repositories are pinned to the revisions this setup was built from. Accept the model license on the model page first.
set -u
M=${M:-/data/models/qwen4-35b-a3b-gsq-rco}   # M=... T=... put the files elsewhere (tests)
T=${T:-/data/models/qwen4-35b-a3b}
ISTA=https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88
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
get "$ISTA/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" "$M/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" \
    6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033
get "$ISTA/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" "$M/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" \
    537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e
get "$ISTA/mmproj-Qwen4-35B-A3B-BF16.gguf" "$M/mmproj-Qwen4-35B-A3B-BF16.gguf" \
    93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a
# the n-gram table is the model's second shard
ln -sfn ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf "$M/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
get "$TOK/tokenizer/tokenizer.json" "$T/tokenizer/tokenizer.json" acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e
get "$TOK/tokenizer/chat_template.jinja" "$T/tokenizer/chat_template.jinja" 33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0
get "$TOK/tokenizer/tokenizer_config.json" "$T/tokenizer/tokenizer_config.json" 316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9
get "$TOK/tokenizer/generation_config.json" "$T/tokenizer/generation_config.json" fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc
get "$TOK/tokenizer/tiktoken.model" "$T/tokenizer/tiktoken.model" 0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315
[ $fail = 0 ] && echo "ALL OK" || { echo "SOME FILES FAILED"; exit 1; }
