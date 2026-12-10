#!/usr/bin/env bash
# Scan the files git would publish for things that must not go public:
# large files, private network addresses, home folders other than /home/ps5, email addresses,
# tokens and keys. Run from the repository root before every push. Exit code 1 = something found.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 2

mapfile -d '' files < <(git ls-files -z --cached --others --exclude-standard)
text=()
for f in "${files[@]}"; do
    [[ -f "$f" ]] && grep -Iq . "$f" 2>/dev/null && text+=("$f")
done
found=0
report() { printf '\n== %s\n%s\n' "$1" "$2"; found=1; }

big=$(for f in "${files[@]}"; do [[ -f "$f" ]] && s=$(stat -c %s "$f") && (( s > 5*1024*1024 )) && echo "$s $f"; done)
[[ -n "$big" ]] && report "files over 5 MB (GitHub refuses over 100 MB)" "$big"

bin=$(for f in "${files[@]}"; do [[ -f "$f" ]] && ! grep -Iq . "$f" 2>/dev/null && [[ -s "$f" ]] && echo "$f"; done \
      | grep -vE '\.(png|jpg|jpeg)$' | grep -vxF -e 'archive/console/draft_vocab_en32.bin' -e 'qwen4/model/profile-strp-perbyte.bin')
[[ -n "$bin" ]] && report "binary files (check each one is meant to be published)" "$bin"

ips=$(grep -HnoE '\b(192\.168|10|172\.(1[6-9]|2[0-9]|3[01]))(\.[0-9]{1,3}){2,3}\b' "${text[@]}" 2>/dev/null \
      | awk -F: '{ split($3, o, "."); ok = 1; for (i in o) if (o[i] > 255) ok = 0; if (ok && $3 ~ /^(192\.168|10\.|172\.)/ && split($3, p, ".") == 4) print }')
[[ -n "$ips" ]] && report "private network addresses" "$ips"

homes=$(grep -HnoE '/home/[A-Za-z0-9_.-]+' "${text[@]}" 2>/dev/null | grep -v '/home/ps5' | grep -v '/home/<' | sort -u)
[[ -n "$homes" ]] && report "home folders other than /home/ps5" "$homes"

mails=$(grep -HnoE '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' "${text[@]}" 2>/dev/null \
        | grep -viE 'noreply|@users\.noreply\.github\.com|git@github\.com|@example\.' | sort -u)
[[ -n "$mails" ]] && report "email addresses" "$mails"

keys=$(grep -HnE 'hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_|sk-[A-Za-z0-9]{20,}|sk-ant-|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY|ssh-(rsa|ed25519) AAAA|tskey-' \
       "${text[@]}" 2>/dev/null | grep -v "^tools/check-publish.sh:" | cut -c1-160)
[[ -n "$keys" ]] && report "tokens or keys" "$keys"

if [[ $found == 0 ]]; then
    echo "check-publish: clean (${#files[@]} files, ${#text[@]} text)"
else
    echo; echo "check-publish: review the findings above before you push"; exit 1
fi
