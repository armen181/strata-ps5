#!/bin/bash
# Download ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO IQ3_S to the PS5.
#
# Run as user ps5. Resumable: rerunning continues partial files.
# Disk check is 85 GiB; the model is 83,617,662,656 bytes (77.9 GiB).
#
# Memory note (QWEN38_HANDOVER.md): a large download alongside the model
# server has tripped the supervisor before (GTT 6.56 GB, MemAvailable 804 MB).
# Stop the server first if you are not willing to lose it.
set -euo pipefail

root=/data/models/qwen38-iq3-s
repo=ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF
revision=ed59f92082b1e93c0e96d60a8b11aab089b52f09
base="https://huggingface.co/$repo/resolve/$revision"

mkdir -p "$root"
status="$root/download.status"
printf 'started %s\nrevision %s\n' "$(date -u +%FT%TZ)" "$revision" > "$status"
trap 'rc=$?; printf "finished %s exit=%d\n" "$(date -u +%FT%TZ)" "$rc" >> "$status"' EXIT

available=$(df -B1 --output=avail /data | tail -n 1)
required=$((85 * 1024 * 1024 * 1024))
if (( available < required )); then
    echo "need at least 85 GiB free; only $available bytes are available" >&2
    exit 3
fi

while IFS='|' read -r rel size sha; do
    [[ -n "$rel" ]] || continue
    dest="$root/$rel"
    mkdir -p "$(dirname "$dest")"
    have=$(stat -c %s "$dest" 2>/dev/null || echo 0)
    if [[ "$have" == "$size" ]]; then
        printf 'complete %s %s\n' "$rel" "$size" >> "$status"
        continue
    fi
    printf 'downloading %s %s existing=%s\n' "$rel" "$size" "$have" >> "$status"
    wget --continue --tries=20 --timeout=120 --waitretry=10 --retry-connrefused \
        --progress=dot:giga --output-document="$dest" "$base/$rel" >> "$root/download.log" 2>&1
    now=$(stat -c %s "$dest")
    if [[ "$now" != "$size" ]]; then
        echo "size mismatch for $rel: expected $size, got $now" >&2
        exit 4
    fi
    printf 'complete %s %s\n' "$rel" "$size" >> "$status"
done <<'FILES'
.gitattributes|2413|
README.md|15693|
IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf|54817524224|4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3
IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf|28800138432|316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113
mmproj-Qwen3.8-Flash-Next-BF16.gguf|907543008|b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0
tensor-allocation/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.rco-allocation.txt|39368|
assets/banner.png|309501|42ce97689e7497dcc46a2fe4701e70ee39ad856f9edffaae3b3220ea5628e076
assets/plots/Qwen3.8-Flash-Next-aime25_vs_avg_bit_width.png|63324|
assets/plots/Qwen3.8-Flash-Next-gpqa_diamond_vs_avg_bit_width.png|70514|
assets/plots/Qwen3.8-Flash-Next-lcb_vs_avg_bit_width.png|68136|
assets/plots/Qwen3.8-Flash-Next-prefill_throughput.png|86320|
assets/plots/Qwen3.8-Flash-Next-task_avg_vs_avg_bit_width.png|73744|
FILES

# Verify the large shards and the vision projector, not the small text files.
while IFS='|' read -r rel size sha; do
    [[ -n "$sha" ]] || continue
    actual=$(sha256sum "$root/$rel" | awk '{print $1}')
    if [[ "$actual" != "$sha" ]]; then
        echo "SHA-256 mismatch for $rel: expected $sha, got $actual" >&2
        exit 5
    fi
    printf 'verified %s %s\n' "$rel" "$sha" >> "$status"
done <<'HASHES'
IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf|54817524224|4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3
IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf|28800138432|316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113
mmproj-Qwen3.8-Flash-Next-BF16.gguf|907543008|b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0
assets/banner.png|309501|42ce97689e7497dcc46a2fe4701e70ee39ad856f9edffaae3b3220ea5628e076
HASHES

touch "$root/COMPLETE"
