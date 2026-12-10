#!/bin/bash
# Minimal runtime build: purge the desktop stack and the unused ROCm payload,
# install only the HIP runtime and the Strata server, and keep package state
# consistent where possible.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
MAN=/tmp/manifest

echo "== 1. protect the minimal keep list =="
mapfile -t KEEP < <(while read -r p; do
    [ -z "$p" ] && continue
    case "$p" in \#*) continue;; esac
    dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q 'install ok installed' && echo "$p"
done < "$MAN/keep-minimal.list")
apt-mark manual "${KEEP[@]}" >/tmp/apt-mark-min.log 2>&1 || true

echo "== 2. purge desktop, optional services and the unused toolchain =="
cat > /usr/sbin/policy-rc.d <<'EOS'
#!/bin/sh
exit 101
EOS
chmod +x /usr/sbin/policy-rc.d

purge_installed() {
    local list=$1 out=()
    mapfile -t names < "$list"
    for p in "${names[@]}"; do
        [ -z "$p" ] && continue
        case "$p" in \#*) continue;; esac
        if dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q 'install ok installed'; then
            out+=("$p")
        fi
    done
    if [ "${#out[@]}" -gt 0 ]; then
        echo "purge $(basename "$list"): ${#out[@]} packages"
        apt-get -y purge "${out[@]}" >>/tmp/min-purge.log 2>&1
    fi
}
purge_installed "$MAN/purge.list"
purge_installed "$MAN/purge-extra.list"
purge_installed "$MAN/minimal-purge.list"

echo "== 3. install the small tool set =="
apt-get update >>/tmp/min-apt-update.log 2>&1
mapfile -t EXTRA < <(grep -v '^#' "$MAN/install-minimal.list" | grep -v '^$')
apt-get install -y --no-install-recommends "${EXTRA[@]}" >>/tmp/min-extra.log 2>&1

echo "== 4. install the ROCm HIP runtime only (no compiler/LLVM) =="
cat > /etc/apt/sources.list.d/rocm.list <<'EOS'
deb [trusted=yes] https://repo.radeon.com/rocm/apt/7.2.4 noble main
EOS
apt-get update >>/tmp/min-rocm-update.log 2>&1
apt-get install -y --no-install-recommends --allow-unauthenticated \
    comgr hip-runtime-amd hsa-rocr hipblas hipblaslt rocblas rocsolver \
    rocm-core rocm-device-libs rocminfo rocprofiler-register roctracer \
    >>/tmp/min-rocm-install.log 2>&1
echo "minimal install phase complete"
