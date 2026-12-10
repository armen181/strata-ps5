#!/bin/bash
# Restore the setuid/setgid bits that debugfs cannot preserve when the root
# tree is extracted without real root.  The list is the console's own
# `find / -xdev \( -perm -4000 -o -perm -2000 \)` output, filtered to paths
# that still exist.  Run inside the chroot, after package installation.
set -euo pipefail
LIST=${1:-/tmp/setid.list}
[ -f "$LIST" ] || { echo "missing $LIST"; exit 1; }
while read -r mode owner path; do
    [ -z "$mode" ] && continue
    case "$mode" in \#*) continue ;; esac
    [ -e "$path" ] || continue
    group=${owner#*:}
    if ! getent group "$group" >/dev/null 2>&1; then
        echo "skip $path (group $group no longer exists)"
        continue
    fi
    chown "$owner" "$path" 2>/dev/null || true
    chmod "$mode" "$path"
done < "$LIST"
echo "setuid/setgid modes restored from $(basename "$LIST")"
