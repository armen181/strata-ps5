#!/bin/bash
# q38_memcheck.sh - two memory checks for the PS5 engine (1 Dec 2026). Read only: it changes nothing.
#
#   q38_memcheck.sh                 print both checks once
#   q38_memcheck.sh -- CMD ARGS...  print the KFD counters, run CMD (e.g. a q38_quick_check.py run), print them again
#                                   with the difference
#
# 1. KFD queue evictions. When Linux moves or reclaims pages of memory the GPU uses without pinning it (our hot
#    extension, lazy K/V and resident set are registered host memory), amdgpu stops all of the process's GPU queues
#    until the pages are back. /sys/class/kfd/kfd/proc/<pid>/stats_<gpu>/evicted_ms counts the time the queues were
#    stopped. On our SSD-bound decode such pauses hide inside the SSD wait. If the counter grows during a benchmark,
#    the time is lost; if it stays flat, there is nothing to win here.
#    Source: upstream Strata open PR #3913 (measured 51.9 -> 58.6 t/s once removed, RX 7900 XTX), commits 03e687ace,
#    0a17fb99e. The files may need root to read: run with sudo if the values show "denied".
# 2. CMA. Pages reserved for the contiguous memory allocator count in MemAvailable but pinned memory cannot use them.
#    Our RAM floors (STRATA_PS5_* MemAvailable guards) read MemAvailable, so CMA would make them too optimistic.
#    Source: upstream Strata open PR #7589.
set -u

kfd_pids() {
    local d
    for d in /sys/class/kfd/kfd/proc/*/; do
        [ -d "$d" ] || continue
        basename "$d"
    done
}

kfd_snapshot() {    # prints "pid gpu evicted_ms" lines for every process with KFD open
    local pid s v
    for pid in $(kfd_pids); do
        for s in /sys/class/kfd/kfd/proc/"$pid"/stats_*; do
            [ -d "$s" ] || continue
            if v=$(cat "$s/evicted_ms" 2>/dev/null); then :; else v=denied; fi
            echo "$pid ${s##*/stats_} $v"
        done
    done
}

print_kfd() {
    local line pid gpu v name
    echo "KFD queue evictions (evicted_ms per process and GPU):"
    if [ -z "$(kfd_pids)" ]; then
        echo "  no process has the GPU open (start the model server first)"
        return
    fi
    kfd_snapshot | while read -r pid gpu v; do
        name=$(tr '\0' ' ' < /proc/"$pid"/cmdline 2>/dev/null | cut -c1-60)
        echo "  pid $pid gpu $gpu: $v ms   ${name:-?}"
    done
}

print_cma() {
    echo "CMA (pages MemAvailable counts that pinned memory cannot use):"
    grep -E '^(MemAvailable|CmaTotal|CmaFree):' /proc/meminfo | sed 's/^/  /'
    local n
    n=$(awk '$1 == "cma" {s += $2} END {print s + 0}' /proc/zoneinfo 2>/dev/null)
    echo "  zoneinfo 'cma' pages: ${n:-0}"
    if grep -qE '^CmaTotal: +0 kB' /proc/meminfo && [ "${n:-0}" = 0 ]; then
        echo "  -> no CMA: nothing to change"
    else
        echo "  -> CMA present: MemAvailable overstates what the engine can pin by up to CmaFree"
    fi
}

if [ "${1:-}" = "--" ]; then
    shift
    [ $# -gt 0 ] || { echo "usage: $0 -- CMD ARGS..." >&2; exit 2; }
    before=$(kfd_snapshot)
    print_kfd
    echo "running: $*"
    "$@"
    rc=$?
    after=$(kfd_snapshot)
    print_kfd
    echo "difference during the run (ms):"
    join <(echo "$before" | awk '{print $1":"$2, $3}' | sort) <(echo "$after" | awk '{print $1":"$2, $3}' | sort) |
        awk '{ if ($2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/) printf "  %s: +%d\n", $1, $3 - $2; else printf "  %s: %s -> %s\n", $1, $2, $3 }'
    print_cma
    exit $rc
fi

print_kfd
print_cma
