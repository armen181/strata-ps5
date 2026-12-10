// inflight_probe.c (n12, 12 Nov 2026): samples /sys/block/nvme0n1/inflight (read requests in flight) every ~100 us
// for SECS seconds and writes the changes as text lines "t_ns reads" (CLOCK_MONOTONIC) to OUT. Read-only.
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static long long now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000LL + t.tv_nsec; }
int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: inflight_probe SECS OUT [PERIOD_US]\n"); return 2; }
    const double secs = atof(argv[1]);
    const long period = argc > 3 ? atol(argv[3]) : 100;
    int fd = open("/sys/block/nvme0n1/inflight", O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    size_t cap = 1 << 22, n = 0;
    long long* tt = malloc(cap * sizeof(long long)); int* vv = malloc(cap * sizeof(int));
    const long long t0 = now_ns(), end = t0 + (long long)(secs * 1e9);
    int last = -1; long long samples = 0;
    char buf[64];
    struct timespec sl = {0, period * 1000};
    for (;;) {
        const long long t = now_ns();
        if (t >= end) break;
        ssize_t r = pread(fd, buf, sizeof buf - 1, 0);
        if (r <= 0) break;
        buf[r] = 0;
        const int v = atoi(buf);
        ++samples;
        if (v != last && n < cap) { tt[n] = t; vv[n] = v; ++n; last = v; }
        if (period > 0) nanosleep(&sl, NULL);
    }
    const long long t1 = now_ns();
    FILE* f = fopen(argv[2], "w");
    if (!f) { perror("fopen"); return 1; }
    fprintf(f, "# start_ns %lld end_ns %lld samples %lld changes %zu\n", t0, t1, samples, n);
    for (size_t i = 0; i < n; ++i) fprintf(f, "%lld %d\n", tt[i], vv[i]);
    fclose(f);
    return 0;
}
