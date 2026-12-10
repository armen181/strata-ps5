#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
int main(void) {
    const char* path = "/data/strata/wbench.tmp";
    const size_t chunk = 32u << 20, total = 4ull << 30;
    char* buf = malloc(chunk); memset(buf, 0x5a, chunk);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-wbench-v1\",\"status\":\"%s\",\"steps\":[", fd >= 0 ? "ok" : "error");
    double t0 = now(), last = t0; size_t done = 0; int first = 1;
    while (fd >= 0 && done < total) {
        ssize_t n = pwrite(fd, buf, chunk, (off_t)done);
        if (n <= 0) break;
        done += (size_t)n;
        if (done % (512u << 20) == 0) { double t = now(); printf("%s{\"gb\":%.1f,\"s\":%.2f,\"GBps\":%.3f}", first ? "" : ",", done / 1e9, t - t0, 0.512 * 1.048576 / (t - last)); last = t; first = 0; }
    }
    double t1 = now(); if (fd >= 0) fsync(fd); double t2 = now();
    if (fd >= 0) close(fd);
    unlink(path);
    printf("],\"bytes\":%zu,\"write_s\":%.2f,\"fsync_s\":%.2f}\nSTRATA_NATIVE_JSON_END\n", done, t1 - t0, t2 - t1);
    return 0;
}
