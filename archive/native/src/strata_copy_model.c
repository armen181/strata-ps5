// SPDX-License-Identifier: MIT
// Copy the downloaded model to the user partition, which a title can see.
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <signal.h>
#define SOURCE "/mnt/ext1/strata-native/models/qwen38-iq2-xs"
#define TARGET "/data/strata/models/qwen38-iq2-xs"
static int copy(const char *name) {
    char from[512], to[512];
    snprintf(from, sizeof(from), SOURCE "/%s", name);
    snprintf(to, sizeof(to), TARGET "/%s", name);
    int in = open(from, O_RDONLY), out = open(to, O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (in < 0 || out < 0) { printf("{\"status\":\"error\",\"file\":\"%s\",\"errno\":%d,\"error\":\"%s\"}\n", name, errno, strerror(errno)); return 1; }
    static char buffer[8 << 20];
    unsigned long long total = 0;
    for (;;) {
        ssize_t n = read(in, buffer, sizeof(buffer));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        ssize_t done = 0;
        while (done < n) {
            ssize_t w = write(out, buffer + done, (size_t)(n - done));
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) { close(in); close(out); return 1; }
            done += w;
        }
        total += (unsigned long long)n;
        if ((total & ((512ULL << 20) - 1)) < (unsigned long long)n) {
            printf("progress %s %llu\n", name, total);
            fflush(stdout);
        }
    }
    close(in); close(out);
    printf("{\"status\":\"ok\",\"file\":\"%s\",\"bytes\":%llu}\n", name, total);
    return 0;
}
int main(void) {
    signal(SIGPIPE, SIG_IGN);
    mkdir("/data/strata/models", 0777); mkdir(TARGET, 0777);
    freopen("/data/strata/models/copy.log", "w", stdout);
    setvbuf(stdout, NULL, _IONBF, 0);
    if (copy("Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf")) return 1;
    if (copy("Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf")) return 1;
    printf("{\"status\":\"ok\",\"target\":\"%s\"}\n", TARGET);
    freopen("/data/strata/models/done", "w", stdout);
    printf("ok\n");
    return 0;
}
