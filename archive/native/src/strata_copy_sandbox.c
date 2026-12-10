// SPDX-License-Identifier: MIT
// Copy the model into the active title's download0 as real files.
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>
#define SOURCE "/mnt/ext1/strata-native/models/qwen38-iq2-xs"
#define LOG "/data/strata/copy2.log"
static int copy(const char *from, const char *to) {
    int in = open(from, O_RDONLY), out = open(to, O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (in < 0 || out < 0) { printf("open failed %s: %s\n", from, strerror(errno)); return 1; }
    static char buffer[16 << 20];
    unsigned long long total = 0;
    for (;;) {
        ssize_t n = read(in, buffer, sizeof(buffer));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        ssize_t done = 0;
        while (done < n) {
            ssize_t w = write(out, buffer + done, (size_t)(n - done));
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) { printf("write failed: %s\n", strerror(errno)); close(in); close(out); return 1; }
            done += w;
        }
        total += (unsigned long long)n;
        if ((total & ((1ULL << 30) - 1)) < (unsigned long long)n) {
            printf("progress %s %llu\n", to, total); fflush(stdout);
        }
    }
    close(in); close(out);
    printf("done %s %llu\n", to, total); fflush(stdout);
    return 0;
}
int main(void) {
    signal(SIGPIPE, SIG_IGN);
    FILE *log = fopen(LOG, "w");
    if (log) { dup2(fileno(log), 1); setvbuf(stdout, NULL, _IONBF, 0); }
    struct statvfs vfs;
    if (statvfs("/user", &vfs) == 0) {
        unsigned long long free_bytes = (unsigned long long)vfs.f_bavail * vfs.f_frsize;
        printf("free %llu\n", free_bytes); fflush(stdout);
        if (free_bytes < (80ULL << 30)) { printf("refusing: less than 80 GiB free\n"); return 1; }
    }
    DIR *sandbox = opendir("/mnt/sandbox");
    if (!sandbox) { printf("no sandbox\n"); return 1; }
    char best[256] = {0}; time_t best_time = 0; struct dirent *entry;
    while ((entry = readdir(sandbox))) {
        if (strncmp(entry->d_name, "PPSA99584_", 10) != 0) continue;
        char path[320]; snprintf(path, sizeof(path), "/mnt/sandbox/%s/download0/hui/dev/app.log", entry->d_name);
        struct stat st;
        if (stat(path, &st) == 0 && st.st_mtime >= best_time) {
            best_time = st.st_mtime;
            snprintf(best, sizeof(best), "/mnt/sandbox/%s/download0", entry->d_name);
        }
    }
    closedir(sandbox);
    if (!best[0]) { printf("no active sandbox\n"); return 1; }
    char target[320]; snprintf(target, sizeof(target), "%s/strata-models", best);
    mkdir(target, 0777);
    snprintf(target, sizeof(target), "%s/strata-models/qwen38-iq2-xs", best);
    mkdir(target, 0777);
    printf("target %s\n", target); fflush(stdout);
    const char *files[] = {
        "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
        "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf",
    };
    for (unsigned i = 0; i < 2; ++i) {
        char from[512], to[512];
        snprintf(from, sizeof(from), SOURCE "/%s", files[i]);
        snprintf(to, sizeof(to), "%s/%s", target, files[i]);
        if (copy(from, to)) return 1;
    }
    printf("all done\n");
    return 0;
}
