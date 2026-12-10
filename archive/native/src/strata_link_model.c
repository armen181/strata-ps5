// SPDX-License-Identifier: MIT
// Hard-link the staged model into the active title's download0. Both paths are
// on /user, so this costs no extra space and is visible as real files.
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#define SOURCE "/user/strata-models/qwen38-iq2-xs"
int main(void) {
    DIR *sandbox = opendir("/mnt/sandbox");
    if (!sandbox) { printf("{\"status\":\"error\",\"error\":\"no sandbox\"}\n"); return 1; }
    char best[256] = {0};
    time_t best_time = 0;
    struct dirent *entry;
    while ((entry = readdir(sandbox))) {
        if (strncmp(entry->d_name, "PPSA99584_", 10) != 0) continue;
        char log[320];
        snprintf(log, sizeof(log), "/mnt/sandbox/%s/download0/hui/dev/app.log", entry->d_name);
        struct stat st;
        if (stat(log, &st) == 0 && st.st_mtime >= best_time) {
            best_time = st.st_mtime;
            snprintf(best, sizeof(best), "/mnt/sandbox/%s/download0", entry->d_name);
        }
    }
    closedir(sandbox);
    if (!best[0]) { printf("{\"status\":\"error\",\"error\":\"no active sandbox\"}\n"); return 1; }
    char target[320];
    snprintf(target, sizeof(target), "%s/strata-models/qwen38-iq2-xs", best);
    mkdir("/mnt/sandbox", 0777);
    char parent[320];
    snprintf(parent, sizeof(parent), "%s/strata-models", best);
    mkdir(parent, 0777);
    mkdir(target, 0777);
    DIR *source = opendir(SOURCE);
    if (!source) { printf("{\"status\":\"error\",\"error\":\"staged model missing\"}\n"); return 1; }
    int linked = 0, failed = 0;
    while ((entry = readdir(source))) {
        if (entry->d_name[0] == '.') continue;
        char from[512], to[512];
        snprintf(from, sizeof(from), SOURCE "/%s", entry->d_name);
        snprintf(to, sizeof(to), "%s/%s", target, entry->d_name);
        if (link(from, to) == 0) ++linked;
        else { ++failed; printf("link failed %s: %s\n", entry->d_name, strerror(errno)); }
    }
    closedir(source);
    printf("{\"status\":\"%s\",\"target\":\"%s\",\"linked\":%d,\"failed\":%d}\n",
           failed == 0 ? "ok" : "error", target, linked, failed);
    return failed == 0 ? 0 : 1;
}
