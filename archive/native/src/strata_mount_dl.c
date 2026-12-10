// SPDX-License-Identifier: MIT
// Mount the model inside the newest PPSA99584 sandbox's download0.
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#define ENTRY(name, value) { (char *)(name), sizeof(name) }, { (char *)(value), strlen(value) + 1 }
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
#ifndef STRATA_DL_SUBDIR
#define STRATA_DL_SUBDIR "strata-models"
#endif
    snprintf(target, sizeof(target), "%s/%s", best, STRATA_DL_SUBDIR);
    mkdir(target, 0777);
    const char *src = "/mnt/ext1/strata-native/models";
    struct iovec iov[] = {
        ENTRY("fstype", "nullfs"),
        ENTRY("from", src),
        ENTRY("fspath", target),
    };
    const int rc = nmount(iov, sizeof(iov) / sizeof(iov[0]), 0);
    printf("{\"status\":\"%s\",\"target\":\"%s\",\"nmount_rc\":%d,\"errno\":%d,\"error\":\"%s\"}\n",
           rc == 0 ? "ok" : "error", target, rc, errno, rc == 0 ? "" : strerror(errno));
    return rc == 0 ? 0 : 1;
}
