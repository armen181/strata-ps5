// SPDX-License-Identifier: MIT
// Payload: make the M.2 model folder visible inside the running Strata title
// (PPSA99584) as /m2, read-only, with a nullfs mount in the title's sandbox
// directory. Built with -DSTRATA_UNMOUNT it removes that mount again from every
// PPSA99584 sandbox (run it before closing or relaunching the title).
// Touches only /mnt/sandbox/PPSA99584_*/m2; never another title.
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#ifndef STRATA_M2_SOURCE
#define STRATA_M2_SOURCE "/mnt/ext1/strata-native"
#endif
#define TITLE_PREFIX "PPSA99584_"
#define ENTRY(name, value) { (char *)(name), sizeof(name) }, { (char *)(value), strlen(value) + 1 }

int main(void) {
    DIR *dir = opendir("/mnt/sandbox");
    if (!dir) {
        printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-m2-mount-v1\",\"status\":\"error\","
               "\"error\":\"no /mnt/sandbox\"}\nSTRATA_NATIVE_JSON_END\n");
        return 1;
    }
    char best[256] = {0}, list[2048] = {0};
    time_t best_time = 0;
    int unmounted = 0, errors = 0;
    struct dirent *entry;
    while ((entry = readdir(dir))) {
        if (strncmp(entry->d_name, TITLE_PREFIX, strlen(TITLE_PREFIX)) != 0) continue;
        char path[320];
#ifdef STRATA_UNMOUNT
        snprintf(path, sizeof path, "/mnt/sandbox/%s/m2", entry->d_name);
        struct statfs fs;
        if (statfs(path, &fs) == 0 && strcmp(fs.f_fstypename, "nullfs") == 0 &&
            strcmp(fs.f_mntonname, path) == 0) {
#ifdef STRATA_FORCE
            if (unmount(path, MNT_FORCE) == 0) ++unmounted;
#else
            if (unmount(path, 0) == 0) ++unmounted;
#endif
            else ++errors;
            size_t used = strlen(list);
            snprintf(list + used, sizeof list - used, "%s\"%s\"", used ? "," : "", path);
        }
#else
        // The running sandbox is the one whose app log the title touched last.
        snprintf(path, sizeof path, "/mnt/sandbox/%s/download0/hui/dev/app.log", entry->d_name);
        struct stat st;
        if (stat(path, &st) == 0 && st.st_mtime >= best_time) {
            best_time = st.st_mtime;
            snprintf(best, sizeof best, "/mnt/sandbox/%s", entry->d_name);
        }
#endif
    }
    closedir(dir);
#ifdef STRATA_UNMOUNT
    printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-m2-mount-v1\",\"status\":\"%s\","
           "\"mode\":\"unmount\",\"unmounted\":%d,\"errors\":%d,\"paths\":[%s]}\nSTRATA_NATIVE_JSON_END\n",
           errors ? "error" : "ok", unmounted, errors, list);
    return errors ? 1 : 0;
#else
    if (!best[0]) {
        printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-m2-mount-v1\",\"status\":\"error\","
               "\"error\":\"no running PPSA99584 sandbox\"}\nSTRATA_NATIVE_JSON_END\n");
        return 1;
    }
    char target[320];
    snprintf(target, sizeof target, "%s/m2", best);
    mkdir(target, 0755);
    struct statfs fs;
    int already = statfs(target, &fs) == 0 && strcmp(fs.f_mntonname, target) == 0;
    int rc = 0, err = 0;
    if (!already) {
        struct iovec iov[] = {
            ENTRY("fstype", "nullfs"),
            ENTRY("from", STRATA_M2_SOURCE),
            ENTRY("fspath", target),
        };
        rc = nmount(iov, sizeof iov / sizeof iov[0], MNT_RDONLY);
        err = rc ? errno : 0;
    }
    printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-m2-mount-v1\",\"status\":\"%s\","
           "\"mode\":\"mount\",\"source\":\"%s\",\"target\":\"%s\",\"already\":%s,\"nmount_rc\":%d,"
           "\"errno\":%d,\"error\":\"%s\"}\nSTRATA_NATIVE_JSON_END\n",
           rc == 0 ? "ok" : "error", STRATA_M2_SOURCE, target, already ? "true" : "false", rc, err,
           rc == 0 ? "" : strerror(err));
    return rc == 0 ? 0 : 1;
#endif
}
