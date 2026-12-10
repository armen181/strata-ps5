// SPDX-License-Identifier: MIT
// Mount the model inside a running Strata title's mount namespace.
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#ifndef CLONE_NEWNS
#define CLONE_NEWNS 0x00020000
#endif
extern int setns(int fd, int nstype);
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#define ENTRY(name, value) { (char *)(name), sizeof(name) }, { (char *)(value), strlen(value) + 1 }

static int read_file(const char *path, char *out, size_t size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    ssize_t n = read(fd, out, size - 1);
    close(fd);
    if (n < 0) return -1;
    out[n] = 0;
    return (int)n;
}

int main(void) {
    DIR *proc = opendir("/proc");
    if (!proc) { printf("{\"status\":\"error\",\"error\":\"no /proc\"}\n"); return 1; }
    int chosen = -1;
    struct dirent *entry;
    while ((entry = readdir(proc))) {
        if (entry->d_name[0] < '0' || entry->d_name[0] > '9') continue;
        const int pid = atoi(entry->d_name);
        char path[128], exe[512] = {0}, cmd[512] = {0};
        snprintf(path, sizeof(path), "/proc/%d/exe", pid);
        const ssize_t n = readlink(path, exe, sizeof(exe) - 1);
        if (n > 0) exe[n] = 0;
        snprintf(path, sizeof(path), "/proc/%d/cmdline", pid);
        read_file(path, cmd, sizeof(cmd));
        if (strstr(exe, "PPSA99584") || strstr(cmd, "PPSA99584") || strstr(exe, "eboot.bin")) {
            if (chosen < 0 || pid > chosen) chosen = pid;
        }
    }
    closedir(proc);
    if (chosen < 0) { printf("{\"status\":\"error\",\"error\":\"title process not found\"}\n"); return 1; }
    char ns[64];
    snprintf(ns, sizeof(ns), "/proc/%d/ns/mnt", chosen);
    const int fd = open(ns, O_RDONLY);
    if (fd < 0) { printf("{\"status\":\"error\",\"pid\":%d,\"error\":\"open ns: %s\"}\n", chosen, strerror(errno)); return 1; }
    if (setns(fd, CLONE_NEWNS) != 0) {
        printf("{\"status\":\"error\",\"pid\":%d,\"error\":\"setns: %s\"}\n", chosen, strerror(errno));
        close(fd);
        return 1;
    }
    close(fd);
    mkdir("/data/strata", 0777);
    mkdir("/data/strata/models", 0777);
    const char *src = "/proc/1/root/mnt/ext1/strata-native/models";
    struct iovec iov[] = {
        ENTRY("fstype", "nullfs"),
        ENTRY("from", src),
        ENTRY("fspath", "/data/strata/models"),
    };
    const int rc = nmount(iov, sizeof(iov) / sizeof(iov[0]), 0);
    const int err = errno;
    printf("{\"status\":\"%s\",\"pid\":%d,\"nmount_rc\":%d,\"errno\":%d,\"error\":\"%s\"}\n",
           rc == 0 ? "ok" : "error", chosen, rc, err, rc == 0 ? "" : strerror(err));
    return rc == 0 ? 0 : 1;
}
