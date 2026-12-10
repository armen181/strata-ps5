// SPDX-License-Identifier: MIT
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static void read_file(const char *path, char *out, size_t size) {
    FILE *f = fopen(path, "rb"); if (!f) { out[0]=0; return; }
    size_t n = fread(out, 1, size - 1, f); fclose(f); out[n] = 0;
}
int main(void) {
    DIR *proc = opendir("/proc"); if (!proc) return 1;
    struct dirent *entry;
    while ((entry = readdir(proc))) {
        if (entry->d_name[0] < '0' || entry->d_name[0] > '9') continue;
        int pid = atoi(entry->d_name);
        char path[128], cmd[512] = {0}, exe[512] = {0}, io[256] = {0};
        snprintf(path, sizeof(path), "/proc/%d/cmdline", pid); read_file(path, cmd, sizeof(cmd));
        snprintf(path, sizeof(path), "/proc/%d/exe", pid);
        ssize_t n = readlink(path, exe, sizeof(exe) - 1); if (n > 0) exe[n] = 0;
        snprintf(path, sizeof(path), "/proc/%d/io", pid); read_file(path, io, sizeof(io));
        printf("%d exe=%s cmd=%s io=%s\n", pid, exe, cmd, io);
    }
    closedir(proc); return 0;
}
