// SPDX-License-Identifier: MIT
#include <dirent.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static int read_file(const char *path, char *out, size_t size) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    size_t n = fread(out, 1, size - 1, f);
    fclose(f); out[n] = 0; return (int)n;
}
int main(void) {
    DIR *proc = opendir("/proc");
    if (!proc) return 1;
    struct dirent *entry;
    while ((entry = readdir(proc))) {
        if (entry->d_name[0] < '0' || entry->d_name[0] > '9') continue;
        int pid = atoi(entry->d_name);
        if (pid == getpid()) continue;
        char path[128], cmd[512] = {0}, exe[512] = {0};
        snprintf(path, sizeof(path), "/proc/%d/cmdline", pid);
        read_file(path, cmd, sizeof(cmd));
        snprintf(path, sizeof(path), "/proc/%d/exe", pid);
        ssize_t n = readlink(path, exe, sizeof(exe) - 1);
        if (n > 0) exe[n] = 0;
        if (strstr(cmd, "copy_model") || strstr(exe, "copy_model") ||
            strstr(cmd, "payload.elf") || strstr(exe, "payload.elf")) {
            printf("kill pid=%d exe=%s cmd=%s\n", pid, exe, cmd);
            kill(pid, SIGKILL);
        }
    }
    closedir(proc);
    return 0;
}
