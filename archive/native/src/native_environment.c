// SPDX-License-Identifier: MIT
// Read-only, bounded launcher/process/file metadata. No command-line arguments,
// process memory, credentials or changes to the running environment.
#include <sys/types.h>
#include <sys/sysctl.h>
#include <sys/user.h>
#include <sys/stat.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

extern uint32_t sceLncUtilGetAppIdOfRunningBigApp(void);
extern int sceLncUtilGetAppTitleId(uint32_t, char *);

static void quote(const char *p, size_t limit) {
    putchar('"');
    for (size_t i = 0; i < limit && p[i]; ++i) {
        unsigned char c = (unsigned char)p[i];
        if (c == '"' || c == '\\') { putchar('\\'); putchar(c); }
        else if (c >= 32 && c < 127) putchar(c);
        else printf("\\u%04x", c);
    }
    putchar('"');
}
static void listing(const char *path) {
    printf("{\"path\":"); quote(path, 256);
    DIR *directory = opendir(path); int error = directory ? 0 : errno;
    printf(",\"open_errno\":%d,\"entries\":[", error);
    unsigned count = 0;
    if (directory) {
        struct dirent *entry;
        while (count < 128 && (entry = readdir(directory))) {
            if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
            if (count++) putchar(',');
            char full[1024]; struct stat st = {0};
            int n = snprintf(full, sizeof(full), "%s/%s", path, entry->d_name);
            int rc = n > 0 && (size_t)n < sizeof(full) ? lstat(full, &st) : -1;
            printf("{\"name\":"); quote(entry->d_name, sizeof(entry->d_name));
            printf(",\"stat_rc\":%d,\"mode\":%u,\"bytes\":%lld,\"mtime\":%lld}",
                   rc, (unsigned)(st.st_mode & 07777), (long long)st.st_size, (long long)st.st_mtime);
        }
        closedir(directory);
    }
    printf("],\"limit_reached\":%s}", count == 128 ? "true" : "false");
}
int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    // System services may log to stdout. Finish their calls before the frame.
    uint32_t app = sceLncUtilGetAppIdOfRunningBigApp(); char title[32] = {0};
    int title_rc = app != UINT32_MAX ? sceLncUtilGetAppTitleId(app, title) : -1;
    puts("STRATA_NATIVE_JSON_BEGIN");
    printf("{\"schema\":\"strata-native-environment-v1\",\"status\":\"ok\",\"unix_time\":%lld,\"directories\":[", (long long)time(NULL));
    const char *paths[] = {"/data", "/data/homebrew", "/data/etaHEN", "/data/shadowmount",
        "/data/homebrew/PPSA99584", "/data/homebrew/PPSA99584/sce_sys", "/data/homebrew/PPSA99584/sce_module"};
    for (size_t i = 0; i < sizeof(paths)/sizeof(paths[0]); ++i) { if (i) putchar(','); listing(paths[i]); }
    printf("],\"other_title_metadata\":{");
    const char *metadata_path="/data/homebrew/PPSA99000/sce_sys/param.json";
    int metadata_fd=open(metadata_path,O_RDONLY|O_NOFOLLOW);
    int metadata_errno=metadata_fd<0 ? errno : 0;
    char metadata[8193]={0}; ssize_t metadata_bytes=-1;
    if (metadata_fd>=0) {
        struct stat st;
        if (!fstat(metadata_fd,&st) && S_ISREG(st.st_mode) && st.st_size>0 && st.st_size<=8192)
            metadata_bytes=pread(metadata_fd,metadata,(size_t)st.st_size,0);
        close(metadata_fd);
    }
    printf("\"open_errno\":%d,\"bytes\":%lld,\"text\":",metadata_errno,(long long)metadata_bytes);
    quote(metadata,metadata_bytes>0 ? (size_t)metadata_bytes : 0);
    printf("},\"processes\":[");
    int mib[] = {CTL_KERN, KERN_PROC, KERN_PROC_PROC, 0}; size_t bytes = 0;
    int rc = sysctl(mib, 4, NULL, &bytes, NULL, 0); int process_error = rc ? errno : 0;
    size_t allocation = bytes <= (1U << 20) - 65536 ? bytes + 65536 : 0;
    void *memory = allocation ? malloc(allocation) : NULL; unsigned count = 0;
    if (!rc && memory) {
        bytes = allocation; rc = sysctl(mib, 4, memory, &bytes, NULL, 0);
        process_error = rc ? errno : 0;
        if (!rc) for (size_t offset = 0; offset + sizeof(struct kinfo_proc) <= bytes && count < 256;) {
            const struct kinfo_proc *p = (const struct kinfo_proc *)((const unsigned char *)memory + offset);
            if (p->ki_structsize < (int)sizeof(*p) || (size_t)p->ki_structsize > bytes - offset) break;
            if (count++) putchar(',');
            printf("{\"pid\":%d,\"name\":", p->ki_pid); quote(p->ki_comm, sizeof(p->ki_comm)); putchar('}');
            offset += (size_t)p->ki_structsize;
        }
    }
    free(memory);
    printf("],\"process_errno\":%d,\"process_bytes\":%zu,\"big_app_id\":%u,\"title_rc\":%d,\"running_title\":", process_error, bytes, app, title_rc);
    quote(title, sizeof(title));
    puts(",\"read_only\":true,\"inference_available\":false}\nSTRATA_NATIVE_JSON_END");
    fflush(stdout); _Exit(0);
}
