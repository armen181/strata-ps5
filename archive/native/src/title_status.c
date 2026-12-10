// SPDX-License-Identifier: MIT
// Read-only visibility of this project's staged title and its loader log rows.
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "title_config.h"

static void quote(const char *p) {
    putchar('"');
    for (; *p; ++p) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\') printf("\\%c", c);
        else if (c < 32 || c >= 127) printf("\\u%04x", c);
        else putchar(c);
    }
    putchar('"');
}
static void file(const char *path) {
    struct stat st = {0};
    int rc = lstat(path, &st), error = rc ? errno : 0;
    printf("{\"path\":"); quote(path);
    printf(",\"errno\":%d,\"bytes\":%lld,\"directory\":%s,\"regular_file\":%s}",
           error, (long long)st.st_size, !rc && S_ISDIR(st.st_mode) ? "true" : "false",
           !rc && S_ISREG(st.st_mode) ? "true" : "false");
}
int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    puts("STRATA_NATIVE_JSON_BEGIN");
    printf("{\"schema\":\"strata-native-title-status-v1\",\"status\":\"ok\",\"title_id\":\"%s\",\"files\":[", STRATA_TITLE_ID);
    const char *paths[] = {"/data/homebrew/" STRATA_TITLE_ID,
        "/data/homebrew/" STRATA_TITLE_ID "/eboot.bin",
        "/system_ex/app/" STRATA_TITLE_ID,
        "/system_ex/app/" STRATA_TITLE_ID "/sce_sys/param.json",
        "/data/homebrew/" STRATA_TITLE_ID "/sce_sys/icon0.png"};
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); ++i) { if (i) putchar(','); file(paths[i]); }
    printf("],\"selected_loader_log_rows\":[");
    int fd = open("/data/shadowmount/debug.log", O_RDONLY | O_NOFOLLOW);
    int log_errno = fd < 0 ? errno : 0;
    char buffer[65537]; ssize_t n = -1; unsigned rows = 0;
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
            off_t offset = st.st_size > 65536 ? st.st_size - 65536 : 0;
            n = pread(fd, buffer, 65536, offset);
            if (n >= 0) {
                buffer[n] = 0;
                char *at = buffer;
                while (*at && rows < 64) {
                    char *end = strchr(at, '\n');
                    if (end) *end = 0;
                    if (strstr(at, STRATA_TITLE_ID) || strstr(at, "ShadowMount") ||
                        strstr(at, "scan") || strstr(at, "Scan") || strstr(at, "register") ||
                        strstr(at, "Register failed") || strstr(at, "bridge unavailable")) {
                        if (rows++) putchar(','); quote(at);
                    }
                    if (!end) break;
                    at = end + 1;
                }
            }
        }
        close(fd);
    }
    printf("],\"log_open_errno\":%d,\"log_bytes_read\":%lld,\"selected_scan_config_rows\":[", log_errno, (long long)n);
    fd = open("/data/shadowmount/config.ini", O_RDONLY | O_NOFOLLOW);
    rows = 0;
    if (fd >= 0) {
        n = read(fd, buffer, sizeof(buffer) - 1);
        if (n >= 0) {
            buffer[n] = 0;
            char *at = buffer;
            while (*at && rows < 32) {
                char *end = strchr(at, '\n'); if (end) *end = 0;
                while (*at == ' ' || *at == '\t') ++at;
                if (!strncmp(at, "scanpath=", 9) || !strncmp(at, "scan_interval_seconds=", 22) ||
                    !strncmp(at, "stability_wait_seconds=", 23) || !strncmp(at, "debug=", 6)) {
                    if (rows++) putchar(','); quote(at);
                }
                if (!end) break;
                at = end + 1;
            }
        }
        close(fd);
    }
    printf("],\"inference_available\":false}\n");
    puts("STRATA_NATIVE_JSON_END");
    fflush(stdout); _Exit(0);
}
