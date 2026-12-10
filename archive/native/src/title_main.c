// SPDX-License-Identifier: MIT
// Finite headless admission, with an optional bounded GPU component check.
#include "ps5_native/runtime.h"
#include "title_config.h"
#include <ps5platform/kernel.h>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

extern int sceSystemServiceLoadExec(const char *, const char *const *);
#ifdef STRATA_TITLE_GPU_CHECK
extern int strata_native_gpu_check(char *, size_t);
#endif

static int64_t pool_size(void *ctx) { (void)ctx; return sceKernelGetDirectMemorySize(); }
static int available(void *ctx, int64_t end, size_t *bytes) {
    (void)ctx; int64_t at = 0;
    return sceKernelAvailableDirectMemorySize(0, end, 0x10000, &at, bytes);
}
static int allocate(void *ctx, int64_t end, size_t bytes, int64_t *physical) {
    (void)ctx;
    return sceKernelAllocateDirectMemory(0, end, bytes, 0x10000, PS5_KERNEL_DIRECT_TYPE_CPU, physical);
}
static int map(void *ctx, int64_t physical, size_t bytes, void **address) {
    (void)ctx;
    return sceKernelMapDirectMemory(address, bytes,
        PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
        PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE, 0, physical, 0x10000);
}
static int unmap(void *ctx, void *address, size_t bytes) {
    (void)ctx; return sceKernelMunmap(address, bytes);
}
static int release(void *ctx, int64_t physical, size_t bytes) {
    (void)ctx; return sceKernelReleaseDirectMemory(physical, bytes);
}

/* A bounded outbound result channel. No console listener and no command API. */
static int callback(const char *text, size_t bytes) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return errno;
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) { close(fd); return EIO; }
    struct sockaddr_in address = {0};
    address.sin_len = sizeof(address); address.sin_family = AF_INET;
    address.sin_port = htons(STRATA_TITLE_CALLBACK_PORT);
    if (inet_pton(AF_INET, STRATA_TITLE_CALLBACK_IP, &address.sin_addr) != 1) { close(fd); return EINVAL; }
    int rc = connect(fd, (struct sockaddr *)&address, sizeof(address));
    struct pollfd pollfd = {fd, POLLOUT, 0};
    if (rc < 0 && errno != EINPROGRESS) { rc = errno; close(fd); return rc; }
    if (rc < 0) {
        int error = 0; socklen_t n = sizeof(error);
        if (poll(&pollfd, 1, 3000) != 1 || getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &n) || error) {
            close(fd); return error ? error : ETIMEDOUT;
        }
    }
    size_t sent = 0;
    while (sent < bytes) {
        ssize_t n = send(fd, text + sent, bytes - sent, MSG_NOSIGNAL);
        if (n > 0) { sent += (size_t)n; continue; }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) && poll(&pollfd, 1, 3000) == 1) continue;
        close(fd); return EIO;
    }
    shutdown(fd, SHUT_WR); close(fd); return 0;
}

static void mark(const char *s) {
    int fd = open("/data/strata-native/title-" STRATA_TITLE_BUILD_ID ".log",
                  O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW, 0600);
    if (fd >= 0) {
        (void)write(fd, s, strlen(s));
        (void)write(fd, "\n", 1);
        fsync(fd);
        close(fd);
    }
}

int main(void) {
    mark("start");
    const strata_native_memory_ops ops = {NULL, pool_size, available, allocate, map, unmap, release};
    strata_native_admission r;
    strata_native_check_memory(&ops, &r);
    mark(r.passed ? "memory_ok" : "memory_fail");
    char gpu_report[2048] = "{\"status\":\"not_requested\"}";
    int gpu_attempted = 0;
#ifdef STRATA_TITLE_GPU_CHECK
    if (r.passed) {
        gpu_attempted = 1;
        (void)strata_native_gpu_check(gpu_report, sizeof(gpu_report));
    } else {
        strcpy(gpu_report, "{\"status\":\"skipped_memory_admission_failed\"}");
    }
#endif
    mark("gpu_done");
    size_t flex = 0, free_flex = 0;
    int flex_rc = sceKernelConfiguredFlexibleMemorySize(&flex);
    int free_flex_rc = sceKernelAvailableFlexibleMemorySize(&free_flex);
    /* Only inspect the selected first shard's existing header, never its full
     * data. An unfinished .part is explicitly distinguished in the receipt. */
    const char *path = STRATA_TITLE_MODEL_PATH;
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    int model_errno = fd < 0 ? errno : 0;
    struct stat st = {0};
    int stat_rc = fd >= 0 ? fstat(fd, &st) : -1;
    unsigned char header[24] = {0};
    ssize_t read_bytes = fd >= 0 && !stat_rc && S_ISREG(st.st_mode) ? pread(fd, header, sizeof(header), 0) : -1;
    if (fd >= 0) close(fd);
    char text[4096];
    int n = snprintf(text, sizeof(text),
        "{\"schema\":\"strata-native-title-admission-v1\",\"title_id\":\"%s\","
        "\"build_id\":\"%s\",\"execution_context\":\"native-title\",\"pid\":%d,"
        "\"status\":\"%s\",\"inference_available\":false,\"generated_tokens\":0,\"gpu_execution_tested\":%s,\"gpu_check\":%s,"
        "\"memory\":{\"pool_bytes\":%lld,\"largest_available_bytes\":%llu,\"probe_bytes\":%u,"
        "\"available_called\":%d,\"available_rc\":%d,\"allocate_called\":%d,\"allocate_rc\":%d,"
        "\"map_called\":%d,\"map_rc\":%d,\"cpu_pattern_ok\":%d,"
        "\"unmap_called\":%d,\"unmap_rc\":%d,\"release_called\":%d,\"release_rc\":%d,"
        "\"flexible_rc\":%d,\"flexible_bytes\":%llu,\"flexible_free_rc\":%d,\"flexible_free_bytes\":%llu},"
        "\"model\":{\"path\":\"%s\",\"open_errno\":%d,\"stat_rc\":%d,\"file_bytes\":%lld,"
        "\"regular_file\":%s,\"header_bytes\":%lld,\"gguf_magic\":%s,\"verified_complete\":false},"
        "\"shutdown\":\"sceSystemServiceLoadExec_exit_requested_after_report\"}\n",
        STRATA_TITLE_ID, STRATA_TITLE_BUILD_ID, getpid(), r.passed ? "memory_component_passed" : "memory_component_failed",
        gpu_attempted ? "true" : "false", gpu_report,
        (long long)r.pool_bytes, (unsigned long long)r.available_bytes, STRATA_NATIVE_PROBE_BYTES,
        r.available_called, r.available_rc, r.allocate_called, r.allocate_rc, r.map_called, r.map_rc, r.cpu_pattern_ok,
        r.unmap_called, r.unmap_rc, r.release_called, r.release_rc,
        flex_rc, (unsigned long long)flex, free_flex_rc, (unsigned long long)free_flex,
        path, model_errno, stat_rc, (long long)st.st_size, S_ISREG(st.st_mode) ? "true" : "false",
        (long long)read_bytes, read_bytes == sizeof(header) && !memcmp(header, "GGUF", 4) ? "true" : "false");
    if (n > 0 && (size_t)n < sizeof(text)) {
        mark("report");
        int out = open("/download0/strata-native-" STRATA_TITLE_BUILD_ID ".json",
                       O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (out >= 0) {
            size_t done = 0;
            while (done < (size_t)n) {
                ssize_t wrote = write(out, text + done, (size_t)n - done);
                if (wrote < 0 && errno == EINTR) continue;
                if (wrote <= 0) break;
                done += (size_t)wrote;
            }
            fsync(out); close(out);
        }
        (void)callback(text, (size_t)n);
    }
    /* This finite title owns no display. Hand termination back to the shell. */
    mark("exit");
    int exit_rc = sceSystemServiceLoadExec("exit", NULL);
    return exit_rc < 0 ? 1 : 0;
}
