// SPDX-License-Identifier: MIT
// Payload: probe the PS5 game I/O path (APR) for the model files. Read-only.
//
// Step 1  load libSceAmpr.sprx and look up the functions by name.
// Step 2  sceKernelAprResolveFilepathsToIds for the M.2 and internal packs.
// Step 3  (-DSTRATA_APR_READ) build one APR command buffer with one ReadFile of
//         2 MiB, submit it, wait, and compare the bytes with pread of the same
//         range. With -DSTRATA_APR_BENCH also time batches of reads.
// Interface (names, argument order, command buffer header) is taken from the
// public KytyPS5/KytyPlus emulators' notes on libSceAmpr; nothing is copied.
// A watchdog ends the process after 20 s so a blocked call cannot hang it.
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <ps5/kernel.h>

int sceKernelLoadStartModule(const char* path, size_t args, const void* argp, uint32_t flags, const void* opt, int* res);
int sceKernelDlsym(int handle, const char* symbol, void** addr);
int sceKernelAprResolveFilepathsToIds(const char* const* paths, uint32_t count, uint32_t* ids, uint32_t* error_index);
int sceKernelAprGetFileSize(uint32_t id, uint64_t* size);
int sceKernelAprSubmitCommandBufferAndGetResult(void* cb, uint64_t argument, void* result, uint32_t* id);
int sceKernelAprSubmitCommandBufferAndGetId(void* cb, uint64_t argument, uint32_t* id);
int sceKernelAprWaitCommandBuffer(uint32_t id);

typedef int (*ctor_fn)(void* cb, void* state0, void* state1);
typedef int (*dtor_fn)(void* cb);
typedef int (*setbuf_fn)(void* cb, void* buffer, uint32_t size);
typedef int (*reset_fn)(void* cb);
typedef int (*readfile_fn)(void* cb, void* state0, void* state1, uint32_t file_id, void* dst, uint64_t size, uint64_t offset);
typedef uint32_t (*numcmd_fn)(void* cb);

static char out[8192];
static size_t used;
static void add(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void add(const char* fmt, ...) {
    va_list ap; va_start(ap, fmt);
    int n = vsnprintf(out + used, sizeof out - used, fmt, ap);
    va_end(ap);
    if (n > 0 && used + (size_t) n < sizeof out) used += (size_t) n;
}
static void finish(const char* status) {
    printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-apr-probe-v1\",\"status\":\"%s\"%s}\nSTRATA_NATIVE_JSON_END\n",
           status, out);
    fflush(stdout);
}
static void* watchdog(void* arg) {
    (void) arg;
    sleep(20);
    add(",\"watchdog\":\"fired after 20 s\"");
    finish("timeout");
    _exit(3);
    return NULL;
}
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    pthread_t wd;
    pthread_create(&wd, NULL, watchdog, NULL);
    int mres = 0;
    const int h = sceKernelLoadStartModule("/system/common/lib/libSceAmpr.sprx", 0, NULL, 0, NULL, &mres);
    add(",\"module\":%d,\"module_res\":%d", h, mres);
    if (h < 0) { finish("error"); return 1; }
    const char* names[] = {"sceAmprAprCommandBufferConstructor", "sceAmprAprCommandBufferDestructor",
                           "sceAmprCommandBufferSetBuffer", "sceAmprCommandBufferReset",
                           "sceAmprAprCommandBufferReadFile", "sceAmprCommandBufferGetNumCommands"};
    void* fn[6] = {0};
    add(",\"symbols\":{");
    for (int i = 0; i < 6; ++i) {
        const int rc = sceKernelDlsym(h, names[i], &fn[i]);
        add("%s\"%s\":%d", i ? "," : "", names[i], rc);
    }
    add("}");
    // Same functions by Sony ID (NID) through the kernel's own table, and a known
    // libkernel name through sceKernelDlsym, to tell a name problem from a lookup one.
    {
        const char* nids[] = {"a8uLzYY--tM", "N-FSPA4S3nI", "mQ16-QdKv7k", "8aI7R7WaOlc"};
        add(",\"by_nid\":[");
        for (int i = 0; i < 4; ++i)
            add("%s\"%s:%s\"", i ? "," : "", nids[i], kernel_dynlib_resolve(getpid(), (uint32_t) h, nids[i]) ? "found" : "missing");
        add("]");
        void* k = 0;
        add(",\"libkernel_dlsym\":%d", sceKernelDlsym(0x2001, "sceKernelAprSubmitCommandBuffer", &k));
    }
    const char* paths[] = {"/mnt/ext1/strata-native/models/qwen38-iq3-s/experts.pack",
                           "/data/strata/models/qwen38-iq3-s/experts.pack"};
    uint32_t ids[2] = {0, 0}, bad = 0;
    int rc = sceKernelAprResolveFilepathsToIds(paths, 2, ids, &bad);
    add(",\"resolve_rc\":%d,\"resolve_errno\":%d,\"error_index\":%u,\"ids\":[%u,%u]", rc, errno, bad, ids[0], ids[1]);
    if (rc != 0) {
        // Try one path at a time, so a device the APR path cannot see does not hide the other.
        for (int i = 0; i < 2; ++i) {
            uint32_t one = 0, e = 0;
            const int r = sceKernelAprResolveFilepathsToIds(&paths[i], 1, &one, &e);
            add(",\"resolve_%d\":{\"rc\":%d,\"errno\":%d,\"id\":%u}", i, r, errno, one);
            if (r == 0) ids[i] = one;
        }
    }
#ifdef STRATA_APR_FD0
    // Hypothesis: libkernel's APR calls ioctl() a device it keeps at fd 0 in game
    // processes. Put each candidate device at fd 0 and retry one path lookup.
    {
        const char* devs[] = {"/dev/a53io", "/dev/a53mm", "/dev/a53mmsys"};
        add(",\"fd0\":[");
        for (int i = 0; i < 3; ++i) {
            errno = 0;
            const int fd = open(devs[i], O_RDWR);
            const int open_errno = errno;
            int rc = -2, err = 0; uint32_t id = 0, e = 0;
            if (fd >= 0) {
                dup2(fd, 0);
                errno = 0;
                rc = sceKernelAprResolveFilepathsToIds(&paths[0], 1, &id, &e);
                err = errno;
                if (fd != 0) close(fd);
                if (rc == 0) ids[0] = id;
            }
            add("%s{\"dev\":\"%s\",\"fd\":%d,\"open_errno\":%d,\"rc\":%d,\"errno\":%d,\"id\":%u}",
                i ? "," : "", devs[i], fd, open_errno, rc, err, id);
            if (rc == 0) break;
        }
        add("]");
    }
#endif
    for (int i = 0; i < 2; ++i) {
        uint64_t size = 0;
        const int r = ids[i] ? sceKernelAprGetFileSize(ids[i], &size) : -1;
        add(",\"size_%d\":{\"rc\":%d,\"bytes\":%llu}", i, r, (unsigned long long) size);
    }
#ifdef STRATA_APR_READ
    for (int i = 0; i < 6; ++i) if (!fn[i]) { add(",\"read\":\"missing symbol\""); finish("error"); return 1; }
    uint8_t* cb = aligned_alloc(64, 256);
    uint32_t* cmd = aligned_alloc(4096, 65536);
    const uint64_t req = 2u << 20, offset = 1234ull << 20;
    uint8_t* dst = aligned_alloc(4096, req);
    uint8_t* ref = aligned_alloc(4096, req);
    memset(cb, 0, 256); memset(cmd, 0, 65536); memset(dst, 0xA5, req);
    for (int dev = 0; dev < 2; ++dev) {
        if (!ids[dev]) continue;
        add(",\"read_%d\":{", dev);
        int r = ((ctor_fn) fn[0])(cb, cb + 0x18, cb + 0x20);
        add("\"ctor\":%d", r);
        r = ((setbuf_fn) fn[2])(cb, cmd, 65536);
        add(",\"setbuf\":%d", r);
        r = ((readfile_fn) fn[4])(cb, cb + 0x18, cb + 0x20, ids[dev], dst, req, offset);
        add(",\"readfile\":%d,\"commands\":%u,\"header\":[%u,%u,%u,%u]", r, ((numcmd_fn) fn[5])(cb),
            ((uint32_t*) cb)[0], ((uint32_t*) cb)[1], ((uint32_t*) cb)[2], ((uint32_t*) cb)[3]);
        if (r == 0) {
            struct { int32_t result; uint32_t error_offset; } result = {-1, 0};
            uint32_t id = 0;
            const double t0 = now_s();
            const int s = sceKernelAprSubmitCommandBufferAndGetResult(cb, 0, &result, &id);
            const int w = s == 0 ? sceKernelAprWaitCommandBuffer(id) : -1;
            const double t1 = now_s();
            add(",\"submit\":%d,\"submit_errno\":%d,\"wait\":%d,\"id\":%u,\"result\":%d,\"error_offset\":%u,\"ms\":%.3f",
                s, errno, w, id, result.result, result.error_offset, 1000 * (t1 - t0));
            const int fd = open(paths[dev], O_RDONLY);
            ssize_t got = fd >= 0 ? pread(fd, ref, req, (off_t) offset) : -1;
            if (fd >= 0) close(fd);
            add(",\"pread\":%zd,\"same\":%s,\"first\":\"%02x%02x%02x%02x\"", got,
                got == (ssize_t) req && memcmp(ref, dst, req) == 0 ? "true" : "false", dst[0], dst[1], dst[2], dst[3]);
#ifdef STRATA_APR_BENCH
            // Batches of 8 reads of 2 MiB at random 4 KiB-aligned offsets, 2 s.
            if (s == 0 && w == 0 && result.result == 0) {
                uint8_t* big = aligned_alloc(4096, 8 * req);
                uint64_t bytes = 0; double b0 = now_s(); unsigned long long seed = 88172645463325252ull;
                int berr = 0;
                while (now_s() - b0 < 2.0 && !berr) {
                    ((reset_fn) fn[3])(cb);
                    for (int k = 0; k < 8; ++k) {
                        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                        const uint64_t off = (seed % (40ull << 30)) & ~4095ull;
                        if (((readfile_fn) fn[4])(cb, cb + 0x18, cb + 0x20, ids[dev], big + k * req, req, off)) berr = 1;
                    }
                    struct { int32_t result; uint32_t error_offset; } br = {-1, 0};
                    uint32_t bid = 0;
                    if (sceKernelAprSubmitCommandBufferAndGetResult(cb, 0, &br, &bid) || sceKernelAprWaitCommandBuffer(bid) || br.result) berr = 2;
                    else bytes += 8 * req;
                }
                const double secs = now_s() - b0;
                add(",\"bench_GBps\":%.3f,\"bench_error\":%d", bytes / secs / 1e9, berr);
                free(big);
            }
#endif
        }
        ((dtor_fn) fn[1])(cb);
        memset(cb, 0, 256); memset(dst, 0xA5, req);
        add("}");
    }
#endif
    finish("ok");
    return 0;
}
