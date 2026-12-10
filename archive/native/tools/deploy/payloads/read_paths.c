// SPDX-License-Identifier: MIT
// Read-path investigation (READ-ONLY). Finds the fastest way to read the model
// bytes on the console: raw block devices, several opens of one file, big
// blocks, memory maps, and high-queue-depth async I/O. Writes nothing, changes
// no device state, issues no ioctl. A watchdog ends the process after 40 s so a
// device that blocks on open/read cannot hang it.
//
// Run through elfldr (port 9021), which is more privileged than the sandboxed
// title, so a raw device that the title cannot open may open here.
#include <aio.h>
#include <initializer_list>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

extern "C" {
struct SceAioResult { int64_t ret; uint32_t state; };
struct SceAioRequest { int64_t offset; int64_t nbyte; void* buf; SceAioResult* result; int32_t fd; };
int sceKernelAioSubmitReadCommandsMultiple(SceAioRequest req[], int32_t n, int32_t prio, int32_t ids[]);
int sceKernelAioWaitRequests(int32_t ids[], int32_t n, int32_t states[], uint32_t mode, uint32_t* usec);
int sceKernelAioDeleteRequests(int32_t ids[], int32_t n, int32_t rets[]);
}

static char out[16384];
static size_t used;
static void add(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void add(const char* fmt, ...) {
    va_list ap; va_start(ap, fmt);
    int n = vsnprintf(out + used, sizeof out - used, fmt, ap);
    va_end(ap);
    if (n > 0 && used + (size_t) n < sizeof out) used += (size_t) n;
}
static void finish(const char* status) {
    printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-readpaths-v1\",\"status\":\"%s\",\"cases\":[%s]}\n"
           "STRATA_NATIVE_JSON_END\n", status, out);
    fflush(stdout);
}
static void* watchdog(void*) { sleep(75); add("%s{\"name\":\"watchdog\",\"note\":\"40s\"}", used ? "," : ""); finish("timeout"); _exit(3); return 0; }
static double now_s() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static int first = 1;
static void emit(const char* name, const char* dev, double gbps, double secs, uint64_t bytes, int err, const char* note) {
    add("%s{\"name\":\"%s\",\"target\":\"%s\",\"GBps\":%.3f,\"seconds\":%.2f,\"bytes\":%llu,\"errno\":%d,\"note\":\"%s\"}",
        first ? "" : ",", name, dev, gbps, secs, (unsigned long long) bytes, err, note);
    first = 0;
}

// ---- raw device probe: open read-only, read `budget` bytes sequentially from
// an offset well past any header, in `block`-sized reads. Reports errno on fail.
static void raw_device(const char* path, size_t block, uint64_t budget) {
    errno = 0;
    const int fd = open(path, O_RDONLY);
    if (fd < 0) { emit("raw", path, 0, 0, 0, errno, "open failed"); return; }
    void* buf = nullptr;
    if (posix_memalign(&buf, 4096, block)) { close(fd); emit("raw", path, 0, 0, 0, ENOMEM, "no mem"); return; }
    const uint64_t start = 8ull << 30;   // 8 GiB in, past any partition header
    uint64_t total = 0; int err = 0;
    const double t0 = now_s();
    while (total < budget) {
        const ssize_t n = pread(fd, buf, block, off_t(start + total));
        if (n < 0) { err = errno; break; }
        if (n == 0) { err = -1; break; }   // short/EOF
        total += uint64_t(n);
        if (now_s() - t0 > 8) break;        // keep each case bounded
    }
    const double secs = now_s() - t0;
    free(buf); close(fd);
    emit("raw", path, secs > 0 ? total / secs / 1e9 : 0, secs, total, err, err ? "read error/eof" : "ok");
}

// ---- file read: `threads` readers, each with its OWN open() of `path`, random
// 4 KiB-aligned reads of `block`. Separate opens test whether the per-file
// serialization is per-open (then this helps) or per-vnode (then it does not).
struct FileArg { const char* path; size_t block; uint64_t budget; uint64_t size; int sep; uint64_t bytes; int err; int shared_fd; };
static void* file_worker(void* a) {
    FileArg* f = (FileArg*) a;
    const int fd = f->sep ? open(f->path, O_RDONLY) : f->shared_fd;
    if (fd < 0) { f->err = errno; return 0; }
    void* buf = nullptr;
    if (posix_memalign(&buf, 4096, f->block)) { if (f->sep) close(fd); f->err = ENOMEM; return 0; }
    unsigned long long seed = (unsigned long long) (uintptr_t) a | 1;
    uint64_t mine = 0;
    const double t0 = now_s();
    while (mine < f->budget && now_s() - t0 < 3) {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        const uint64_t off = f->size > f->block ? (seed % (f->size - f->block)) & ~4095ull : 0;
        size_t got = 0;
        while (got < f->block) {
            const ssize_t n = pread(fd, (char*) buf + got, f->block - got, off_t(off + got));
            if (n <= 0) { f->err = n < 0 ? errno : -1; break; }
            got += size_t(n);
        }
        if (f->err) break;
        mine += got;
    }
    __atomic_fetch_add(&f->bytes, mine, __ATOMIC_RELAXED);
    free(buf);
    if (f->sep) close(fd);
    return 0;
}
static void file_case(const char* name, const char* path, int threads, size_t block, int sep) {
    struct stat st{};
    if (stat(path, &st) != 0) { emit(name, path, 0, 0, 0, errno, "stat failed"); return; }
    FileArg shared{path, block, (2ull << 30) / threads, uint64_t(st.st_size), sep, 0, 0, -1};
    if (!sep) { shared.shared_fd = open(path, O_RDONLY); if (shared.shared_fd < 0) { emit(name, path, 0, 0, 0, errno, "open failed"); return; } }
    FileArg args[16];
    pthread_t th[16];
    if (threads > 16) threads = 16;
    const double t0 = now_s();
    for (int i = 0; i < threads; ++i) { args[i] = shared; pthread_create(&th[i], 0, file_worker, &args[i]); }
    uint64_t total = 0; int err = 0;
    for (int i = 0; i < threads; ++i) { pthread_join(th[i], 0); total += args[i].bytes; if (args[i].err) err = args[i].err; }
    const double secs = now_s() - t0;
    if (!sep && shared.shared_fd >= 0) close(shared.shared_fd);
    char note[64]; snprintf(note, sizeof note, "%s open, %zuMiB block", sep ? "separate" : "shared", block >> 20);
    emit(name, path, secs > 0 ? total / secs / 1e9 : 0, secs, total, err, note);
}

// ---- mmap the whole file, advise sequential, copy it (the page cache does the
// read-ahead). One pass over `budget` bytes.
static void mmap_case(const char* path, uint64_t budget) {
    struct stat st{};
    const int fd = open(path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st) != 0) { emit("mmap", path, 0, 0, 0, errno, "open failed"); if (fd >= 0) close(fd); return; }
    const uint64_t len = uint64_t(st.st_size) < budget ? uint64_t(st.st_size) : budget;
    void* map = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) { emit("mmap", path, 0, 0, 0, errno, "mmap failed"); close(fd); return; }
    madvise(map, len, MADV_SEQUENTIAL);
    madvise(map, len, MADV_WILLNEED);
    volatile uint64_t sink = 0;
    const double t0 = now_s();
    for (uint64_t i = 0; i < len; i += 4096) { sink += ((const uint64_t*) map)[i / 8]; if ((i & 0xfffff) == 0 && now_s() - t0 > 8) break; }
    const double secs = now_s() - t0;
    (void) sink;
    munmap(map, len); close(fd);
    emit("mmap", path, secs > 0 ? len / secs / 1e9 : 0, secs, len, 0, "MADV_SEQUENTIAL+WILLNEED");
}

// ---- Sony kernel AIO, `depth` in flight, priority `prio`, one file.
static void sce_aio(const char* path, size_t block, int depth, int prio, uint64_t budget) {
    struct stat st{};
    const int fd = open(path, O_RDONLY);
    if (fd < 0 || fstat(fd, &st) != 0) { emit("sce_aio", path, 0, 0, 0, errno, "open failed"); if (fd >= 0) close(fd); return; }
    const uint64_t size = uint64_t(st.st_size);
    char** bufs = (char**) calloc(depth, sizeof(char*));
    for (int i = 0; i < depth; ++i) { void* p = nullptr; if (posix_memalign(&p, 4096, block)) { emit("sce_aio", path, 0, 0, 0, ENOMEM, "no mem"); return; } bufs[i] = (char*) p; }
    SceAioRequest* rq = (SceAioRequest*) calloc(depth, sizeof *rq);
    SceAioResult* rs = (SceAioResult*) calloc(depth, sizeof *rs);
    int32_t* ids = (int32_t*) calloc(depth, 4); int32_t* states = (int32_t*) calloc(depth, 4); int32_t* rets = (int32_t*) calloc(depth, 4);
    unsigned long long seed = 99991; uint64_t total = 0; int err = 0;
    const double t0 = now_s();
    while (total < budget && now_s() - t0 < 3) {
        for (int i = 0; i < depth; ++i) {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            const uint64_t off = size > block ? (seed % (size - block)) & ~4095ull : 0;
            rs[i].ret = 0; rs[i].state = 0;
            rq[i] = {int64_t(off), int64_t(block), bufs[i], &rs[i], fd};
        }
        if (sceKernelAioSubmitReadCommandsMultiple(rq, depth, prio, ids) != 0) { err = errno ? errno : -2; break; }
        uint32_t usec = 0;
        if (sceKernelAioWaitRequests(ids, depth, states, 1, &usec) != 0) { err = errno ? errno : -3; break; }
        for (int i = 0; i < depth; ++i) if (rs[i].ret == int64_t(block)) total += block;
        sceKernelAioDeleteRequests(ids, depth, rets);
    }
    const double secs = now_s() - t0;
    for (int i = 0; i < depth; ++i) free(bufs[i]);
    free(bufs); free(rq); free(rs); free(ids); free(states); free(rets); close(fd);
    char note[64]; snprintf(note, sizeof note, "depth %d prio %d %zuMiB", depth, prio, block >> 20);
    emit("sce_aio", path, secs > 0 ? total / secs / 1e9 : 0, secs, total, err, note);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    pthread_t wd; pthread_create(&wd, 0, watchdog, 0);
    const char* pack = "/mnt/ext1/strata-native/models/qwen38-iq3-s/experts.pack";

    // 1. Raw block devices are gated: /dev/ssd1.user and /dev/ssd1 return EACCES,
    //    and /dev/nvme1ns1 blocks (8 Nov and 13 Nov). Not retried here.

    // 2. One file, several opens vs one shared fd, to locate the per-file limit.
    // Single reader, block-size sweep: big blocks are the single-reader win.
    file_case("1t_4M", pack, 1, 4 << 20, 1);
    file_case("1t_16M", pack, 1, 16 << 20, 1);
    file_case("1t_64M", pack, 1, 64 << 20, 1);
    // Two readers on ONE file collapse (confirmed): skip, it is a per-file limit.
    // One big reader per file across all three copies = the real aggregate ceiling.
    const char* packd = "/data/strata/models/qwen38-iq3-s/experts.pack";
    const char* packb = "/mnt/ext1/strata-native/models/qwen38-iq3-s/experts-b.pack";
    file_case("internal_1t_16M", packd, 1, 16 << 20, 1);
    {
        struct stat sm{}, sd{}, sb{};
        stat(pack, &sm); stat(packd, &sd); stat(packb, &sb);
        const char* paths[3] = {pack, packb, packd};
        uint64_t sizes[3] = {uint64_t(sm.st_size), uint64_t(sb.st_size), uint64_t(sd.st_size)};
        FileArg a[3];
        pthread_t th[3];
        for (int i = 0; i < 3; ++i) { a[i] = FileArg{paths[i], 32u << 20, 2ull << 30, sizes[i], 1, 0, 0, -1}; }
        const double t0 = now_s();
        for (int i = 0; i < 3; ++i) pthread_create(&th[i], 0, file_worker, &a[i]);
        uint64_t total = 0;
        for (int i = 0; i < 3; ++i) { pthread_join(th[i], 0); total += a[i].bytes; }
        const double secs = now_s() - t0;
        emit("three_files_1t_each_32M", "m2.a+m2.b+internal", secs > 0 ? total / secs / 1e9 : 0, secs, total, 0, "1 big reader per file");
    }
    mmap_case(pack, 2ull << 30);
    sce_aio(pack, 2 << 20, 64, 1, 2ull << 30);
    sce_aio(pack, 8 << 20, 32, 1, 2ull << 30);
    finish("ok");
    return 0;
}
