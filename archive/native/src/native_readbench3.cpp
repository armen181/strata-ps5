// SPDX-License-Identifier: MIT
// Native storage read benchmark, round 3: queue-depth reads through the kernel
// AIO interfaces, and one reader per device at the same time. Read-only.
#include <aio.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" {
// Sony kernel AIO (layout as used by PS4/PS5 titles).
struct SceAioResult { int64_t ret; uint32_t state; };
struct SceAioRequest { int64_t offset; int64_t nbyte; void* buf; SceAioResult* result; int32_t fd; };
int sceKernelAioSubmitReadCommandsMultiple(SceAioRequest req[], int32_t n, int32_t prio, int32_t ids[]);
int sceKernelAioWaitRequests(int32_t ids[], int32_t n, int32_t states[], uint32_t mode, uint32_t* usec);
int sceKernelAioDeleteRequests(int32_t ids[], int32_t n, int32_t rets[]);
}

namespace {
const char* kData[] = {
    "/data/strata/models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    "/data/strata/models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf"};
const char* kM2[] = {
    "/mnt/ext1/strata-native/models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    "/mnt/ext1/strata-native/models/qwen38-iq2-xs/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf"};

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Files { int fd[2] = {-1, -1}; uint64_t size[2] = {0, 0}; };
Files open_files(const char* const* paths) {
    Files f;
    for (int i = 0; i < 2; ++i) {
        f.fd[i] = open(paths[i], O_RDONLY);
        struct stat st{};
        if (f.fd[i] >= 0 && fstat(f.fd[i], &st) == 0) f.size[i] = uint64_t(st.st_size);
    }
    return f;
}
void close_files(Files& f) { for (int fd : f.fd) if (fd >= 0) close(fd); }

struct Out { double gbps = 0, seconds = 0; uint64_t bytes = 0; int error = 0; };

uint64_t pick(std::mt19937_64& rng, uint64_t size, uint64_t req) {
    const uint64_t lo = 64ull << 20, hi = size - req - (8ull << 20);
    return (lo + rng() % (hi - lo)) & ~uint64_t(4095);
}

// Sony AIO: keep `depth` requests of `req` bytes in flight, in batches.
Out sce_aio(const char* const* paths, size_t req, int depth, uint64_t budget) {
    Out o; Files f = open_files(paths);
    if (f.fd[0] < 0 || f.fd[1] < 0) { o.error = errno; close_files(f); return o; }
    std::vector<char*> bufs(depth);
    for (auto& b : bufs) { void* p = nullptr; if (posix_memalign(&p, 4096, req)) { o.error = ENOMEM; return o; } b = (char*) p; }
    std::vector<SceAioRequest> rq(depth); std::vector<SceAioResult> rs(depth);
    std::vector<int32_t> ids(depth), states(depth), rets(depth);
    std::mt19937_64 rng(7);
    const double t0 = now_s();
    while (o.bytes < budget) {
        for (int i = 0; i < depth; ++i) {
            const int s = int(rng() & 1);
            rs[i] = {0, 0};
            rq[i] = {int64_t(pick(rng, f.size[s], req)), int64_t(req), bufs[i], &rs[i], f.fd[s]};
        }
        int rc = sceKernelAioSubmitReadCommandsMultiple(rq.data(), depth, 2, ids.data());
        if (rc != 0) { o.error = rc; break; }
        uint32_t usec = 0;   // 0 = wait forever
        rc = sceKernelAioWaitRequests(ids.data(), depth, states.data(), 1 /* all */, &usec);
        if (rc != 0) { o.error = rc; break; }
        for (int i = 0; i < depth; ++i) {
            if (rs[i].ret != int64_t(req)) { o.error = int(rs[i].ret < 0 ? rs[i].ret : -999); }
            else o.bytes += req;
        }
        sceKernelAioDeleteRequests(ids.data(), depth, rets.data());
        if (o.error) break;
    }
    o.seconds = now_s() - t0;
    o.gbps = o.seconds > 0 ? double(o.bytes) / o.seconds / 1e9 : 0;
    for (auto b : bufs) free(b);
    close_files(f);
    return o;
}

// POSIX AIO with `depth` requests in flight.
Out posix_aio(const char* const* paths, size_t req, int depth, uint64_t budget) {
    Out o; Files f = open_files(paths);
    if (f.fd[0] < 0 || f.fd[1] < 0) { o.error = errno; close_files(f); return o; }
    std::vector<char*> bufs(depth);
    for (auto& b : bufs) { void* p = nullptr; if (posix_memalign(&p, 4096, req)) { o.error = ENOMEM; return o; } b = (char*) p; }
    std::vector<struct aiocb> cb(depth);
    std::vector<const struct aiocb*> list(depth);
    std::mt19937_64 rng(11);
    const double t0 = now_s();
    while (o.bytes < budget && !o.error) {
        for (int i = 0; i < depth; ++i) {
            const int s = int(rng() & 1);
            std::memset(&cb[i], 0, sizeof cb[i]);
            cb[i].aio_fildes = f.fd[s]; cb[i].aio_buf = bufs[i]; cb[i].aio_nbytes = req;
            cb[i].aio_offset = off_t(pick(rng, f.size[s], req));
            if (aio_read(&cb[i]) != 0) { o.error = errno; depth = i; break; }
            list[i] = &cb[i];
        }
        for (int i = 0; i < depth; ++i) {
            while (aio_error(&cb[i]) == EINPROGRESS) aio_suspend(&list[i], 1, nullptr);
            ssize_t n = aio_return(&cb[i]);
            if (n != ssize_t(req)) o.error = n < 0 ? errno : -998; else o.bytes += req;
        }
    }
    o.seconds = now_s() - t0;
    o.gbps = o.seconds > 0 ? double(o.bytes) / o.seconds / 1e9 : 0;
    for (auto b : bufs) free(b);
    close_files(f);
    return o;
}

// Blocking pread, one thread per path set, all running together.
Out preads(std::vector<const char* const*> sets, size_t req, uint64_t budget_each) {
    Out o; std::atomic<uint64_t> bytes{0}; std::atomic<int> err{0};
    std::vector<std::thread> th;
    const double t0 = now_s();
    for (size_t k = 0; k < sets.size(); ++k) th.emplace_back([&, k] {
        Files f = open_files(sets[k]);
        if (f.fd[0] < 0 || f.fd[1] < 0) { err = errno; close_files(f); return; }
        void* p = nullptr; if (posix_memalign(&p, 4096, req)) { err = ENOMEM; return; }
        std::mt19937_64 rng(100 + k); uint64_t mine = 0;
        while (mine < budget_each) {
            const int s = int(rng() & 1); const uint64_t off = pick(rng, f.size[s], req);
            size_t got = 0;
            while (got < req) {
                ssize_t n = pread(f.fd[s], (char*) p + got, req - got, off_t(off + got));
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) { err = n < 0 ? errno : EIO; break; }
                got += size_t(n);
            }
            if (err) break;
            mine += got;
        }
        bytes += mine; free(p); close_files(f);
    });
    for (auto& t : th) t.join();
    o.seconds = now_s() - t0; o.bytes = bytes; o.error = err;
    o.gbps = o.seconds > 0 ? double(o.bytes) / o.seconds / 1e9 : 0;
    return o;
}
}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const uint64_t G = 1ull << 30;
    std::string out = "{\"schema\":\"strata-native-readbench-v3\",\"cases\":[";
    bool first = true;
    auto emit = [&](const char* mode, const char* dev, size_t req, int depth, const Out& o) {
        char line[384];
        std::snprintf(line, sizeof line,
                      "%s{\"mode\":\"%s\",\"device\":\"%s\",\"request_bytes\":%zu,\"depth\":%d,\"bytes\":%llu,"
                      "\"seconds\":%.3f,\"GBps\":%.3f,\"error\":%d}",
                      first ? "" : ",", mode, dev, req, depth, (unsigned long long) o.bytes, o.seconds, o.gbps, o.error);
        out += line; first = false; std::fprintf(stderr, "%s\n", line);
    };
    const size_t E = 1441792, M4 = 4194304, M16 = 16777216;
    for (int d : {1, 4, 16, 32}) emit("sce_aio", "data", E, d, sce_aio(kData, E, d, G));
    for (int d : {4, 16}) emit("sce_aio", "data", M4, d, sce_aio(kData, M4, d, G));
    for (int d : {4, 16}) emit("sce_aio", "m2", E, d, sce_aio(kM2, E, d, G));
    for (int d : {1, 8, 32}) emit("posix_aio", "data", E, d, posix_aio(kData, E, d, G));
    emit("pread_dual", "data+m2", M4, 2, preads({kData, kM2}, M4, G));
    emit("pread_dual", "data+m2", M16, 2, preads({kData, kM2}, M16, G));
    emit("pread_dual", "data+m2", E, 2, preads({kData, kM2}, E, G / 2));
    out += "],\"status\":\"ok\"}";
    std::printf("STRATA_NATIVE_JSON_BEGIN\n%s\nSTRATA_NATIVE_JSON_END\n", out.c_str());
    return 0;
}
