// SPDX-License-Identifier: MIT
// Payload: storage read benchmark driven by a job file, read-only.
//
// /data/strata/bench-job.txt, one case per line (whitespace separated):
//   NAME THREADS MODE BYTES SECONDS FILE[,FILE...]
// MODE: pread | direct (O_DIRECT) | aioN (Sony kernel AIO, N in flight per thread, priority 3)
//       | aiolowN (same, priority 1) | mmap (copy from a mapping)
// Thread t reads FILES[t % count] at random 4 KiB-aligned offsets.
// Results: /data/strata/bench-job.log (one JSON line per case, appended) and the
// usual STRATA_NATIVE_JSON block on stdout. Writes nothing else.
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
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" {
struct SceAioResult { int64_t ret; uint32_t state; };
struct SceAioRequest { int64_t offset; int64_t nbyte; void* buf; SceAioResult* result; int32_t fd; };
int sceKernelAioSubmitReadCommandsMultiple(SceAioRequest req[], int32_t n, int32_t prio, int32_t ids[]);
int sceKernelAioWaitRequests(int32_t ids[], int32_t n, int32_t states[], uint32_t mode, uint32_t* usec);
int sceKernelAioDeleteRequests(int32_t ids[], int32_t n, int32_t rets[]);
}

namespace {
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Case { std::string name, mode; int threads = 1; size_t bytes = 0; double seconds = 3; std::vector<std::string> files; };
struct Out { uint64_t bytes = 0, reads = 0; double seconds = 0; int error = 0; std::vector<double> lat; };

uint64_t pick(std::mt19937_64& rng, uint64_t size, uint64_t req) {
    if (size <= req + (1 << 20)) return 0;
    return (rng() % (size - req)) & ~uint64_t(4095);
}

void worker(const Case& c, int t, double deadline, Out& o) {
    const std::string& path = c.files[size_t(t) % c.files.size()];
    const bool direct = c.mode == "direct";
    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (direct) flags |= O_DIRECT;
#endif
    const int fd = open(path.c_str(), flags);
    if (fd < 0) { o.error = errno; return; }
    struct stat st{};
    fstat(fd, &st);
    const uint64_t size = uint64_t(st.st_size);
    std::mt19937_64 rng(1234567 + 7919 * t);
    if (c.mode == "mmap") {
        void* map = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (map == MAP_FAILED) { o.error = errno; close(fd); return; }
        std::vector<char> dst(c.bytes);
        while (now_s() < deadline) {
            const uint64_t off = pick(rng, size, c.bytes);
            const double a = now_s();
            std::memcpy(dst.data(), static_cast<char*>(map) + off, c.bytes);
            o.lat.push_back(now_s() - a);
            o.bytes += c.bytes; ++o.reads;
        }
        munmap(map, size);
        close(fd);
        return;
    }
    if (c.mode.rfind("aio", 0) == 0) {
        const bool low = c.mode.rfind("aiolow", 0) == 0;
        const int depth = std::max(1, std::atoi(c.mode.c_str() + (low ? 6 : 3)));
        std::vector<char*> bufs(depth);
        for (auto& b : bufs) { void* p = nullptr; if (posix_memalign(&p, 4096, c.bytes)) { o.error = ENOMEM; close(fd); return; } b = static_cast<char*>(p); }
        std::vector<SceAioRequest> rq(depth); std::vector<SceAioResult> rs(depth);
        std::vector<int32_t> ids(depth), states(depth), rets(depth);
        while (now_s() < deadline && !o.error) {
            for (int i = 0; i < depth; ++i) {
                rs[i] = {0, 0};
                rq[i] = {int64_t(pick(rng, size, c.bytes)), int64_t(c.bytes), bufs[i], &rs[i], fd};
            }
            const double a = now_s();
            int rc = sceKernelAioSubmitReadCommandsMultiple(rq.data(), depth, low ? 1 : 3, ids.data());
            if (rc != 0) { o.error = rc; break; }
            uint32_t usec = 0;
            rc = sceKernelAioWaitRequests(ids.data(), depth, states.data(), 1, &usec);
            if (rc != 0) { o.error = rc; break; }
            o.lat.push_back(now_s() - a);
            for (int i = 0; i < depth; ++i) {
                if (rs[i].ret != int64_t(c.bytes)) o.error = int(rs[i].ret < 0 ? rs[i].ret : -999);
                else { o.bytes += c.bytes; ++o.reads; }
            }
            sceKernelAioDeleteRequests(ids.data(), depth, rets.data());
        }
        for (auto b : bufs) free(b);
        close(fd);
        return;
    }
    void* p = nullptr;
    if (posix_memalign(&p, 4096, c.bytes)) { o.error = ENOMEM; close(fd); return; }
    char* buf = static_cast<char*>(p);
    while (now_s() < deadline) {
        const uint64_t off = pick(rng, size, c.bytes);
        const double a = now_s();
        size_t got = 0;
        while (got < c.bytes) {
            const ssize_t n = pread(fd, buf + got, c.bytes - got, off_t(off + got));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { o.error = n < 0 ? errno : EIO; break; }
            got += size_t(n);
        }
        if (o.error) break;
        o.lat.push_back(now_s() - a);
        o.bytes += got; ++o.reads;
    }
    free(p);
    close(fd);
}

double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(q * double(v.size())))];
}
}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    FILE* job = std::fopen("/data/strata/bench-job.txt", "r");
    FILE* log = std::fopen("/data/strata/bench-job.log", "a");
    if (!job) {
        std::printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-bench-job-v1\",\"status\":\"error\",\"error\":\"no job file\"}\nSTRATA_NATIVE_JSON_END\n");
        return 1;
    }
    std::string all;
    char line[4096];
    bool first = true;
    while (std::fgets(line, sizeof line, job)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        std::istringstream in(line);
        Case c; std::string files;
        if (!(in >> c.name >> c.threads >> c.mode >> c.bytes >> c.seconds >> files)) continue;
        std::stringstream fs(files); std::string f;
        while (std::getline(fs, f, ',')) if (!f.empty()) c.files.push_back(f);
        if (c.files.empty() || c.threads < 1 || c.threads > 64 || !c.bytes) continue;
        std::vector<Out> outs(size_t(c.threads));
        std::vector<std::thread> pool;
        const double t0 = now_s(), deadline = t0 + c.seconds;
        for (int t = 0; t < c.threads; ++t) pool.emplace_back(worker, std::cref(c), t, deadline, std::ref(outs[size_t(t)]));
        for (auto& th : pool) th.join();
        const double secs = now_s() - t0;
        uint64_t bytes = 0, reads = 0; int err = 0; std::vector<double> lat;
        for (auto& o : outs) { bytes += o.bytes; reads += o.reads; if (o.error) err = o.error; lat.insert(lat.end(), o.lat.begin(), o.lat.end()); }
        char text[640];
        std::snprintf(text, sizeof text,
                      "{\"name\":\"%s\",\"threads\":%d,\"mode\":\"%s\",\"request_bytes\":%zu,\"files\":%zu,\"seconds\":%.2f,"
                      "\"reads\":%llu,\"GBps\":%.3f,\"p50_ms\":%.2f,\"p95_ms\":%.2f,\"max_ms\":%.2f,\"error\":%d}",
                      c.name.c_str(), c.threads, c.mode.c_str(), c.bytes, c.files.size(), secs,
                      (unsigned long long) reads, double(bytes) / secs / 1e9, 1000 * pct(lat, 0.5), 1000 * pct(lat, 0.95),
                      1000 * pct(lat, 1.0), err);
        if (log) { std::fprintf(log, "%s\n", text); std::fflush(log); }
        all += (first ? "" : ",") + std::string(text);
        first = false;
    }
    std::fclose(job);
    if (log) std::fclose(log);
    std::printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-bench-job-v1\",\"status\":\"ok\",\"cases\":[%s]}\nSTRATA_NATIVE_JSON_END\n", all.c_str());
    return 0;
}
