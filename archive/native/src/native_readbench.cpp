// SPDX-License-Identifier: MIT
// Native storage read benchmark. Opens the installed model shards read-only and
// times random preads at several sizes and thread counts. Writes nothing.
// Result: one JSON object between STRATA_NATIVE_JSON_BEGIN/END.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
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

#ifndef STRATA_READBENCH_DIR_UNUSED
#endif
#ifndef STRATA_READBENCH_DIR
#define STRATA_READBENCH_DIR "/data/strata/models/qwen38-iq2-xs"
#endif

namespace {
const char* kShards[] = {
    STRATA_READBENCH_DIR "/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    STRATA_READBENCH_DIR "/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf",
};

struct Case { size_t bytes; unsigned threads; unsigned parts; bool direct; uint64_t budget; };

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Result { double seconds = 0, gbps = 0, p50_ms = 0, p95_ms = 0, max_ms = 0; uint64_t reads = 0, bytes = 0; int error = 0; };

Result run(const Case& c, const std::vector<uint64_t>& sizes, uint64_t seed) {
    Result r;
    std::vector<int> fds;
    for (const char* path : kShards) {
        int flags = O_RDONLY;
#ifdef O_DIRECT
        if (c.direct) flags |= O_DIRECT;
#endif
        int fd = open(path, flags);
        if (fd < 0) { r.error = errno; for (int f : fds) close(f); return r; }
        fds.push_back(fd);
    }
    const uint64_t per_read = uint64_t(c.bytes);
    const uint64_t total_reads = std::max<uint64_t>(c.threads, c.budget / per_read);
    std::atomic<uint64_t> next{0}, done_bytes{0};
    std::atomic<int> failed{0};
    std::vector<std::vector<double>> lat(c.threads);
    const double t0 = now_s();
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < c.threads; ++t) pool.emplace_back([&, t] {
        std::mt19937_64 rng(seed * 1000003 + t);
        const size_t part = (c.bytes / c.parts + 4095) & ~size_t(4095);
        void* raw = nullptr;
        if (posix_memalign(&raw, 4096, part) != 0) { failed = ENOMEM; return; }
        auto* buf = static_cast<char*>(raw);
        for (;;) {
            const uint64_t i = next.fetch_add(1);
            if (i >= total_reads) break;
            const size_t s = size_t(rng() % fds.size());
            const uint64_t lo = 64ull << 20;            // skip the header region
            const uint64_t hi = sizes[s] - (8ull << 20);
            const double a = now_s();
            for (unsigned p = 0; p < c.parts; ++p) {
                const uint64_t off = (lo + rng() % (hi - lo)) & ~uint64_t(4095);
                size_t got = 0;
                while (got < part) {
                    ssize_t n = pread(fds[s], buf + got, part - got, off_t(off + got));
                    if (n < 0 && errno == EINTR) continue;
                    if (n <= 0) { failed = n < 0 ? errno : EIO; break; }
                    got += size_t(n);
                }
                done_bytes += got;
            }
            lat[t].push_back((now_s() - a) * 1000.0);
        }
        free(raw);
    });
    for (auto& th : pool) th.join();
    r.seconds = now_s() - t0;
    for (int f : fds) close(f);
    r.error = failed.load();
    std::vector<double> all;
    for (auto& v : lat) all.insert(all.end(), v.begin(), v.end());
    std::sort(all.begin(), all.end());
    r.reads = all.size();
    r.bytes = done_bytes.load();
    r.gbps = r.seconds > 0 ? double(r.bytes) / r.seconds / 1e9 : 0;
    if (!all.empty()) {
        r.p50_ms = all[all.size() / 2];
        r.p95_ms = all[std::min(all.size() - 1, all.size() * 95 / 100)];
        r.max_ms = all.back();
    }
    return r;
}
}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<uint64_t> sizes;
    std::string out = "{\"schema\":\"strata-native-readbench-v1\",\"shards\":[";
    for (size_t i = 0; i < 2; ++i) {
        struct stat st{};
        if (stat(kShards[i], &st) != 0) {
            std::printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-readbench-v1\",\"status\":\"error\","
                        "\"error\":\"stat %s: %s\"}\nSTRATA_NATIVE_JSON_END\n", kShards[i], std::strerror(errno));
            return 0;
        }
        sizes.push_back(uint64_t(st.st_size));
        out += (i ? "," : "") + std::to_string(st.st_size);
    }
    out += "],\"cases\":[";
    const uint64_t G = 1ull << 30;
    // bytes, threads, parts per request (an expert is 3 role reads), O_DIRECT, bytes to read
    const Case cases[] = {
        {524288, 1, 1, false, G / 2}, {1441792, 1, 1, false, G}, {4194304, 1, 1, false, G},
        {16777216, 1, 1, false, 2 * G}, {67108864, 1, 1, false, 2 * G},
        {1441792, 2, 1, false, G}, {4194304, 2, 1, false, G}, {16777216, 2, 1, false, 2 * G},
        {1441792, 1, 1, true, G}, {4194304, 1, 1, true, G}, {16777216, 1, 1, true, 2 * G},
        {1441792, 2, 1, true, G},
    };    bool first = true;
    uint64_t seed = 1;
    for (const auto& c : cases) {
        const Result r = run(c, sizes, seed++);
        char line[512];
        std::snprintf(line, sizeof line,
                      "%s{\"request_bytes\":%zu,\"threads\":%u,\"parts\":%u,\"direct\":%s,\"reads\":%llu,"
                      "\"bytes\":%llu,\"seconds\":%.3f,\"GBps\":%.3f,\"p50_ms\":%.2f,\"p95_ms\":%.2f,"
                      "\"max_ms\":%.2f,\"error\":%d}",
                      first ? "" : ",", c.bytes, c.threads, c.parts, c.direct ? "true" : "false",
                      (unsigned long long) r.reads, (unsigned long long) r.bytes, r.seconds, r.gbps, r.p50_ms,
                      r.p95_ms, r.max_ms, r.error);
        out += line;
        first = false;
        std::fprintf(stderr, "%s\n", line);
    }
    out += "],\"status\":\"ok\"}";
    std::printf("STRATA_NATIVE_JSON_BEGIN\n%s\nSTRATA_NATIVE_JSON_END\n", out.c_str());
    return 0;
}
