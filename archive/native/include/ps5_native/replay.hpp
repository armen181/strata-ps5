// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <memory>
#include <string>
#include <vector>

namespace ps5_native {

constexpr std::uint64_t fnv_basis = 14695981039346656037ULL;
std::uint64_t fnv1a64(const void* data, std::size_t size, std::uint64_t seed = fnv_basis);
std::string hex64(std::uint64_t value);
std::string json_string(const std::string& value);

struct Request {
    std::uint64_t batch = 0;
    std::string key;
    std::uint64_t offset = 0;
    std::size_t bytes = 0;
    bool has_checksum = false;
    std::uint64_t checksum = 0;
};

struct Batch {
    std::uint64_t id = 0;
    std::size_t begin = 0;
    std::size_t end = 0;
};

struct Trace {
    std::vector<Request> requests;
    std::vector<Batch> batches;
    std::string origin = "unspecified";
    std::uint64_t text_checksum = fnv_basis;
};

// Strict, bounded text format; batches must be in increasing order.
Trace read_trace(std::istream& input, std::size_t max_requests = 1000000);

struct SourceInfo {
    std::string path;
    std::uint64_t size = 0;
    std::uint64_t device = 0;
    std::uint64_t inode = 0;
    bool direct_requested = false;
    std::size_t alignment = 4096;
};

// A native title can supply a different reader/allocator later. Implementations
// must fill the entire range or throw, and permit concurrent reads.
// One request of a batch: read exactly `size` bytes at `offset` into `buffer`.
struct ReadRequest {
    std::uint64_t offset = 0;
    std::size_t size = 0;
    void* buffer = nullptr;
};

class ReadSource {
public:
    virtual ~ReadSource() = default;
    virtual const SourceInfo& info() const = 0;
    virtual void read_exact(std::uint64_t offset, std::size_t size, void* buffer) = 0;
    // Read every request; all must complete or this throws. The default reads
    // them one after another. The native PS5 file source submits the whole
    // batch to the kernel AIO queue instead: on the console's filesystem one
    // blocking reader is the fastest pread pattern (two readers per device cut
    // throughput 3-5x), and kernel AIO with 16-32 requests in flight is faster
    // still (readbench receipts in results/perf-2026-11-10).
    virtual void read_batch(ReadRequest* requests, std::size_t count) {
        // Coalesce contiguous requests into one sequential read. On the console a
        // single big pread is far faster than many small ones (2 MiB 1.0 GB/s,
        // 64 MiB 1.76) and faster than kernel AIO, and two readers on one file
        // collapse, so one big sequential read per worker is the fastest pattern.
        // Experts of one layer sit back to back in the pack, so a prefill batch
        // becomes a few big reads; a decode batch of scattered experts stays one
        // read each. Destinations may be anywhere, so a coalesced run is read into
        // a per-thread scratch buffer and copied out.
        if (count <= 1) { if (count) read_exact(requests[0].offset, requests[0].size, requests[0].buffer); return; }
        std::vector<std::size_t> order(count);
        for (std::size_t i = 0; i < count; ++i) order[i] = i;
        std::sort(order.begin(), order.end(),
                  [&](std::size_t a, std::size_t b) { return requests[a].offset < requests[b].offset; });
        static thread_local std::vector<char> scratch;
        constexpr std::uint64_t kMaxRun = 64ull << 20;
        std::size_t i = 0;
        while (i < count) {
            const ReadRequest& head = requests[order[i]];
            std::uint64_t lo = head.offset, hi = head.offset + head.size;
            std::size_t j = i;
            while (j + 1 < count) {
                const ReadRequest& n = requests[order[j + 1]];
                if (n.offset > hi || (n.offset + n.size) - lo > kMaxRun) break;   // not contiguous, or run too big
                if (n.offset + n.size > hi) hi = n.offset + n.size;
                ++j;
            }
            if (j == i) {
                read_exact(lo, head.size, head.buffer);
            } else {
                const std::size_t run = static_cast<std::size_t>(hi - lo);
                if (scratch.size() < run) scratch.resize(run);
                read_exact(lo, run, scratch.data());
                for (std::size_t k = i; k <= j; ++k) {
                    const ReadRequest& r = requests[order[k]];
                    std::memcpy(r.buffer, scratch.data() + (r.offset - lo), r.size);
                }
            }
            i = j + 1;
        }
    }
    // "sequential" or "kernel-aio": what read_batch does, for receipts.
    virtual const char* batch_backend() const { return "sequential"; }
};

std::unique_ptr<ReadSource> open_read_only_file(const std::string& path,
                                             bool direct = false,
                                             std::size_t alignment = 4096);

enum class Placement { single0, single1, hash, balanced };
const char* placement_name(Placement placement);

struct Config {
    Placement placement = Placement::single0;
    std::array<unsigned, 2> workers{{2, 2}};
    std::array<double, 2> weights{{1.0, 1.0}};
    bool verify = false;
    std::size_t max_buffer_bytes = 256ULL << 20;
    std::string label = "host-check";
};

struct Latency {
    double p50_ms = 0;
    double p99_ms = 0;
};

struct SourceResult {
    std::uint64_t bytes = 0;
    std::uint64_t read_bytes = 0;
    std::uint64_t requests = 0;
    Latency read_latency;
    Latency ready_to_complete;
};

struct Report {
    Config config;
    std::string origin;
    std::uint64_t trace_checksum = 0;
    std::vector<SourceInfo> sources;
    std::array<SourceResult, 2> source_results{};
    std::size_t batches = 0;
    std::size_t requests = 0;
    std::size_t verified_requests = 0;
    std::uint64_t bytes = 0;
    std::uint64_t read_bytes = 0;
    std::size_t worker_buffer_bytes = 0;
    unsigned peak_read_calls = 0;
    unsigned peak_active_sources = 0;
    double wall_seconds = 0;
    double process_cpu_seconds = -1;
    Latency batch_latency;
    std::string json() const;
};

// Persistent per-source workers, bounded buffers, and a barrier between batches.
// Source files use identical logical offsets (replicas), not arbitrary shards.
// File opening, trace parsing and buffer allocation are outside the timed run.
Report replay(const Trace& trace, const std::vector<ReadSource*>& sources,
              const Config& config);

} // namespace ps5_native
