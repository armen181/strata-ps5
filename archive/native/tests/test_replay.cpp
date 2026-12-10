// SPDX-License-Identifier: MIT
#include "ps5_native/replay.hpp"

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void throws(const std::function<void()>& work, const char* fragment) {
    try { work(); }
    catch (const std::exception& error) {
        check(std::string(error.what()).find(fragment) != std::string::npos, "wrong error");
        return;
    }
    throw std::runtime_error("expected failure was not raised");
}

class MemorySource final : public ps5_native::ReadSource {
    ps5_native::SourceInfo info_;
public:
    std::function<void(std::uint64_t)> callback;
    explicit MemorySource(unsigned id) : info_{"memory-test", 16384, id + 1, 1, false, 4096} {}
    const ps5_native::SourceInfo& info() const override { return info_; }
    void read_exact(std::uint64_t offset, std::size_t size, void* buffer) override {
        if (callback) callback(offset);
        std::memset(buffer, 0x5a, size);
    }
};

ps5_native::Trace parse(const std::string& rows) {
    std::istringstream input("# origin=unit-test\nbatch key offset bytes fnv1a64\n" + rows);
    return ps5_native::read_trace(input);
}

// Bytes at absolute offset o are (o*2654435761) low byte, so a wrong offset in a
// coalesced read is caught. Counts how many pread-style reads reach the device.
class RampSource final : public ps5_native::ReadSource {
    ps5_native::SourceInfo info_;
public:
    std::size_t reads = 0, bytes = 0, largest = 0;
    explicit RampSource(std::uint64_t size) : info_{"ramp", size, 7, 1, false, 4096} {}
    const ps5_native::SourceInfo& info() const override { return info_; }
    static unsigned char at(std::uint64_t o) { return (unsigned char) ((o * 2654435761u) >> 13); }
    void read_exact(std::uint64_t offset, std::size_t size, void* buffer) override {
        if (offset + size > info_.size) throw std::runtime_error("ramp read out of range");
        ++reads; bytes += size; if (size > largest) largest = size;
        for (std::size_t i = 0; i < size; ++i) ((unsigned char*) buffer)[i] = at(offset + i);
    }
};

void coalescing_read_batch() {
    RampSource src(64u << 20);
    // Three contiguous blocks, a gap, two more contiguous, and one far away,
    // given out of order. One batch.
    struct B { std::uint64_t off; std::size_t size; };
    std::vector<B> blocks = {{0x200000, 0x100000}, {0x300000, 0x100000}, {0x100000, 0x100000},
                             {0x900000, 0x080000}, {0x980000, 0x080000}, {0x40000, 0x010000}};
    std::vector<std::vector<unsigned char>> bufs(blocks.size());
    std::vector<ps5_native::ReadRequest> reqs;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        bufs[i].assign(blocks[i].size, 0);
        reqs.push_back({blocks[i].off, blocks[i].size, bufs[i].data()});
    }
    src.read_batch(reqs.data(), reqs.size());
    // Every buffer holds exactly the source bytes for its own offset.
    for (std::size_t i = 0; i < blocks.size(); ++i)
        for (std::size_t k = 0; k < blocks[i].size; ++k)
            check(bufs[i][k] == RampSource::at(blocks[i].off + k), "coalesced batch delivered wrong bytes");
    // 0x100000..0x400000 is one run, 0x900000..0xa00000 another, 0x40000 alone: 3 device reads.
    check(src.reads == 3, "contiguous requests were not coalesced");
    check(src.largest == 0x300000, "coalesced run size wrong");
    // A single request is read straight through, no scratch copy.
    RampSource one(1u << 20);
    std::vector<unsigned char> b(0x1000, 0);
    ps5_native::ReadRequest r{0x400, 0x1000, b.data()};
    one.read_batch(&r, 1);
    check(one.reads == 1 && one.largest == 0x1000, "singleton batch not passed through");
    for (std::size_t k = 0; k < b.size(); ++k) check(b[k] == RampSource::at(0x400 + k), "singleton bytes wrong");
}

void parsing() {
    check(ps5_native::hex64(ps5_native::fnv1a64("hello", 5)) == "a430d84680aabd0b", "FNV known vector");
    const auto trace = parse("0 first 0 4096 -\n0 second 4096 4096 -\n9 third 8192 4096 -\n");
    check(trace.requests.size() == 3 && trace.batches.size() == 2, "batch parsing");
    check(trace.origin == "unit-test", "origin parsing");
    check(parse("0 last 0 1 -").requests.size() == 1, "final row without newline");
    throws([] { parse("1 a 0 4096 -\n0 b 0 4096 -\n"); }, "increase");
    throws([] { parse("0 a -1 4096 -\n"); }, "unsigned");
    throws([] { parse("0 a 18446744073709551616 4096 -\n"); }, "overflow");
    throws([] { parse("0 a 0 0 -\n"); }, "size");
    throws([] { parse("0 a 0 67108865 -\n"); }, "size");
    throws([] { parse("0 a 0 4096 123\n"); }, "checksum");
    throws([] { parse("0 a 0 4096 - extra\n"); }, "five columns");
    throws([] { parse(std::string(4097, 'a')); }, "4096");
    throws([] { std::istringstream in("not a header"); ps5_native::read_trace(in); }, "start with");
    throws([] {
        std::istringstream in("batch key offset bytes fnv1a64\n0 a 0 1 -\n0 b 0 1 -\n");
        ps5_native::read_trace(in, 1);
    }, "limit");
}

void parallel_and_barrier() {
    MemorySource first(0), second(1);
    std::mutex mutex;
    std::condition_variable ready;
    unsigned entered = 0, completed = 0;
    auto callback = [&](std::uint64_t offset) {
        std::unique_lock<std::mutex> lock(mutex);
        if (offset == 0) {
            ++entered;
            ready.notify_all();
            // Sequential source execution would time out here. No timing-based
            // performance assertion or scheduler-specific sleep is involved.
            check(ready.wait_for(lock, std::chrono::seconds(3), [&] { return entered == 2; }),
                  "sources did not run concurrently");
            ++completed;
        } else check(completed == 2, "next batch crossed the completion barrier");
    };
    first.callback = callback;
    second.callback = callback;
    std::string block(4096, char(0x5a));
    const auto hash = ps5_native::hex64(ps5_native::fnv1a64(block.data(), block.size()));
    const auto trace = parse("0 a 0 4096 " + hash + "\n0 b 0 4096 " + hash +
                             "\n1 c 4096 4096 " + hash + "\n1 d 4096 4096 " + hash + "\n");
    ps5_native::Config config;
    config.placement = ps5_native::Placement::balanced;
    config.workers = {{1, 1}};
    config.verify = true;
    const auto result = ps5_native::replay(trace, {&first, &second}, config);
    check(result.verified_requests == 4 && result.bytes == 16384, "verified accounting");
    check(result.source_results[0].requests == 2 && result.source_results[1].requests == 2, "source accounting");
    check(result.peak_active_sources == 2 && result.peak_read_calls == 2, "overlap accounting");
    check(result.worker_buffer_bytes == 8192, "bounded worker buffers");
}

void placement_and_failures() {
    MemorySource first(0), second(1);
    std::string rows;
    for (unsigned i = 0; i < 16; ++i) rows += "0 key" + std::to_string(i) + " 0 4096 -\n";
    const auto trace = parse(rows);
    ps5_native::Config config;
    config.placement = ps5_native::Placement::balanced;
    config.weights = {{3, 1}};
    config.workers = {{1, 1}};
    const auto weighted = ps5_native::replay(trace, {&first, &second}, config);
    check(weighted.source_results[0].requests == 12 && weighted.source_results[1].requests == 4,
          "weighted placement");
    config.placement = ps5_native::Placement::single1;
    const auto one = ps5_native::replay(trace, {&first, &second}, config);
    check(one.source_results[0].bytes == 0 && one.source_results[1].bytes == 65536, "single1 accounting");
    check(one.config.workers[0] == 0, "unused source workers");
    config.placement = ps5_native::Placement::hash;
    const auto repeated = parse("0 stable 0 4096 -\n1 stable 0 4096 -\n");
    const auto hashed = ps5_native::replay(repeated, {&first, &second}, config);
    check(hashed.source_results[0].requests == 2 || hashed.source_results[1].requests == 2, "stable hash placement");
    throws([&] { ps5_native::replay(trace, {&first}, config); }, "requires source1");
    config.placement = ps5_native::Placement::single0;
    config.max_buffer_bytes = 1;
    throws([&] { ps5_native::replay(trace, {&first}, config); }, "budget");
    config.max_buffer_bytes = 8192;
    throws([&] { ps5_native::replay(parse("0 a 16384 4096 -\n"), {&first}, config); }, "outside source");
    config.verify = true;
    throws([&] { ps5_native::replay(trace, {&first}, config); }, "checksum on every");
    throws([&] { ps5_native::replay(parse("0 a 0 4096 0000000000000000\n"), {&first}, config); }, "checksum mismatch");
    config.verify = false;
    first.callback = [](std::uint64_t) { throw std::runtime_error("injected read error"); };
    throws([&] { ps5_native::replay(trace, {&first}, config); }, "injected read error");
}
} // namespace

int main() {
    try {
        parsing();
        coalescing_read_batch();
        parallel_and_barrier();
        placement_and_failures();
        std::cout << "core checks passed: parser, concurrent sources, barriers, placement, verification, failures\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
