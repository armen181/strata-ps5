// SPDX-License-Identifier: MIT
// Bounded native CPU/I/O check. Creates only fresh fixtures under our own roots.
#include "ps5_native/replay.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace {
void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void app_root(const std::string& path) {
    if (mkdir(path.c_str(), 0755) != 0 && errno != EEXIST)
        throw std::runtime_error("mkdir " + path + ": " + std::strerror(errno));
    struct stat info{};
    require(lstat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode), "app root must be a real directory: " + path);
}

std::string fixture(const std::string& root, const std::vector<unsigned char>& data) {
    app_root(root);
    const auto directory = root + "/fixture-v1-" + std::to_string(getpid());
    require(mkdir(directory.c_str(), 0755) == 0, "fixture directory already exists or cannot be created: " + directory);
    const auto path = directory + "/source.bin";
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    require(fd >= 0, "cannot create fresh fixture: " + path);
    try {
        std::size_t done = 0;
        while (done < data.size()) {
            const auto n = write(fd, data.data() + done, data.size() - done);
            if (n < 0 && errno == EINTR) continue;
            require(n > 0, "fixture write failed: " + path);
            done += static_cast<std::size_t>(n);
        }
        require(fsync(fd) == 0, "fixture fsync failed: " + path);
    } catch (...) { close(fd); throw; }
    require(close(fd) == 0, "fixture close failed: " + path);
    return path;
}

std::string run() {
    constexpr std::size_t source_bytes = 4U << 20;
    constexpr std::size_t piece = 64U << 10;
    std::vector<unsigned char> data(source_bytes);
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<unsigned char>((i * 37 + i / 4096) & 255);
    const auto source0 = fixture("/data/strata-native", data);
    const auto source1 = fixture("/mnt/ext1/strata-native", data);
    std::ostringstream rows;
    rows << "# origin=native-small-fixture-correctness-only\nbatch key offset bytes fnv1a64\n";
    for (unsigned i = 0; i < 64; ++i) {
        const auto offset = std::size_t((i * 17) % 63) * piece + (i % 2);
        rows << i / 8 << " fixture:" << i << ' ' << offset << ' ' << piece << ' '
             << ps5_native::hex64(ps5_native::fnv1a64(data.data() + offset, piece)) << '\n';
    }
    std::istringstream input(rows.str());
    const auto trace = ps5_native::read_trace(input);
    std::ostringstream output;
    output << "{\"schema\":\"strata-native-runtime-v1\",\"status\":\"ok\","
           << "\"execution_context\":\"elf-loader-payload\",\"inference_run\":false,"
           << "\"purpose\":\"small-fixture-correctness; not sustained storage bandwidth\","
           << "\"source0\":" << ps5_native::json_string(source0)
           << ",\"source1\":" << ps5_native::json_string(source1)
           << ",\"fixture_bytes_per_file\":" << source_bytes << ",\"cases\":[";
    const ps5_native::Placement modes[] = {ps5_native::Placement::single0, ps5_native::Placement::single1,
                                         ps5_native::Placement::balanced, ps5_native::Placement::hash,
                                         ps5_native::Placement::balanced};
    for (unsigned i = 0; i < 5; ++i) {
        const bool direct = i == 4;
        if (i) output << ',';
        output << "{\"placement\":" << ps5_native::json_string(ps5_native::placement_name(modes[i]))
               << ",\"direct_requested\":" << (direct ? "true" : "false");
        try {
            auto first = ps5_native::open_read_only_file(source0, direct);
            auto second = ps5_native::open_read_only_file(source1, direct);
            ps5_native::Config config;
            config.placement = modes[i];
            config.workers = {{1, 1}};
            config.verify = true;
            config.max_buffer_bytes = 1U << 20;
            config.label = "native-small-fixture-correctness-only";
            const auto result = ps5_native::replay(trace, {first.get(), second.get()}, config);
            require(result.verified_requests == 64 && result.bytes == 64 * piece, "incomplete verified replay");
            output << ",\"status\":\"ok\",\"result\":" << result.json();
        } catch (const std::exception& error) {
            if (!direct) throw;
            output << ",\"status\":\"error\",\"error\":" << ps5_native::json_string(error.what());
        }
        output << '}';
    }
    output << "]}";
    return output.str();
}
} // namespace

int main() {
    std::string result;
    int status = 0;
    try { result = run(); }
    catch (const std::exception& error) {
        result = "{\"schema\":\"strata-native-runtime-v1\",\"status\":\"error\",\"error\":" +
                 ps5_native::json_string(error.what()) + "}";
        status = 1;
    }
    std::cout << "STRATA_NATIVE_JSON_BEGIN\n" << result << "\nSTRATA_NATIVE_JSON_END\n" << std::flush;
    // All replay threads and file objects have been destroyed above.
    _Exit(status);
}
