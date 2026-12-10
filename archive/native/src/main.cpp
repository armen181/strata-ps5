// SPDX-License-Identifier: MIT
#include "ps5_native/replay.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>

namespace {
const char* help = R"(Read-only storage replay; this does not run an inference model.

ps5-storage-replay --trace requests.tsv --source0 FILE [options]
  --source1 FILE             Second replica with identical logical offsets
  --placement MODE           single0 (default), single1, hash, balanced
  --workers N                Persistent workers per active source, 1..32 (default 2)
  --weights A,B              Relative drive rates for balanced placement (default 1,1)
  --verify                   Require and check every request's FNV-1a checksum
  --direct                   Request O_DIRECT; never fall back silently
  --alignment BYTES          Power of two, 512..1048576 (default 4096)
  --max-buffer-mib N          Total worker buffer budget (default 256)
  --label TEXT               Workload description (default host-check)

Writes one JSON result to stdout. Errors also produce JSON and exit code 2.
All source files are opened read-only. Cache state and physical drive independence
remain unestablished. Use --verify separately from storage throughput comparisons.
)";

std::uint64_t integer(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("expected an unsigned decimal integer: " + value);
    std::size_t used = 0;
    auto n = std::stoull(value, &used);
    if (used != value.size()) throw std::runtime_error("invalid integer: " + value);
    return n;
}

double weight(const std::string& value) {
    std::size_t used = 0;
    auto n = std::stod(value, &used);
    if (used != value.size() || !std::isfinite(n) || n < 1e-6 || n > 1e6)
        throw std::runtime_error("weights must be in 0.000001..1000000");
    return n;
}
} // namespace

int main(int argc, char** argv) {
    try {
        ps5_native::Config config;
        std::string trace_path;
        std::array<std::string, 2> paths;
        std::size_t alignment = 4096;
        bool direct = false;
        std::set<std::string> seen;
        for (int at = 1; at < argc; ++at) {
            const std::string flag = argv[at];
            if (flag == "--help" || flag == "-h") { std::cout << help; return 0; }
            if (!seen.insert(flag).second) throw std::runtime_error("duplicate option: " + flag);
            if (flag == "--verify") { config.verify = true; continue; }
            if (flag == "--direct") { direct = true; continue; }
            if (at + 1 >= argc) throw std::runtime_error("missing value for " + flag);
            const std::string value = argv[++at];
            if (flag == "--trace") trace_path = value;
            else if (flag == "--source0") paths[0] = value;
            else if (flag == "--source1") paths[1] = value;
            else if (flag == "--placement") {
                if (value == "single0") config.placement = ps5_native::Placement::single0;
                else if (value == "single1") config.placement = ps5_native::Placement::single1;
                else if (value == "hash") config.placement = ps5_native::Placement::hash;
                else if (value == "balanced") config.placement = ps5_native::Placement::balanced;
                else throw std::runtime_error("unknown placement: " + value);
            } else if (flag == "--workers") {
                const auto n = integer(value);
                if (n < 1 || n > 32) throw std::runtime_error("workers must be 1..32");
                config.workers = {{static_cast<unsigned>(n), static_cast<unsigned>(n)}};
            } else if (flag == "--weights") {
                const auto comma = value.find(',');
                if (comma == std::string::npos) throw std::runtime_error("weights require A,B");
                config.weights = {{weight(value.substr(0, comma)), weight(value.substr(comma + 1))}};
            } else if (flag == "--alignment") {
                const auto n = integer(value);
                if (n < 512 || n > (1U << 20) || (n & (n - 1)))
                    throw std::runtime_error("alignment must be a power of two from 512 to 1048576");
                alignment = static_cast<std::size_t>(n);
            } else if (flag == "--max-buffer-mib") {
                const auto n = integer(value);
                if (n < 1 || n > 4096) throw std::runtime_error("max-buffer-mib must be 1..4096");
                config.max_buffer_bytes = static_cast<std::size_t>(n) << 20;
            } else if (flag == "--label") config.label = value;
            else throw std::runtime_error("unknown option: " + flag);
        }
        if (trace_path.empty() || paths[0].empty()) throw std::runtime_error("--trace and --source0 are required");
        std::ifstream input(trace_path);
        if (!input) throw std::runtime_error("cannot open trace: " + trace_path);
        const auto trace = ps5_native::read_trace(input);
        std::vector<std::unique_ptr<ps5_native::ReadSource>> owned;
        std::vector<ps5_native::ReadSource*> sources;
        for (const auto& path : paths) {
            if (path.empty()) break;
            owned.push_back(ps5_native::open_read_only_file(path, direct, alignment));
            sources.push_back(owned.back().get());
        }
        std::cout << ps5_native::replay(trace, sources, config).json();
        return 0;
    } catch (const std::exception& error) {
        std::cout << "{\"schema\":\"strata-native-storage-v1\",\"status\":\"error\",\"error\":"
                  << ps5_native::json_string(error.what()) << "}\n";
        return 2;
    }
}
