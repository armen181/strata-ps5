// SPDX-License-Identifier: MIT
#include "ps5_native/replay.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <limits>
#include <locale>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#ifdef STRATA_PS5_NATIVE_TARGET
// Sony kernel AIO, exported by libkernel (layout as used by PS4/PS5 titles).
extern "C" {
struct SceAioResult { std::int64_t ret; std::uint32_t state; };
struct SceAioRequest { std::int64_t offset; std::int64_t nbyte; void* buf; SceAioResult* result; std::int32_t fd; };
int sceKernelAioSubmitReadCommandsMultiple(SceAioRequest req[], std::int32_t n, std::int32_t prio, std::int32_t ids[]);
int sceKernelAioWaitRequests(std::int32_t ids[], std::int32_t n, std::int32_t states[], std::uint32_t mode,
                             std::uint32_t* usec);
int sceKernelAioDeleteRequests(std::int32_t ids[], std::int32_t n, std::int32_t rets[]);
}
#endif

namespace ps5_native {
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t max_read_bytes = 64ULL << 20;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

std::uint64_t number(const std::string& text, unsigned base = 10) {
    require(!text.empty() && text.size() <= 20, "invalid unsigned integer: " + text);
    std::uint64_t out = 0;
    for (unsigned char c : text) {
        unsigned digit = c >= '0' && c <= '9' ? c - '0' :
                         c >= 'a' && c <= 'f' ? c - 'a' + 10 :
                         c >= 'A' && c <= 'F' ? c - 'A' + 10 : 255;
        require(digit < base && out <= (UINT64_MAX - digit) / base,
                "invalid or overflowing unsigned integer: " + text);
        out = out * base + digit;
    }
    return out;
}

std::vector<std::string> words(const std::string& line) {
    std::istringstream in(line);
    in.imbue(std::locale::classic());
    std::vector<std::string> out;
    std::string word;
    while (in >> word) out.push_back(word);
    return out;
}

bool valid_alignment(std::size_t n) {
    return n >= 512 && n <= (1U << 20) && (n & (n - 1)) == 0;
}

class FileSource final : public ReadSource {
    SourceInfo info_;
    int fd_ = -1;
public:
    FileSource(const std::string& path, bool direct, std::size_t alignment) {
        require(valid_alignment(alignment), "alignment must be a power of two from 512 to 1048576");
        info_.path = path;
        int flags = O_RDONLY;
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
        // O_NONBLOCK avoids hanging on a FIFO before fstat rejects non-files.
#ifdef O_NONBLOCK
        flags |= O_NONBLOCK;
#endif
#ifdef O_DIRECT
        if (direct) flags |= O_DIRECT;
#else
        require(!direct, "O_DIRECT is unavailable on this build; no buffered fallback is used");
#endif
        fd_ = open(path.c_str(), flags);
        if (fd_ < 0) throw std::runtime_error("open " + path + ": " + std::strerror(errno));
        struct stat st{};
        if (fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
            close(fd_);
            fd_ = -1;
            throw std::runtime_error("source must be an existing readable regular file: " + path);
        }
        info_.size = static_cast<std::uint64_t>(st.st_size);
        info_.device = static_cast<std::uint64_t>(st.st_dev);
        info_.inode = static_cast<std::uint64_t>(st.st_ino);
        info_.direct_requested = direct;
        info_.alignment = alignment;
    }
    ~FileSource() override { if (fd_ >= 0) close(fd_); }
    const SourceInfo& info() const override { return info_; }
    void read_exact(std::uint64_t offset, std::size_t size, void* buffer) override {
        require(offset <= info_.size && size <= info_.size - offset &&
                offset <= std::uint64_t(std::numeric_limits<off_t>::max()) - size,
                "read outside regular file: " + info_.path);
        std::size_t done = 0;
        while (done < size) {
            const auto n = pread(fd_, static_cast<char*>(buffer) + done, size - done,
                                 static_cast<off_t>(offset + done));
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) throw std::runtime_error("pread " + info_.path + ": " + std::strerror(errno));
            if (n == 0) throw std::runtime_error("unexpected EOF in " + info_.path);
            done += static_cast<std::size_t>(n);
        }
    }
};

struct Buffer {
    void* data = nullptr;
    Buffer(std::size_t size, std::size_t alignment) {
        const int error = posix_memalign(&data, alignment, size);
        if (error) throw std::runtime_error("buffer allocation: " + std::string(std::strerror(error)));
        std::memset(data, 0, size);
    }
    ~Buffer() { std::free(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Sample {
    unsigned source = 0;
    std::size_t read_bytes = 0;
    double read_ms = 0;
    double complete_ms = 0;
};

struct Extent {
    std::uint64_t offset;
    std::size_t bytes;
    std::size_t bias;
};

Extent read_extent(const Request& request, const SourceInfo& info) {
    if (!info.direct_requested) return {request.offset, request.bytes, 0};
    const auto bias = static_cast<std::size_t>(request.offset % info.alignment);
    const auto size = ((bias + request.bytes + info.alignment - 1) / info.alignment) * info.alignment;
    return {request.offset - bias, size, bias};
}

double millis(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

double cpu_seconds() {
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return -1;
    return usage.ru_utime.tv_sec + usage.ru_stime.tv_sec +
           (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6;
}

Latency percentiles(std::vector<double> values) {
    if (values.empty()) return {};
    std::sort(values.begin(), values.end());
    return {values[static_cast<std::size_t>(std::ceil(values.size() * 0.50)) - 1],
            values[static_cast<std::size_t>(std::ceil(values.size() * 0.99)) - 1]};
}

class Pool {
    const Trace& trace_;
    const std::vector<ReadSource*>& sources_;
    const Config& config_;
    std::vector<Sample>& samples_;
    std::mutex mutex_;
    std::condition_variable start_, done_;
    std::array<std::vector<std::size_t>, 2> jobs_;
    std::array<std::atomic<std::size_t>, 2> cursor_{};
    std::vector<std::unique_ptr<Buffer>> buffers_;
    std::vector<std::thread> threads_;
    std::array<unsigned, 2> active_{{0, 0}};
    std::atomic<bool> canceled_{false};
    std::size_t generation_ = 0, finished_ = 0;
    bool stop_ = false;
    std::string error_;
    Clock::time_point batch_start_;

    void active(unsigned source, bool enter) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (enter) ++active_[source];
        else --active_[source];
        peak_calls = std::max(peak_calls, active_[0] + active_[1]);
        peak_sources = std::max(peak_sources, unsigned(active_[0] > 0) + unsigned(active_[1] > 0));
    }

    void work(unsigned source, Buffer& buffer) {
        std::size_t seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                start_.wait(lock, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
            }
            try {
                while (!canceled_.load()) {
                    const auto at = cursor_[source].fetch_add(1);
                    if (at >= jobs_[source].size()) break;
                    const auto index = jobs_[source][at];
                    const auto& request = trace_.requests[index];
                    const auto extent = read_extent(request, sources_[source]->info());
                    active(source, true);
                    const auto begin = Clock::now();
                    try {
                        sources_[source]->read_exact(extent.offset, extent.bytes, buffer.data);
                    } catch (...) {
                        active(source, false);
                        throw;
                    }
                    const auto read_end = Clock::now();
                    active(source, false);
                    if (config_.verify && fnv1a64(static_cast<char*>(buffer.data) + extent.bias,
                                                 request.bytes) != request.checksum)
                        throw std::runtime_error("checksum mismatch for key " + request.key +
                                                 " on source " + std::to_string(source));
                    samples_[index] = {source, extent.bytes, millis(read_end - begin), millis(Clock::now() - batch_start_)};
                }
            } catch (const std::exception& error) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (error_.empty()) error_ = error.what();
                canceled_.store(true);
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (error_.empty()) error_ = "unknown reader failure";
                canceled_.store(true);
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                ++finished_;
                done_.notify_one();
            }
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            start_.notify_all();
        }
        for (auto& thread : threads_) if (thread.joinable()) thread.join();
    }
public:
    unsigned peak_calls = 0, peak_sources = 0;
    Pool(const Trace& trace, const std::vector<ReadSource*>& sources, const Config& config,
         std::vector<Sample>& samples, std::size_t buffer_size, std::size_t alignment)
        : trace_(trace), sources_(sources), config_(config), samples_(samples) {
        const unsigned count = config.workers[0] + config.workers[1];
        for (unsigned n = 0; n < count; ++n)
            buffers_.emplace_back(new Buffer(buffer_size, alignment));
        try {
            unsigned n = 0;
            for (unsigned source = 0; source < sources.size(); ++source)
                for (unsigned w = 0; w < config.workers[source]; ++w, ++n)
                    threads_.emplace_back([this, source, n] { work(source, *buffers_[n]); });
        } catch (...) { stop(); throw; }
    }
    ~Pool() { stop(); }

    double batch(const Batch& batch) {
        // Placement and queue publication are included in end-to-end wall time.
        const auto begin = Clock::now();
        std::unique_lock<std::mutex> lock(mutex_);
        for (auto& queue : jobs_) queue.clear();
        std::array<std::uint64_t, 2> assigned{{0, 0}};
        for (std::size_t index = batch.begin; index < batch.end; ++index) {
            const auto& request = trace_.requests[index];
            unsigned source = 0;
            switch (config_.placement) {
            case Placement::single0: break;
            case Placement::single1: source = 1; break;
            case Placement::hash: source = unsigned(fnv1a64(request.key.data(), request.key.size()) & 1); break;
            case Placement::balanced:
                source = (assigned[0] + read_extent(request, sources_[0]->info()).bytes) / config_.weights[0] <=
                         (assigned[1] + read_extent(request, sources_[1]->info()).bytes) / config_.weights[1] ? 0 : 1;
                break;
            }
            const auto& info = sources_[source]->info();
            const auto extent = read_extent(request, info);
            require(extent.offset <= info.size && extent.bytes <= info.size - extent.offset &&
                    extent.offset <= std::uint64_t(std::numeric_limits<off_t>::max()) - extent.bytes,
                    "read range (including direct-read padding) outside source " + std::to_string(source) + ": " + request.key);
            jobs_[source].push_back(index);
            assigned[source] += extent.bytes;
        }
        cursor_[0].store(0);
        cursor_[1].store(0);
        finished_ = 0;
        batch_start_ = begin;
        ++generation_;
        start_.notify_all();
        done_.wait(lock, [&] { return finished_ == threads_.size(); });
        require(error_.empty(), error_);
        return millis(Clock::now() - begin);
    }
};
} // namespace

std::uint64_t fnv1a64(const void* data, std::size_t size, std::uint64_t seed) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) { seed ^= p[i]; seed *= 1099511628211ULL; }
    return seed;
}

std::string hex64(std::uint64_t value) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::hex << std::setw(16) << std::setfill('0') << value;
    return out.str();
}

std::string json_string(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 0x20 || c == 0x7f)
            out << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << unsigned(c) << std::dec;
        else out << c;
    }
    out << '"';
    return out.str();
}

Trace read_trace(std::istream& input, std::size_t max_requests) {
    require(max_requests > 0 && max_requests <= 1000000, "trace request limit must be 1..1000000");
    Trace trace;
    bool header = false;
    std::size_t line_number = 0;
    std::array<char, 4098> storage{};
    while (true) {
        input.getline(storage.data(), static_cast<std::streamsize>(storage.size()));
        const auto extracted = input.gcount();
        require(!input.bad(), "trace read failed");
        if (extracted == 0 && input.eof()) break;
        require(!input.fail() || input.eof(), "trace line exceeds 4096 bytes");
        // gcount includes a consumed newline, but not the terminating NUL.
        const std::size_t length = static_cast<std::size_t>(extracted) - (input.eof() ? 0 : 1);
        const std::string line(storage.data(), length);
        ++line_number;
        require(line.size() <= 4096, "trace line exceeds 4096 bytes");
        trace.text_checksum = fnv1a64(line.data(), line.size(), trace.text_checksum);
        if (!input.eof()) trace.text_checksum = fnv1a64("\n", 1, trace.text_checksum);
        if (line.compare(0, 9, "# origin=") == 0) {
            require(line.size() <= 265, "trace origin exceeds 256 bytes");
            trace.origin = line.substr(9);
        }
        const auto fields = words(line);
        if (fields.empty() || fields[0][0] == '#') continue;
        if (!header) {
            require(fields == std::vector<std::string>({"batch", "key", "offset", "bytes", "fnv1a64"}),
                    "trace must start with: batch key offset bytes fnv1a64");
            header = true;
            continue;
        }
        require(fields.size() == 5, "trace requires five columns at line " + std::to_string(line_number));
        require(trace.requests.size() < max_requests, "trace request limit exceeded");
        Request request;
        request.batch = number(fields[0]);
        request.key = fields[1];
        require(request.key.size() <= 128, "request key exceeds 128 bytes");
        request.offset = number(fields[2]);
        const auto bytes = number(fields[3]);
        require(bytes > 0 && bytes <= max_read_bytes, "request size must be 1..67108864 bytes");
        require(request.offset <= std::uint64_t(std::numeric_limits<off_t>::max()) - bytes,
                "read range exceeds signed file offsets");
        request.bytes = static_cast<std::size_t>(bytes);
        request.has_checksum = fields[4] != "-";
        if (request.has_checksum) {
            require(fields[4].size() == 16, "checksum must be 16 hexadecimal digits or -");
            request.checksum = number(fields[4], 16);
        }
        if (trace.batches.empty() || trace.batches.back().id != request.batch) {
            require(trace.batches.empty() || trace.batches.back().id < request.batch,
                    "batch ids must increase; a completed batch cannot reappear");
            trace.batches.push_back({request.batch, trace.requests.size(), trace.requests.size()});
        }
        trace.requests.push_back(std::move(request));
        trace.batches.back().end = trace.requests.size();
    }
    require(!input.bad(), "trace read failed");
    require(header && !trace.requests.empty(), "trace contains no requests");
    return trace;
}

std::unique_ptr<ReadSource> open_read_only_file(const std::string& path, bool direct, std::size_t alignment) {
    return std::unique_ptr<ReadSource>(new FileSource(path, direct, alignment));
}

const char* placement_name(Placement placement) {
    switch (placement) {
    case Placement::single0: return "single0";
    case Placement::single1: return "single1";
    case Placement::hash: return "hash";
    case Placement::balanced: return "balanced";
    }
    throw std::runtime_error("invalid placement");
}

Report replay(const Trace& trace, const std::vector<ReadSource*>& sources, const Config& config) {
    require(sources.size() >= 1 && sources.size() <= 2, "replay requires one or two sources");
    (void)placement_name(config.placement);
    require(!trace.requests.empty() && !trace.batches.empty(), "empty trace");
    require(config.placement == Placement::single0 || sources.size() == 2,
            "this placement requires source1");
    Config effective = config;
    if (sources.size() == 1 || config.placement == Placement::single0) effective.workers[1] = 0;
    if (config.placement == Placement::single1) effective.workers[0] = 0;
    unsigned workers = 0;
    std::size_t alignment = 4096, buffer_size = 0;
    Report report;
    for (std::size_t s = 0; s < sources.size(); ++s) {
        require(sources[s] != nullptr, "null read source");
        const auto& info = sources[s]->info();
        require(valid_alignment(info.alignment), "invalid source alignment");
        require(effective.workers[s] <= 32, "maximum 32 workers per source");
        workers += effective.workers[s];
        alignment = std::max(alignment, info.alignment);
        report.sources.push_back(info);
    }
    require(workers > 0, "no active workers");
    for (const auto weight : config.weights)
        require(std::isfinite(weight) && weight >= 1e-6 && weight <= 1e6,
                "weights must be finite and in 0.000001..1000000");
    if (effective.placement == Placement::balanced || effective.placement == Placement::hash)
        require(effective.workers[0] && effective.workers[1], "both sources need workers");
    std::size_t covered = 0;
    std::uint64_t previous = 0;
    for (const auto& batch : trace.batches) {
        require(batch.begin == covered && batch.end > batch.begin && batch.end <= trace.requests.size(),
                "invalid batch ranges");
        require(covered == 0 || previous < batch.id, "batch ids must increase");
        for (auto i = batch.begin; i < batch.end; ++i) {
            const auto& request = trace.requests[i];
            require(request.batch == batch.id && request.bytes > 0 && request.bytes <= max_read_bytes,
                    "invalid request in batch");
            require(request.offset <= std::uint64_t(std::numeric_limits<off_t>::max()) - request.bytes,
                    "read range exceeds signed file offsets");
            require(!config.verify || request.has_checksum, "--verify requires a checksum on every request");
            require(report.bytes <= UINT64_MAX - request.bytes, "total byte count overflow");
            report.bytes += request.bytes;
            for (std::size_t source = 0; source < sources.size(); ++source)
                if (effective.workers[source])
                    buffer_size = std::max(buffer_size, read_extent(request, sources[source]->info()).bytes);
        }
        covered = batch.end;
        previous = batch.id;
    }
    require(covered == trace.requests.size(), "batch ranges do not cover trace");
    buffer_size = ((buffer_size + alignment - 1) / alignment) * alignment;
    require(buffer_size <= config.max_buffer_bytes / workers, "worker buffer budget exceeded");
    report.worker_buffer_bytes = buffer_size * workers;
    report.config = effective;
    report.origin = trace.origin;
    report.trace_checksum = trace.text_checksum;
    report.requests = trace.requests.size();
    report.batches = trace.batches.size();
    std::vector<Sample> samples(trace.requests.size());
    std::vector<double> batch_ms;
    batch_ms.reserve(trace.batches.size());
    {
        Pool pool(trace, sources, effective, samples, buffer_size, alignment);
        const double cpu_start = cpu_seconds();
        const auto start = Clock::now();
        for (const auto& batch : trace.batches) batch_ms.push_back(pool.batch(batch));
        report.wall_seconds = std::chrono::duration<double>(Clock::now() - start).count();
        const double cpu_end = cpu_seconds();
        if (cpu_start >= 0 && cpu_end >= 0) report.process_cpu_seconds = cpu_end - cpu_start;
        report.peak_read_calls = pool.peak_calls;
        report.peak_active_sources = pool.peak_sources;
    }
    for (unsigned source = 0; source < sources.size(); ++source) {
        std::vector<double> read_ms, complete_ms;
        for (std::size_t i = 0; i < samples.size(); ++i) {
            if (samples[i].source != source) continue;
            auto& result = report.source_results[source];
            result.bytes += trace.requests[i].bytes;
            result.read_bytes += samples[i].read_bytes;
            ++result.requests;
            read_ms.push_back(samples[i].read_ms);
            complete_ms.push_back(samples[i].complete_ms);
        }
        report.source_results[source].read_latency = percentiles(std::move(read_ms));
        report.source_results[source].ready_to_complete = percentiles(std::move(complete_ms));
        report.read_bytes += report.source_results[source].read_bytes;
    }
    report.verified_requests = config.verify ? report.requests : 0;
    report.batch_latency = percentiles(std::move(batch_ms));
    return report;
}

std::string Report::json() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(9);
    out << "{\n  \"schema\": \"strata-native-storage-v1\",\n  \"status\": \"ok\",\n";
#ifdef STRATA_PS5_NATIVE_TARGET
    out << "  \"build_target\": \"ps5-native\",\n";
#else
    out << "  \"build_target\": \"host-posix\",\n";
#endif
    out << "  \"workload\": \"storage-replay-only\",\n"
        << "  \"label\": " << json_string(config.label) << ",\n"
        << "  \"trace_origin\": " << json_string(origin) << ",\n"
        << "  \"trace_fnv1a64\": " << json_string(hex64(trace_checksum)) << ",\n"
        << "  \"placement\": " << json_string(placement_name(config.placement)) << ",\n"
        << "  \"workers\": [" << config.workers[0] << ", " << config.workers[1] << "],\n"
        << "  \"weights\": [" << config.weights[0] << ", " << config.weights[1] << "],\n"
        << "  \"batches\": " << batches << ",\n  \"requests\": " << requests
        << ",\n  \"bytes\": " << bytes << ",\n  \"verified_requests\": " << verified_requests
        << ",\n  \"read_bytes\": " << read_bytes
        << ",\n  \"verification_in_timed_region\": " << (config.verify ? "true" : "false")
        << ",\n  \"cache_state\": \"not-controlled\",\n"
        << "  \"worker_buffer_bytes\": " << worker_buffer_bytes << ",\n"
        << "  \"max_overlapping_read_calls\": " << peak_read_calls << ",\n"
        << "  \"max_overlapping_sources\": " << peak_active_sources << ",\n"
        << "  \"wall_seconds\": " << wall_seconds << ",\n"
        << "  \"aggregate_GB_s\": " << (wall_seconds > 0 ? read_bytes / wall_seconds / 1e9 : 0) << ",\n"
        << "  \"logical_GB_s\": " << (wall_seconds > 0 ? bytes / wall_seconds / 1e9 : 0) << ",\n"
        << "  \"process_cpu_seconds\": ";
    if (process_cpu_seconds >= 0) out << process_cpu_seconds;
    else out << "null";
    out << ",\n  \"cpu_percent_one_core\": ";
    if (process_cpu_seconds >= 0 && wall_seconds > 0) out << 100 * process_cpu_seconds / wall_seconds;
    else out << "null";
    out << ",\n  \"batch_latency_ms\": {\"p50\": " << batch_latency.p50_ms
        << ", \"p99\": " << batch_latency.p99_ms << "},\n"
        << "  \"same_filesystem\": ";
    if (sources.size() == 2) out << (sources[0].device == sources[1].device ? "true" : "false");
    else out << "null";
    out << ",\n  \"same_file\": ";
    if (sources.size() == 2)
        out << (sources[0].device == sources[1].device && sources[0].inode == sources[1].inode ? "true" : "false");
    else out << "null";
    out << ",\n  \"physical_drive_independence\": \"not-established\",\n  \"sources\": [";
    for (std::size_t i = 0; i < sources.size(); ++i) {
        const auto& s = sources[i];
        const auto& r = source_results[i];
        if (i) out << ',';
        out << "\n    {\"path\": " << json_string(s.path) << ", \"size\": " << s.size
            << ", \"device\": " << json_string(std::to_string(s.device))
            << ", \"inode\": " << json_string(std::to_string(s.inode))
            << ", \"direct_requested\": " << (s.direct_requested ? "true" : "false")
            << ", \"alignment\": " << s.alignment << ", \"bytes\": " << r.bytes
            << ", \"read_bytes\": " << r.read_bytes
            << ", \"requests\": " << r.requests
            << ", \"GB_s_over_total_wall\": " << (wall_seconds > 0 ? r.read_bytes / wall_seconds / 1e9 : 0)
            << ", \"read_latency_ms\": {\"p50\": " << r.read_latency.p50_ms
            << ", \"p99\": " << r.read_latency.p99_ms
            << "}, \"ready_to_complete_ms\": {\"p50\": " << r.ready_to_complete.p50_ms
            << ", \"p99\": " << r.ready_to_complete.p99_ms << "}}";
    }
    out << "\n  ]\n}\n";
    return out.str();
}
} // namespace ps5_native
