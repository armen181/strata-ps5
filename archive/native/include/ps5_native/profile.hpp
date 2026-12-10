// SPDX-License-Identifier: MIT
#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace ps5_native {

// Per-thread CPU time, where the OS exposes it. Zero with
// `thread_cpu_available()` false means "unavailable", not "no CPU time".
double thread_cpu_seconds();
bool thread_cpu_available();

// Bounded phase profile for one request (R01).
//
// It records named wall-clock intervals, counters and latency samples and
// serializes them as one machine-readable JSON object. It is off by default:
// with the default level every entry point returns immediately, so a same-build
// A/B can show the cost of profiling.
//
// Levels bound what is kept:
//   off      nothing at all
//   counters counters and interval totals only (no per-interval samples)
//   phases   intervals, counters and latency samples
//
// Intervals are recorded on the calling thread's steady clock, so overlapping
// work on worker threads produces overlapping intervals. The JSON says so:
// `intervals_overlap` is true and no total is presented as a share of wall
// time. Only the engine's own phase scopes are sequential by construction.
class Profile {
public:
    enum class Level : uint8_t { off = 0, counters = 1, phases = 2 };

    explicit Profile(Level level = Level::off, size_t max_samples = 4096);

    void set_level(Level level, size_t max_samples = 0);
    Level level() const { return level_; }
    bool enabled() const { return level_ != Level::off; }
    bool phase_enabled() const { return level_ == Level::phases; }

    // Scoped interval. Records on destruction, including when an exception
    // unwinds, so a failed stage still appears in the receipt.
    class Scope {
    public:
        Scope() = default;
        Scope(Profile* owner, const char* name);
        ~Scope();
        Scope(Scope&& other) noexcept;
        Scope& operator=(Scope&& other) noexcept;
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
        // Ends the interval now; safe to call twice.
        void close();
    private:
        Profile* owner_ = nullptr;
        const char* name_ = nullptr;
        std::chrono::steady_clock::time_point start_{};
        bool open_ = false;
    };
    Scope phase(const char* name);

    // Explicit interval with a caller-supplied duration.
    void interval(const char* name, double seconds);
    void count(const char* name, uint64_t amount = 1);
    void latency(const char* name, double seconds);
    void note(const char* key, const std::string& value);
    void reset();

    uint64_t counter(const char* name) const;
    double total_s(const char* name) const;
    uint64_t latency_samples(const char* name) const;

    // One JSON object, bounded to `max_bytes`. Series that do not fit are
    // counted in `omitted_series`, never silently dropped.
    std::string json(size_t max_bytes = 24U << 10) const;

    static const char* level_name(Level level);
    static bool parse_level(const std::string& text, Level& out);

private:
    struct Interval { std::string name; uint64_t calls = 0; double total_s = 0, min_s = 0, max_s = 0; };
    struct Counter { std::string name; uint64_t value = 0; };
    struct Samples { std::string name; std::vector<double> values; uint64_t seen = 0; };
    struct Note { std::string key, value; };

    Interval& interval_entry(const char* name);
    Counter& counter_entry(const char* name);
    Samples& sample_entry(const char* name);

    // The lock is the profile's own, so two consumers of one receipt do not
    // share a mutex. Profile is not copyable; the engine owns one.
    mutable std::mutex mutex_;
    Level level_ = Level::off;
    size_t max_samples_ = 4096;
    std::vector<Interval> intervals_;
    std::vector<Counter> counters_;
    std::vector<Samples> samples_;
    std::vector<Note> notes_;
    // Interval nesting is tracked so the JSON can say whether any two
    // intervals overlap on this thread.
    unsigned open_scopes_ = 0;
    bool nested_scopes_ = false;
};

} // namespace ps5_native
