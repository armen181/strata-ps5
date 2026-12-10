// SPDX-License-Identifier: MIT
#include "ps5_native/profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <mutex>

namespace ps5_native {
namespace {

double seconds(std::chrono::steady_clock::duration d) {
    return std::chrono::duration<double>(d).count();
}

// Nearest-rank percentile over an ascending vector. `q` is 0..1.
double percentile(const std::vector<double>& ascending, double q) {
    if (ascending.empty()) return 0;
    if (ascending.size() == 1) return ascending.front();
    const double rank = q * double(ascending.size() - 1);
    const size_t at = size_t(std::llround(rank));
    return ascending[std::min(at, ascending.size() - 1)];
}

std::string number(double value, int precision = 6) {
    if (!std::isfinite(value)) return "null";
    char text[64];
    std::snprintf(text, sizeof(text), "%.*f", precision, value);
    return text;
}

// A JSON string member. The names are compile-time literals from this project,
// but escaping is still applied so a log-supplied note cannot break the object.
std::string quoted(const std::string& text) {
    std::string out = "\"";
    for (unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char escape[8];
                    std::snprintf(escape, sizeof(escape), "\\u%04x", c);
                    out += escape;
                } else {
                    out += char(c);
                }
        }
    }
    out += '"';
    return out;
}

} // namespace

double thread_cpu_seconds() {
    // POSIX per-thread CPU time. Reported where the OS exposes it; a zero
    // reading is ambiguous, so the receipt also carries `thread_cpu_available`.
    struct timespec value {};
#if defined(CLOCK_THREAD_CPUTIME_ID)
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) == 0)
        return double(value.tv_sec) + double(value.tv_nsec) * 1e-9;
#endif
    return 0;
}

bool thread_cpu_available() {
    struct timespec value {};
#if defined(CLOCK_THREAD_CPUTIME_ID)
    return clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) == 0;
#else
    (void)value;
    return false;
#endif
}

Profile::Profile(Level level, size_t max_samples) : level_(level), max_samples_(max_samples ? max_samples : 1) {}

void Profile::set_level(Level level, size_t max_samples) {
    std::lock_guard<std::mutex> lock(mutex_);
    level_ = level;
    if (max_samples) max_samples_ = max_samples;
}

void Profile::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    intervals_.clear();
    counters_.clear();
    samples_.clear();
    notes_.clear();
    open_scopes_ = 0;
    nested_scopes_ = false;
}

Profile::Scope::Scope(Profile* owner, const char* name) {
    if (!owner || !owner->phase_enabled() || !name) return;
    owner_ = owner;
    name_ = name;
    {
        std::lock_guard<std::mutex> lock(owner_->mutex_);
        if (owner_->open_scopes_++ != 0) owner_->nested_scopes_ = true;
    }
    start_ = std::chrono::steady_clock::now();
    open_ = true;
}

Profile::Scope::Scope(Scope&& other) noexcept
    : owner_(other.owner_), name_(other.name_), start_(other.start_), open_(other.open_) {
    other.owner_ = nullptr;
    other.open_ = false;
}

Profile::Scope& Profile::Scope::operator=(Scope&& other) noexcept {
    if (this != &other) {
        close();
        owner_ = other.owner_;
        name_ = other.name_;
        start_ = other.start_;
        open_ = other.open_;
        other.owner_ = nullptr;
        other.open_ = false;
    }
    return *this;
}

Profile::Scope::~Scope() { close(); }

void Profile::Scope::close() {
    if (!open_ || !owner_) return;
    open_ = false;
    const double elapsed = seconds(std::chrono::steady_clock::now() - start_);
    owner_->interval(name_, elapsed);
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    if (owner_->open_scopes_) --owner_->open_scopes_;
}

Profile::Scope Profile::phase(const char* name) { return Scope(this, name); }

Profile::Interval& Profile::interval_entry(const char* name) {
    for (auto& entry : intervals_)
        if (entry.name == name) return entry;
    intervals_.push_back(Interval{name, 0, 0, 0, 0});
    return intervals_.back();
}

Profile::Counter& Profile::counter_entry(const char* name) {
    for (auto& entry : counters_)
        if (entry.name == name) return entry;
    counters_.push_back(Counter{name, 0});
    return counters_.back();
}

Profile::Samples& Profile::sample_entry(const char* name) {
    for (auto& entry : samples_)
        if (entry.name == name) return entry;
    samples_.push_back(Samples{name, {}, 0});
    return samples_.back();
}

void Profile::interval(const char* name, double elapsed) {
    if (!enabled() || !name || !std::isfinite(elapsed) || elapsed < 0) return;
    std::lock_guard<std::mutex> lock(mutex_);
    Interval& entry = interval_entry(name);
    ++entry.calls;
    entry.total_s += elapsed;
    if (entry.calls == 1 || elapsed < entry.min_s) entry.min_s = elapsed;
    entry.max_s = std::max(entry.max_s, elapsed);
}

void Profile::count(const char* name, uint64_t amount) {
    if (!enabled() || !name) return;
    std::lock_guard<std::mutex> lock(mutex_);
    counter_entry(name).value += amount;
}

void Profile::latency(const char* name, double elapsed) {
    if (!phase_enabled() || !name || !std::isfinite(elapsed) || elapsed < 0) return;
    std::lock_guard<std::mutex> lock(mutex_);
    Samples& entry = sample_entry(name);
    ++entry.seen;
    if (entry.values.size() < max_samples_) entry.values.push_back(elapsed);
}

void Profile::note(const char* key, const std::string& value) {
    if (!enabled() || !key) return;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& entry : notes_)
        if (entry.key == key) { entry.value = value; return; }
    notes_.push_back(Note{key, value});
}

uint64_t Profile::counter(const char* name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& entry : counters_)
        if (entry.name == name) return entry.value;
    return 0;
}

double Profile::total_s(const char* name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& entry : intervals_)
        if (entry.name == name) return entry.total_s;
    return 0;
}

uint64_t Profile::latency_samples(const char* name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& entry : samples_)
        if (entry.name == name) return entry.seen;
    return 0;
}

const char* Profile::level_name(Level level) {
    switch (level) {
        case Level::off: return "off";
        case Level::counters: return "counters";
        case Level::phases: return "phases";
    }
    return "off";
}

bool Profile::parse_level(const std::string& text, Level& out) {
    if (text == "off" || text.empty()) { out = Level::off; return true; }
    if (text == "counters") { out = Level::counters; return true; }
    if (text == "phases") { out = Level::phases; return true; }
    return false;
}

std::string Profile::json(size_t max_bytes) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::string out = "{\"level\":";
    out += quoted(level_name(level_));
    out += ",\"intervals_overlap\":";
    out += nested_scopes_ ? "true" : "false";
    out += ",\"thread_cpu_available\":";
    out += thread_cpu_available() ? "true" : "false";
    out += ",\"thread_cpu_seconds\":";
    out += number(thread_cpu_seconds(), 6);
    out += ",\"max_samples_per_series\":";
    out += std::to_string(max_samples_);
    out += ",\"intervals\":{";
    bool first = true;
    size_t omitted = 0;
    for (const auto& entry : intervals_) {
        const std::string item = quoted(entry.name) + ":{\"calls\":" + std::to_string(entry.calls) +
                                 ",\"total_s\":" + number(entry.total_s) +
                                 ",\"min_s\":" + number(entry.min_s) +
                                 ",\"max_s\":" + number(entry.max_s) + "}";
        if (!first && out.size() + item.size() > max_bytes) { ++omitted; continue; }
        out += first ? "" : ",";
        out += item;
        first = false;
    }
    out += "},\"counters\":{";
    first = true;
    for (const auto& entry : counters_) {
        const std::string item = quoted(entry.name) + ":" + std::to_string(entry.value);
        if (!first && out.size() + item.size() > max_bytes) { ++omitted; continue; }
        out += first ? "" : ",";
        out += item;
        first = false;
    }
    out += "},\"latency_ms\":{";
    first = true;
    for (const auto& entry : samples_) {
        std::vector<double> sorted = entry.values;
        std::sort(sorted.begin(), sorted.end());
        const std::string item =
            quoted(entry.name) + ":{\"samples\":" + std::to_string(entry.seen) +
            ",\"kept\":" + std::to_string(sorted.size()) +
            ",\"p50\":" + number(percentile(sorted, 0.50) * 1e3, 3) +
            ",\"p95\":" + number(percentile(sorted, 0.95) * 1e3, 3) +
            ",\"max\":" + number((sorted.empty() ? 0.0 : sorted.back()) * 1e3, 3) + "}";
        if (!first && out.size() + item.size() > max_bytes) { ++omitted; continue; }
        out += first ? "" : ",";
        out += item;
        first = false;
    }
    out += "},\"notes\":{";
    first = true;
    for (const auto& entry : notes_) {
        const std::string item = quoted(entry.key) + ":" + quoted(entry.value);
        if (!first && out.size() + item.size() > max_bytes) { ++omitted; continue; }
        out += first ? "" : ",";
        out += item;
        first = false;
    }
    out += "},\"omitted_series\":";
    out += std::to_string(omitted);
    out += "}";
    return out;
}

} // namespace ps5_native
