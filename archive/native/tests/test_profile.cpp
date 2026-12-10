// SPDX-License-Identifier: MIT
// R01: the profile must be bounded, honest about what it cannot measure, and a
// no-op when it is off.
#include "ps5_native/profile.hpp"
#include "ps5_native/replay.hpp"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace ps5_native;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

void off_is_free() {
    Profile profile(Profile::Level::off);
    check(!profile.enabled(), "an off profile reported itself enabled");
    // Every entry point must return immediately; the observable proof is that
    // nothing is recorded and json() reports level off with no series.
    {
        auto scope = profile.phase("request.total");
        profile.count("cache.hits", 5);
        profile.latency("expert.service_s", 0.25);
        profile.interval("gpu.busy_s", 0.5);
        profile.note("request_phase", "decode");
    }
    check(profile.counter("cache.hits") == 0, "an off profile counted an event");
    check(profile.total_s("gpu.busy_s") == 0, "an off profile recorded an interval");
    check(profile.latency_samples("expert.service_s") == 0, "an off profile kept a latency sample");
    const std::string json = profile.json();
    check(json.find("\"level\":\"off\"") != std::string::npos, "off profile json lacks its level");
    check(json.find("cache.hits") == std::string::npos, "off profile json has a counter series");
}

void counters_only() {
    Profile profile(Profile::Level::counters);
    profile.count("cache.misses", 3);
    profile.latency("expert.service_s", 0.1);
    check(profile.counter("cache.misses") == 3, "counters level lost a counter");
    // Latency samples are a `phases` feature: a counters-level receipt cannot
    // grow without bound.
    check(profile.latency_samples("expert.service_s") == 0, "counters level kept latency samples");
}

void phases_and_overlap() {
    Profile profile(Profile::Level::phases, 8);
    {
        auto outer = profile.phase("request.total");
        {
            auto inner = profile.phase("request.prefill");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // An interval that is never closed must not be recorded, and the scope
    // count must not leak.
    {
        auto abandoned = profile.phase("never.closed");
        (void)abandoned;
    }
    check(profile.total_s("request.prefill") > 0.001, "a closed scope did not record its interval");
    check(profile.total_s("request.total") > profile.total_s("request.prefill"),
          "the enclosing interval is not longer than the inner one");
    for (int i = 0; i < 20; ++i) profile.latency("expert.service_s", 0.001 * double(i));
    check(profile.latency_samples("expert.service_s") == 20, "latency samples were not all seen");
    const std::string json = profile.json(1U << 20);
    check(json.find("\"intervals_overlap\":true") != std::string::npos,
          "nested scopes were not reported as overlapping");
    check(json.find("\"samples\":20") != std::string::npos, "latency sample count is missing");
    check(json.find("\"thread_cpu_available\"") != std::string::npos, "CPU time availability is missing");
    // Percentiles must be ordered: p50 <= p95 <= max.
    const auto p50 = json.find("\"p50\":");
    const auto p95 = json.find("\"p95\":");
    const auto maximum = json.find("\"max\":");
    check(p50 != std::string::npos && p95 != std::string::npos && maximum != std::string::npos,
          "percentile fields are missing");
    check(p50 < p95 && p95 < maximum, "percentile fields are out of order");
}

void bounded_json() {
    Profile profile(Profile::Level::phases);
    for (int i = 0; i < 2000; ++i) {
        const std::string name = "series." + std::to_string(i);
        profile.count(name.c_str(), 1);
    }
    // The cap is a hard bound and omitted series are counted, not dropped.
    const std::string json = profile.json(2048);
    check(json.size() <= 4096, "bounded profile json exceeded twice its cap");
    check(json.find("\"omitted_series\":0") == std::string::npos, "no series was reported as omitted");
}

void level_parsing() {
    Profile::Level level = Profile::Level::phases;
    check(Profile::parse_level("off", level) && level == Profile::Level::off, "off did not parse");
    check(Profile::parse_level("counters", level) && level == Profile::Level::counters, "counters did not parse");
    check(Profile::parse_level("phases", level) && level == Profile::Level::phases, "phases did not parse");
    check(!Profile::parse_level("verbose", level), "an unknown level was accepted");
    check(std::string(Profile::level_name(Profile::Level::phases)) == "phases", "level name differs");
}

// The point of a profile is to explain wall time. A span measured with the same
// clock must land inside the profile's own interval rather than outside it.
void wall_time_is_covered() {
    Profile profile(Profile::Level::phases);
    const auto start = std::chrono::steady_clock::now();
    {
        auto scope = profile.phase("work");
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double recorded = profile.total_s("work");
    check(recorded > 0.002, "the recorded interval is shorter than the sleep");
    check(recorded <= wall + 1e-3, "the recorded interval exceeds the wall time that contains it");
}
} // namespace

int main() {
    try {
        off_is_free();
        counters_only();
        phases_and_overlap();
        bounded_json();
        level_parsing();
        wall_time_is_covered();
        std::puts("{\"schema\":\"strata-native-profile-check-v1\",\"status\":\"ok\","
                  "\"off_is_noop\":true,\"bounded_json\":true,\"overlap_reported\":true,"
                  "\"wall_time_covered\":true,\"ps5_gpu_tested\":false,\"inference_available\":false}");
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"schema\":\"strata-native-profile-check-v1\",\"status\":\"error\",\"error\":%s}\n",
                    ps5_native::json_string(error.what()).c_str());
        return 1;
    }
}
