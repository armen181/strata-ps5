// SPDX-License-Identifier: MIT
#pragma once

#include "ps5_native/strata_engine.hpp"
#include "ps5_native/strata_server.hpp"

#include <atomic>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ps5_native {

// A small synchronous OpenAI-compatible HTTP surface. One request per
// connection, one generation at a time (the engine is serialized). The
// callback lets a host test replace the model; the title passes StrataEngine.
class HttpServer {
public:
    using Handler = std::function<GenerateResult(const std::vector<ChatMessage>&, const GenerateOptions&)>;

    HttpServer(uint16_t port, std::string model_name, Handler handler,
               std::string build_id = "native-dev", std::string health_fields = "");
    ~HttpServer();
    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    void start();
    void stop();
    uint16_t port() const { return port_; }
    size_t queued() const;
    // Extra `"key":value` pairs (already escaped) appended to /health and to
    // every chat response's `strata` object. The title uses it to publish the
    // effective GPU preset so a receipt names the stages that produced it.
    void set_health_fields(std::string fields);
    // Optional fields computed on every /health request (live memory and CPU
    // figures). The callback returns already-escaped `"key":value` pairs.
    void set_live_health(std::function<std::string()> live);
    // Opt-in exact prefix reuse for requests that ask for it with
    // `"prefix_cache": true`. A checkpoint of the last prompt is kept while it
    // fits `max_bytes`; zero disables the feature.
    void set_prefix_cache_cap(uint64_t max_bytes);
    // Whether the engine has an MTP pack loaded. When it does, /health offers
    // `"mtp"` as a speculation kind and a request that asks for it gets it;
    // when it does not, that request is refused rather than silently falling
    // back to the suffix drafter.
    void set_mtp_available(bool available) { mtp_available_.store(available); }
    // Default cache-event capture for requests that do not ask: a title-level
    // setting so a console run records cache events without changing every
    // caller. Zero keeps the old behaviour of capturing nothing.
    void set_default_cache_events(uint32_t entries) { default_cache_events_.store(entries); }

private:
    std::function<std::string()> live_health_;
    void run();
    void handle(int client);
    void reap();
    uint16_t port_;
    std::string model_name_;
    std::string build_id_;
    std::string health_fields_;
    std::atomic<uint64_t> prefix_cache_cap_{0};
    std::atomic<bool> mtp_available_{false};
    std::atomic<uint32_t> default_cache_events_{0};
    Handler handler_;
    int listener_ = -1;
    std::atomic<bool> stopping_{false};
    std::unique_ptr<GenerationServer> generation_;
    std::mutex pending_mutex_;
    std::condition_variable pending_cv_;
    std::deque<int> pending_;
    std::vector<std::thread> connection_workers_;
    std::thread thread_;
};

} // namespace ps5_native
