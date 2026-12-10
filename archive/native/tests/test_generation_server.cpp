// SPDX-License-Identifier: MIT
#include "ps5_native/strata_server.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace ps5_native;
using namespace std::chrono_literals;

void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

struct Control {
    std::mutex mutex;
    std::condition_variable changed;
    bool entered = false;
    bool release = false;
    std::atomic<unsigned> started{0};

    void enter() {
        std::lock_guard<std::mutex> lock(mutex);
        entered = true;
        ++started;
        changed.notify_all();
    }
    void wait_entered(unsigned n) {
        std::unique_lock<std::mutex> lock(mutex);
        check(changed.wait_for(lock, 3s, [&] { return started.load() >= n; }), "handler did not start");
    }
    void wait_release() {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait_for(lock, 3s, [&] { return release; });
    }
    void open() { { std::lock_guard<std::mutex> lock(mutex); release = true; } changed.notify_all(); }
};

GenerateResult result_for(const char* text) {
    GenerateResult result;
    result.text = text;
    result.prompt_tokens = 1;
    result.completion_tokens = 1;
    result.stop_reason = "length";
    return result;
}

std::string content(const std::vector<ChatMessage>& messages) { return messages.back().content; }

std::shared_ptr<GenerationJob> submit(GenerationServer& server, const char* text,
                                      std::initializer_list<std::string> stops = {}) {
    GenerateOptions options;
    options.stop.assign(stops.begin(), stops.end());
    std::vector<ChatMessage> messages{{"user", text}};
    return server.submit(messages, options);
}

void test_queue_time_and_handle() {
    auto control = std::make_shared<Control>();
    GenerationServer server([control](const std::vector<ChatMessage>& messages, const GenerateOptions&) {
        if (content(messages) == "slow") {
            control->enter();
            control->wait_release();
            return result_for("slow");
        }
        return result_for("fast");
    });
    auto slow = submit(server, "slow");
    control->wait_entered(1);
    check(!slow->done(), "active job reported done while held");
    check(slow->id() != 0, "job has no id");

    const auto queued_at = std::chrono::steady_clock::now();
    auto fast = submit(server, "fast");
    std::this_thread::sleep_for(80ms);
    check(!fast->done(), "queued job ran before the active one finished");
    check(server.queued() == 1, "queue count is wrong");
    GenerateResult ignored;
    check(slow->wait(ignored), "active wait failed");
    GenerateResult result;
    check(fast->wait(result), "queued wait failed");
    const double measured = std::chrono::duration<double>(std::chrono::steady_clock::now() - queued_at).count();
    check(result.queue_s >= 0.06, "queue time omitted the FIFO wait");
    check(result.queue_s <= measured, "queue time exceeds wall time");
    check(result.text == "fast", "wrong result returned");
    check(server.queued() == 0 && server.queued_bytes() == 0, "queue not drained");
    server.stop();
    server.stop(); // repeated stop is harmless
}

void test_cancel_queued() {
    auto control = std::make_shared<Control>();
    GenerationServer server([control](const std::vector<ChatMessage>& messages, const GenerateOptions&) {
        if (content(messages) == "slow") {
            control->enter();
            control->wait_release();
            return result_for("slow");
        }
        return result_for("fast");
    });
    auto slow = submit(server, "slow");
    control->wait_entered(1);
    auto queued = submit(server, "fast");
    check(server.queued() == 1, "queued job missing");
    check(server.cancel(queued), "cancel did not find the queued job");
    GenerateResult result;
    bool cancelled = false;
    try { queued->wait(result); }
    catch (const GenerationCancelled&) { cancelled = true; }
    check(cancelled, "queued cancellation did not surface");
    check(server.queued() == 0, "cancelled job stayed queued");
    control->open();
    check(slow->wait(result), "active job did not survive queued cancellation");
    server.stop();
}

void test_cancel_active() {
    auto control = std::make_shared<Control>();
    GenerationServer server([control](const std::vector<ChatMessage>& messages, const GenerateOptions& options) {
        if (content(messages) == "cancel") {
            control->enter();
            for (int i = 0; i < 400; ++i) {
                if (options.should_stop && options.should_stop()) {
                    auto result = result_for("stopped");
                    result.stop_reason = "cancel";
                    return result;
                }
                std::this_thread::sleep_for(5ms);
            }
            throw std::runtime_error("handler ignored cancellation");
        }
        return result_for("fast");
    });
    auto job = submit(server, "cancel");
    control->wait_entered(1);
    check(job->cancel_requested() == false, "cancel set before request");
    check(server.cancel(job), "cancel did not find the active job");
    check(job->cancel_requested(), "cancel flag not set");
    GenerateResult result;
    check(job->wait(result), "cancelled active wait failed");
    check(result.stop_reason == "cancel", "active cancellation was ignored");
    server.stop();
}

void test_bounds_and_shutdown() {
    auto control = std::make_shared<Control>();
    GenerationServerConfig config;
    config.max_pending = 2;
    config.max_pending_bytes = 4096;
    GenerationServer server([control](const std::vector<ChatMessage>& messages, const GenerateOptions&) {
        if (content(messages) == "slow") {
            control->enter();
            control->wait_release();
            return result_for("slow");
        }
        return result_for("fast");
    }, config);
    auto slow = submit(server, "slow");
    control->wait_entered(1);
    auto queued = submit(server, "fast");
    bool full = false;
    try { (void)submit(server, "third"); }
    catch (const QueueFull&) { full = true; }
    check(full, "pending count bound was not enforced");
    bool too_big = false;
    try { (void)submit(server, std::string(5000, 'x').c_str()); }
    catch (const QueueFull&) { too_big = true; }
    check(too_big, "pending byte bound was not enforced");

    std::thread stopper([&] { server.stop(); });
    GenerateResult result;
    bool cancelled = false;
    try { queued->wait(result); }
    catch (const GenerationCancelled&) { cancelled = true; }
    check(cancelled, "queued job survived shutdown");
    control->open();
    check(slow->wait(result), "active job result lost during shutdown");
    stopper.join();
    bool rejected = false;
    try { (void)submit(server, "after"); }
    catch (const QueueFull&) { rejected = true; }
    check(rejected, "submit after stop was admitted");
}
}

int main() {
    try {
        test_queue_time_and_handle();
        test_cancel_queued();
        test_cancel_active();
        test_bounds_and_shutdown();
        std::puts("{\"schema\":\"strata-native-generation-server-v1\",\"status\":\"ok\"}");
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"schema\":\"strata-native-generation-server-v1\",\"status\":\"error\",\"error\":\"%s\"}\n",
                    error.what());
        return 1;
    }
}
