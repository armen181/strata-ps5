// SPDX-License-Identifier: MIT
// A bounded generation worker owning the engine. HTTP connection threads only
// parse, submit, wait for completion and serialize; the engine and Vulkan
// device are touched by one worker thread at a time.
#include "ps5_native/strata_server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace ps5_native {

struct GenerationJobState {
    std::vector<ChatMessage> messages;
    GenerateOptions options;
    GenerateResult result;
    std::exception_ptr error;
    std::mutex mutex;
    std::condition_variable done_cv;
    bool finished = false;
    std::shared_ptr<std::atomic<bool>> cancel = std::make_shared<std::atomic<bool>>(false);
    uint64_t id = 0;
    size_t bytes = 0;
    std::chrono::steady_clock::time_point enqueued;
};

namespace {
size_t payload_bytes(const std::vector<ChatMessage>& messages, const GenerateOptions& options) {
    size_t bytes = sizeof(GenerateOptions);
    for (const auto& message : messages) bytes += message.role.size() + message.content.size();
    for (const auto& stop : options.stop) bytes += stop.size();
    return bytes;
}
} // namespace

struct GenerationServer::State {
    Handler handler;
    GenerationServerConfig config;
    std::mutex mutex;
    std::condition_variable wake;
    std::deque<std::shared_ptr<GenerationJobState>> queue;
    size_t queued_bytes = 0;
    uint64_t next_id = 1;
    std::atomic<bool> stopping{false};
    std::shared_ptr<GenerationJobState> active;
    std::thread worker;

    // Requires mutex. Locks the job while holding the server lock, which is
    // the same order used by cancel(), stop() and the worker's completion.
    void finish(const std::shared_ptr<GenerationJobState>& job, std::exception_ptr error) {
        queued_bytes -= std::min(queued_bytes, job->bytes);
        if (active == job) active.reset();
        {
            std::lock_guard<std::mutex> lock(job->mutex);
            job->error = std::move(error);
            job->finished = true;
        }
        job->done_cv.notify_all();
    }
};

GenerationJob::GenerationJob(std::shared_ptr<GenerationJobState> state) : state_(std::move(state)) {}

uint64_t GenerationJob::id() const { return state_ ? state_->id : 0; }
bool GenerationJob::done() const {
    if (!state_) return true;
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->finished;
}
bool GenerationJob::cancel_requested() const {
    return state_ && state_->cancel->load(std::memory_order_relaxed);
}
bool GenerationJob::wait(GenerateResult& result) {
    if (!state_) throw std::runtime_error("empty generation job");
    std::unique_lock<std::mutex> lock(state_->mutex);
    state_->done_cv.wait(lock, [&] { return state_->finished; });
    if (state_->error) std::rethrow_exception(state_->error);
    result = state_->result;
    return true;
}

GenerationServer::GenerationServer(Handler handler, GenerationServerConfig config)
    : state_(std::make_shared<State>()) {
    if (!config.max_pending || !config.max_pending_bytes)
        throw std::runtime_error("generation queue limits must be nonzero");
    state_->handler = std::move(handler);
    state_->config = config;
    state_->worker = std::thread([state = state_] {
        for (;;) {
            std::shared_ptr<GenerationJobState> job;
            std::chrono::steady_clock::time_point dequeued;
            {
                std::unique_lock<std::mutex> lock(state->mutex);
                state->wake.wait(lock, [&] { return state->stopping || !state->queue.empty(); });
                if (state->queue.empty()) return;
                job = state->queue.front();
                state->queue.pop_front();
                state->active = job;
                dequeued = std::chrono::steady_clock::now();
            }
            if (job->cancel->load(std::memory_order_relaxed)) {
                std::lock_guard<std::mutex> lock(state->mutex);
                state->finish(job, std::make_exception_ptr(GenerationCancelled("cancelled while queued")));
                continue;
            }
            std::exception_ptr error;
            try {
                GenerateResult result = state->handler(job->messages, job->options);
                result.queue_s += std::chrono::duration<double>(dequeued - job->enqueued).count();
                {
                    std::lock_guard<std::mutex> lock(job->mutex);
                    job->result = std::move(result);
                }
            } catch (...) {
                error = std::current_exception();
            }
            std::lock_guard<std::mutex> lock(state->mutex);
            state->finish(job, error);
        }
    });
}

GenerationServer::~GenerationServer() { stop(); }

std::shared_ptr<GenerationJob> GenerationServer::submit(const std::vector<ChatMessage>& messages,
                                                        const GenerateOptions& options) {
    auto job = std::make_shared<GenerationJobState>();
    job->messages = messages;
    job->options = options;
    const auto original_stop = options.should_stop;
    auto cancel = job->cancel;
    job->options.should_stop = [cancel, original_stop] {
        return cancel->load(std::memory_order_relaxed) || (original_stop && original_stop());
    };
    job->bytes = payload_bytes(messages, options);
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->stopping) throw QueueFull("generation server is stopping");
        const size_t pending = state_->queue.size() + (state_->active ? 1 : 0);
        if (pending >= state_->config.max_pending)
            throw QueueFull("generation queue is full");
        if (job->bytes > state_->config.max_pending_bytes ||
            state_->queued_bytes > state_->config.max_pending_bytes - job->bytes)
            throw QueueFull("generation queue byte limit reached");
        job->id = state_->next_id++;
        job->enqueued = std::chrono::steady_clock::now();
        state_->queued_bytes += job->bytes;
        state_->queue.push_back(job);
    }
    state_->wake.notify_one();
    return std::shared_ptr<GenerationJob>(new GenerationJob(std::move(job)));
}

bool GenerationServer::run(const std::shared_ptr<GenerationJob>& job, GenerateResult& result) {
    if (!job) throw std::runtime_error("empty generation job");
    return job->wait(result);
}

bool GenerationServer::cancel(const std::shared_ptr<GenerationJob>& job) {
    if (!job || !job->state_) return false;
    auto job_state = job->state_;
    job_state->cancel->store(true, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->active == job_state) return true;
    const auto it = std::find(state_->queue.begin(), state_->queue.end(), job_state);
    if (it == state_->queue.end()) return false;
    state_->queue.erase(it);
    state_->finish(job_state, std::make_exception_ptr(GenerationCancelled("cancelled while queued")));
    return true;
}

size_t GenerationServer::queued() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->queue.size();
}

size_t GenerationServer::queued_bytes() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->queued_bytes;
}

void GenerationServer::stop() {
    if (!state_) return;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->stopping) return;
        state_->stopping = true;
        if (state_->active) state_->active->cancel->store(true, std::memory_order_relaxed);
        for (auto& job : state_->queue) {
            state_->finish(job, std::make_exception_ptr(GenerationCancelled("cancelled during shutdown")));
        }
        state_->queue.clear();
    }
    state_->wake.notify_all();
    if (state_->worker.joinable()) state_->worker.join();
}

} // namespace ps5_native
