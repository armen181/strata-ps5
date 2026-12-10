// SPDX-License-Identifier: MIT
#pragma once

#include "ps5_native/strata_engine.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ps5_native {

struct QueueFull : std::runtime_error { using std::runtime_error::runtime_error; };
struct GenerationCancelled : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct GenerationJobState;

// A submitted generation owns its result and cancellation state. submit()
// returns this handle immediately, before the worker dequeues the job, so the
// handle is usable for cancellation while the request is queued or running.
// wait() is the only call that blocks.
class GenerationJob {
public:
    GenerationJob() = default;
    uint64_t id() const;
    bool done() const;
    bool cancel_requested() const;
    // Returns true when a complete GenerateResult was copied. Throws the
    // handler's exception, or GenerationCancelled when the job was rejected
    // while queued/shutting down.
    bool wait(GenerateResult& result);
private:
    explicit GenerationJob(std::shared_ptr<GenerationJobState> state);
    std::shared_ptr<GenerationJobState> state_;
    friend class GenerationServer;
};

struct GenerationServerConfig {
    // Pending jobs include the one currently executing.
    size_t max_pending = 8;
    // Bounded queued bytes so an oversized prompt cannot pin unbounded memory.
    size_t max_pending_bytes = 4U << 20;
};

// One owned generation worker and a bounded FIFO. Connection threads submit
// work and wait for completion; only this worker calls the engine. Queue time
// is measured from admission to dequeue, not from inside the engine.
class GenerationServer {
public:
    using Handler = std::function<GenerateResult(const std::vector<ChatMessage>&, const GenerateOptions&)>;

    explicit GenerationServer(Handler handler, GenerationServerConfig config = {});
    ~GenerationServer();
    GenerationServer(const GenerationServer&) = delete;
    GenerationServer& operator=(const GenerationServer&) = delete;

    std::shared_ptr<GenerationJob> submit(const std::vector<ChatMessage>&, const GenerateOptions&);
    // Convenience wrapper for callers that have nothing to do while waiting.
    bool run(const std::shared_ptr<GenerationJob>&, GenerateResult& result);
    // Request cooperative cancellation. Safe before or during execution.
    bool cancel(const std::shared_ptr<GenerationJob>&);
    size_t queued() const;
    size_t queued_bytes() const;
    void stop();

private:
    struct State;
    std::shared_ptr<State> state_;
};

} // namespace ps5_native
