// SPDX-License-Identifier: MIT
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace ps5_native {
// Persistent CPU workers for data-parallel loops on the engine thread.
// run(n, fn) calls fn(index, worker) once for every index in [0, n), on the
// caller and the workers, and returns when all calls have finished. `worker`
// is in [0, size()) and identifies per-worker scratch. One run at a time; the
// first exception thrown by fn is rethrown by run after every call has ended.
class TaskPool {
public:
    explicit TaskPool(unsigned extra_threads);
    ~TaskPool();
    TaskPool(const TaskPool&) = delete;
    TaskPool& operator=(const TaskPool&) = delete;
    // Threads that take part in a run, the caller included.
    unsigned size() const { return unsigned(threads_.size()) + 1; }
    void run(size_t n, const std::function<void(size_t index, unsigned worker)>& fn);

private:
    void work(unsigned worker);
    void drain(unsigned worker);
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable start_, finished_;
    const std::function<void(size_t, unsigned)>* fn_ = nullptr;
    size_t count_ = 0;
    std::atomic<size_t> next_{0};
    unsigned active_ = 0;
    unsigned long long generation_ = 0;
    bool stopping_ = false;
    std::exception_ptr error_;
};
} // namespace ps5_native
