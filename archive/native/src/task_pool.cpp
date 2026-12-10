// SPDX-License-Identifier: MIT
#include "ps5_native/task_pool.hpp"

#include <stdexcept>

namespace ps5_native {
TaskPool::TaskPool(unsigned extra_threads) {
    if (extra_threads > 31) throw std::runtime_error("task pool is bounded to 31 extra threads");
    try {
        for (unsigned i = 0; i < extra_threads; ++i) threads_.emplace_back([this, i] { work(i + 1); });
    } catch (...) {
        { std::lock_guard<std::mutex> lock(mutex_); stopping_ = true; }
        start_.notify_all();
        for (auto& t : threads_) if (t.joinable()) t.join();
        throw;
    }
}

TaskPool::~TaskPool() {
    { std::lock_guard<std::mutex> lock(mutex_); stopping_ = true; }
    start_.notify_all();
    for (auto& t : threads_) if (t.joinable()) t.join();
}

void TaskPool::drain(unsigned worker) {
    for (;;) {
        const size_t i = next_.fetch_add(1, std::memory_order_relaxed);
        if (i >= count_) return;
        try {
            (*fn_)(i, worker);
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error_) error_ = std::current_exception();
        }
    }
}

void TaskPool::work(unsigned worker) {
    unsigned long long seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            start_.wait(lock, [&] { return stopping_ || generation_ != seen; });
            if (stopping_) return;
            seen = generation_;
        }
        drain(worker);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (--active_ == 0) finished_.notify_all();
        }
    }
}

void TaskPool::run(size_t n, const std::function<void(size_t, unsigned)>& fn) {
    if (!n) return;
    if (threads_.empty() || n == 1) {
        for (size_t i = 0; i < n; ++i) fn(i, 0);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        fn_ = &fn;
        count_ = n;
        next_.store(0, std::memory_order_relaxed);
        active_ = unsigned(threads_.size());
        error_ = nullptr;
        ++generation_;
    }
    start_.notify_all();
    drain(0);
    std::exception_ptr error;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        finished_.wait(lock, [&] { return active_ == 0; });
        fn_ = nullptr;
        error = error_;
        error_ = nullptr;
    }
    if (error) std::rethrow_exception(error);
}
} // namespace ps5_native
