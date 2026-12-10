#pragma once
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::core::detail {
// Tracks original-plan membership independently of sorted disk request order.
// A malformed completion poisons publication but callers must still drain I/O.
class AioCompletionGate {
    std::vector<uint64_t> bytes_;
    std::vector<uint8_t> first_, seen_;
    size_t left_, first_left_ = 0;
    bool failed_ = false, claimed_ = false;
public:
    AioCompletionGate(std::vector<uint64_t> bytes, std::vector<uint8_t> first)
        : bytes_(std::move(bytes)), first_(std::move(first)), seen_(bytes_.size()), left_(bytes_.size()) {
        if (first_.size() != bytes_.size()) { failed_ = true; return; }
        for (auto f : first_) first_left_ += f != 0;
    }
    bool complete(uint64_t tag, int64_t result, int64_t result2) {
        if (tag >= bytes_.size() || seen_[(size_t)tag]) { failed_ = true; return false; }
        const size_t q = (size_t)tag;
        seen_[q] = 1;
        --left_;
        if (q < first_.size() && first_[q]) --first_left_;
        if (result < 0 || result2 != 0 || (uint64_t)result != bytes_[q]) failed_ = true;
        return !failed_;
    }
    bool claim_first() {
        if (failed_ || claimed_ || first_left_) return false;
        claimed_ = true;
        return true;
    }
    bool failed() const { return failed_; }
    size_t remaining() const { return left_; }
};
}
