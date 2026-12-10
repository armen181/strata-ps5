// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ps5_native {

// Small checked byte serializer for sequence state snapshots. It is not a
// portable format: versioned, same-architecture native rollback only.
class SnapshotWriter {
public:
    void u8(uint8_t value) { data_.push_back(value); }
    void u32(uint32_t value) {
        for (int i = 0; i < 4; ++i) data_.push_back(uint8_t(value >> (8 * i)));
    }
    void u64(uint64_t value) {
        for (int i = 0; i < 8; ++i) data_.push_back(uint8_t(value >> (8 * i)));
    }
    void boolean(bool value) { u8(value ? 1 : 0); }
    void raw(const void* data, size_t bytes) {
        if (!bytes) return;
        if (!data) throw std::runtime_error("snapshot write from a null pointer");
        const auto* bytes_data = static_cast<const uint8_t*>(data);
        data_.insert(data_.end(), bytes_data, bytes_data + bytes);
    }
    std::vector<uint8_t> finish() { return std::move(data_); }
private:
    std::vector<uint8_t> data_;
};

class SnapshotReader {
public:
    explicit SnapshotReader(const std::vector<uint8_t>& data) : data_(data) {}
    uint8_t u8() {
        need(1);
        return data_[at_++];
    }
    uint32_t u32() {
        need(4);
        uint32_t value = 0;
        for (int i = 0; i < 4; ++i) value |= uint32_t(data_[at_++]) << (8 * i);
        return value;
    }
    uint64_t u64() {
        need(8);
        uint64_t value = 0;
        for (int i = 0; i < 8; ++i) value |= uint64_t(data_[at_++]) << (8 * i);
        return value;
    }
    bool boolean() {
        const uint8_t value = u8();
        if (value > 1) throw std::runtime_error("snapshot boolean is invalid");
        return value != 0;
    }
    void raw(void* data, size_t bytes) {
        need(bytes);
        if (bytes) std::memcpy(data, data_.data() + at_, bytes);
        at_ += bytes;
    }
    void end() const {
        if (at_ != data_.size()) throw std::runtime_error("snapshot has trailing bytes");
    }
private:
    void need(size_t bytes) const {
        if (bytes > data_.size() - at_) throw std::runtime_error("truncated sequence snapshot");
    }
    const std::vector<uint8_t>& data_;
    size_t at_ = 0;
};

} // namespace ps5_native
