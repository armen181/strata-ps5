// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ps5_native {

// The GGUF byte-level BPE tokenizer, read from the metadata shard itself.
// It keeps the complete token table and merge ranks, so it is independent of
// the reader's 64-item metadata sample.
class Tokenizer {
public:
    static Tokenizer load(const std::string& any_shard);

    std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const;
    std::string decode(const int32_t* tokens, size_t count, bool skip_special = true) const;

    size_t vocabulary() const;
    const std::string& token(int32_t id) const;
    bool is_special(int32_t id) const;
    int32_t eos_token() const;
    const std::string& pre() const;
    const std::string& chat_template() const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
    std::vector<int32_t> bpe(std::string_view piece) const;
};

} // namespace ps5_native
