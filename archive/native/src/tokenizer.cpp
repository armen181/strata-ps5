// SPDX-License-Identifier: MIT
#include "ps5_native/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstring>
#include <queue>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace ps5_native {
namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Header {
    std::vector<uint8_t> bytes;
    size_t at = 0;
    uint32_t u32() {
        require(at + 4 <= bytes.size(), "tokenizer header is truncated");
        uint32_t v;
        std::memcpy(&v, bytes.data() + at, 4);
        at += 4;
        return v;
    }
    uint64_t u64() {
        require(at + 8 <= bytes.size(), "tokenizer header is truncated");
        uint64_t v;
        std::memcpy(&v, bytes.data() + at, 8);
        at += 8;
        return v;
    }
    std::string str() {
        const uint64_t n = u64();
        require(n <= bytes.size() - at, "tokenizer string runs past the header view");
        std::string s(reinterpret_cast<const char*>(bytes.data() + at), size_t(n));
        at += size_t(n);
        return s;
    }
    void skip(uint64_t n) {
        require(n <= bytes.size() - at, "tokenizer metadata runs past the header view");
        at += size_t(n);
    }
};

uint64_t scalar_size(uint32_t type) {
    switch (type) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

void skip_value(Header& h, uint32_t type) {
    if (type == 8) {
        (void)h.str();
        return;
    }
    if (type == 9) {
        const uint32_t elem = h.u32();
        const uint64_t count = h.u64();
        if (elem == 8) {
            for (uint64_t i = 0; i < count; ++i) (void)h.str();
        } else {
            const uint64_t size = scalar_size(elem);
            require(size != 0, "nested tokenizer metadata array");
            h.skip(size * count);
        }
        return;
    }
    const uint64_t size = scalar_size(type);
    require(size != 0, "unknown tokenizer metadata type");
    h.skip(size);
}

std::string utf8(uint32_t code) {
    std::string out;
    if (code < 0x80) {
        out.push_back(char(code));
    } else if (code < 0x800) {
        out.push_back(char(0xc0 | (code >> 6)));
        out.push_back(char(0x80 | (code & 0x3f)));
    } else if (code < 0x10000) {
        out.push_back(char(0xe0 | (code >> 12)));
        out.push_back(char(0x80 | ((code >> 6) & 0x3f)));
        out.push_back(char(0x80 | (code & 0x3f)));
    } else {
        out.push_back(char(0xf0 | (code >> 18)));
        out.push_back(char(0x80 | ((code >> 12) & 0x3f)));
        out.push_back(char(0x80 | ((code >> 6) & 0x3f)));
        out.push_back(char(0x80 | (code & 0x3f)));
    }
    return out;
}

uint32_t decode_utf8(std::string_view text, size_t& at) {
    require(at < text.size(), "tokenizer input is truncated");
    const uint8_t a = uint8_t(text[at]);
    if (a < 0x80) { ++at; return a; }
    unsigned extra;
    uint32_t value;
    if ((a & 0xe0) == 0xc0) { extra = 1; value = a & 0x1f; }
    else if ((a & 0xf0) == 0xe0) { extra = 2; value = a & 0x0f; }
    else if ((a & 0xf8) == 0xf0) { extra = 3; value = a & 0x07; }
    else { ++at; return 0xfffd; }
    if (at + 1 + extra > text.size()) { at = text.size(); return 0xfffd; }
    for (unsigned i = 0; i < extra; ++i) {
        const uint8_t b = uint8_t(text[at + 1 + i]);
        if ((b & 0xc0) != 0x80) { ++at; return 0xfffd; }
        value = (value << 6) | (b & 0x3f);
    }
    at += 1 + extra;
    return value;
}

bool is_space(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x0b || c == 0x0c ||
           c == 0x85 || c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 ||
           c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}
#include "unicode_ranges.inc"

bool in_ranges(uint32_t c, const UnicodeRange* ranges, size_t count) {
    size_t low = 0, high = count;
    while (low < high) {
        const size_t mid = low + (high - low) / 2;
        if (c < ranges[mid].first) high = mid;
        else if (c > ranges[mid].last) low = mid + 1;
        else return true;
    }
    return false;
}

bool is_letter(uint32_t c) { return in_ranges(c, kLetterRanges, kLetterRangeCount); }
bool is_mark(uint32_t c) { return in_ranges(c, kMarkRanges, kMarkRangeCount); }
bool is_number(uint32_t c) { return in_ranges(c, kNumberRanges, kNumberRangeCount); }
const std::array<std::string, 256>& byte_to_unicode() {
    static const std::array<std::string, 256> table = [] {
        std::array<std::string, 256> out;
        bool used[256] = {};
        uint32_t next = 256;
        for (uint32_t b = 0; b < 256; ++b) {
            if ((b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || (b >= 0xae && b <= 0xff)) {
                out[b] = utf8(b);
                used[b] = true;
            }
        }
        for (uint32_t b = 0; b < 256; ++b) {
            if (!used[b]) out[b] = utf8(next++);
        }
        return out;
    }();
    return table;
}

std::unordered_map<uint32_t, uint8_t> unicode_to_byte() {
    std::unordered_map<uint32_t, uint8_t> out;
    const auto& table = byte_to_unicode();
    for (uint32_t b = 0; b < 256; ++b) {
        size_t at = 0;
        out[decode_utf8(table[b], at)] = uint8_t(b);
    }
    return out;
}

struct Piece {
    bool special = false;
    int32_t id = 0;
    std::string text;
};

} // namespace

struct Tokenizer::Impl {
    std::vector<std::string> tokens;
    std::vector<uint32_t> types;
    std::unordered_map<std::string, int32_t> ids;
    std::unordered_map<std::string, int32_t> ranks;
    std::unordered_map<uint32_t, uint8_t> reverse;
    std::string pre, chat_template;
    int32_t eos = -1;
    std::vector<std::pair<std::string, int32_t>> specials;
    std::vector<std::pair<std::string, int32_t>> user_defined;
};

Tokenizer Tokenizer::load(const std::string& any_shard) {
    const int fd = ::open(any_shard.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("tokenizer: cannot open " + any_shard);
    struct stat st {};
    if (fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("tokenizer: fstat failed"); }
    const size_t limit = size_t(std::min<uint64_t>(uint64_t(st.st_size), 32U << 20));
    Header header;
    header.bytes.resize(limit);
    size_t done = 0;
    while (done < limit) {
        const ssize_t n = pread(fd, header.bytes.data() + done, limit - done, off_t(done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        done += size_t(n);
    }
    ::close(fd);
    header.bytes.resize(done);
    require(header.bytes.size() >= 4 && !std::memcmp(header.bytes.data(), "GGUF", 4),
            "tokenizer: not a GGUF file");
    header.at = 4;
    (void)header.u32();
    (void)header.u64();
    const uint64_t count = header.u64();

    auto impl = std::make_shared<Impl>();
    for (uint64_t i = 0; i < count; ++i) {
        const std::string key = header.str();
        const uint32_t type = header.u32();
        if (type == 9) {
            const uint32_t elem = header.u32();
            const uint64_t n = header.u64();
            if ((key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges") && elem == 8) {
                std::vector<std::string> values;
                values.reserve(size_t(n));
                for (uint64_t j = 0; j < n; ++j) values.push_back(header.str());
                if (key == "tokenizer.ggml.tokens") impl->tokens = std::move(values);
                else {
                    for (uint32_t rank = 0; rank < values.size(); ++rank) {
                        const std::string& merge = values[rank];
                        const size_t split = merge.find(' ');
                        if (split == std::string::npos || merge.find(' ', split + 1) != std::string::npos)
                            throw std::runtime_error("tokenizer: malformed merge rule");
                        impl->ranks.emplace(merge.substr(0, split) + '\x1f' + merge.substr(split + 1), int32_t(rank));
                    }
                }
            } else if (key == "tokenizer.ggml.token_type" && (elem == 4 || elem == 5)) {
                impl->types.reserve(size_t(n));
                for (uint64_t j = 0; j < n; ++j) impl->types.push_back(header.u32());
            } else {
                if (elem == 8) {
                    for (uint64_t j = 0; j < n; ++j) (void)header.str();
                } else {
                    const uint64_t size = scalar_size(elem);
                    require(size != 0, "tokenizer: nested metadata array");
                    header.skip(size * n);
                }
            }
        } else if (type == 8) {
            const std::string value = header.str();
            if (key == "tokenizer.ggml.pre") impl->pre = value;
            else if (key == "tokenizer.chat_template") impl->chat_template = value;
        } else {
            if (key == "tokenizer.ggml.eos_token_id" && (type == 4 || type == 5 || type == 10 || type == 11)) {
                // GGUF writers use both U32 and U64 for token IDs. Consume the
                // width the type declares; a four-byte read of a U64 leaves the
                // following metadata field misaligned.
                impl->eos = (type == 10 || type == 11) ? int32_t(header.u64()) : int32_t(header.u32());
            } else {
                skip_value(header, type);
            }
        }
    }
    require(!impl->tokens.empty() && !impl->ranks.empty(), "tokenizer: GGUF has no BPE vocabulary");
    for (uint32_t i = 0; i < impl->tokens.size(); ++i) {
        const auto inserted = impl->ids.emplace(impl->tokens[i], int32_t(i));
        require(inserted.second, "tokenizer: duplicate token string");
        if (i < impl->types.size() && (impl->types[i] == 3 || impl->types[i] == 4)) {
            impl->specials.emplace_back(impl->tokens[i], int32_t(i));
            if (impl->types[i] == 4) impl->user_defined.emplace_back(impl->tokens[i], int32_t(i));
        }
    }
    std::sort(impl->specials.begin(), impl->specials.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    std::sort(impl->user_defined.begin(), impl->user_defined.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    impl->reverse = unicode_to_byte();
    Tokenizer tokenizer;
    tokenizer.impl_ = std::move(impl);
    return tokenizer;
}

size_t Tokenizer::vocabulary() const { return impl_->tokens.size(); }

const std::string& Tokenizer::token(int32_t id) const {
    require(id >= 0 && size_t(id) < impl_->tokens.size(), "tokenizer: token ID outside vocabulary");
    return impl_->tokens[size_t(id)];
}

bool Tokenizer::is_special(int32_t id) const {
    return id >= 0 && size_t(id) < impl_->types.size() && (impl_->types[size_t(id)] == 3 || impl_->types[size_t(id)] == 4);
}

const std::string& Tokenizer::pre() const { return impl_->pre; }
const std::string& Tokenizer::chat_template() const { return impl_->chat_template; }
int32_t Tokenizer::eos_token() const { return impl_->eos; }

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<int32_t> out;
    size_t at = 0;
    auto emit_plain = [&](std::string_view piece) {
        const auto ids = bpe(piece);
        out.insert(out.end(), ids.begin(), ids.end());
    };
    auto match_special = [&](size_t position, bool allow_control, int32_t* id) {
        const auto& list = allow_control ? impl_->specials : impl_->user_defined;
        for (const auto& entry : list) {
            if (position + entry.first.size() <= text.size() &&
                text.compare(position, entry.first.size(), entry.first) == 0) {
                *id = entry.second;
                return entry.first.size();
            }
        }
        return size_t(0);
    };

    while (at < text.size()) {
        int32_t special = -1;
        const size_t matched = match_special(at, parse_special, &special);
        if (matched) {
            out.push_back(special);
            at += matched;
            continue;
        }
        const size_t start = at;
        size_t next = at;
        const uint32_t cp = decode_utf8(text, next);

        // 1. contractions, in the pattern's order.
        if (cp == '\'') {
            size_t length = 0;
            if (next < text.size()) {
                const char a = char(std::tolower((unsigned char)text[next]));
                const char b = next + 1 < text.size() ? char(std::tolower((unsigned char)text[next + 1])) : '\0';
                if (a == 's' || a == 't' || a == 'm' || a == 'd') length = 1;
                else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) length = 2;
            }
            if (length && next + length <= text.size()) {
                at = next + length;
                emit_plain(text.substr(start, at - start));
                continue;
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        {
            size_t i = at;
            const uint32_t first = decode_utf8(text, i);
            const bool optional = !(first == '\r' || first == '\n' || is_letter(first) || is_number(first));
            auto consume_letters = [&](size_t begin, size_t& end) {
                bool any = false;
                end = begin;
                while (end < text.size()) {
                    size_t probe = end;
                    const uint32_t c = decode_utf8(text, probe);
                    if (!is_letter(c) && !is_mark(c)) break;
                    end = probe;
                    any = true;
                }
                return any;
            };
            size_t end = i;
            if (optional && consume_letters(i, end)) {
                at = end;
                emit_plain(text.substr(start, at - start));
                continue;
            }
            if (optional) {
                size_t plain_end = at;
                if (consume_letters(at, plain_end)) {
                    at = plain_end;
                    emit_plain(text.substr(start, at - start));
                    continue;
                }
            } else if (consume_letters(at, end)) {
                at = end;
                emit_plain(text.substr(start, at - start));
                continue;
            }
        }

        // 3. \p{N}
        if (is_number(cp)) {
            at = next;
            emit_plain(text.substr(start, at - start));
            continue;
        }

        // 4. ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        {
            size_t i = at;
            if (cp == ' ') i = next;
            size_t j = i;
            bool any = false;
            while (j < text.size()) {
                int32_t ignored = -1;
                if (match_special(j, parse_special, &ignored)) break;
                size_t probe = j;
                const uint32_t c = decode_utf8(text, probe);
                if (is_space(c) || is_letter(c) || is_mark(c) || is_number(c)) break;
                j = probe;
                any = true;
            }
            if (any) {
                while (j < text.size()) {
                    size_t probe = j;
                    const uint32_t c = decode_utf8(text, probe);
                    if (c != '\r' && c != '\n') break;
                    j = probe;
                }
                at = j;
                emit_plain(text.substr(start, at - start));
                continue;
            }
        }

        // 5/6/7. the whitespace branches.
        if (is_space(cp)) {
            size_t j = at;
            size_t previous = at;
            size_t last_newline_end = size_t(-1);
            while (j < text.size()) {
                size_t probe = j;
                const uint32_t c = decode_utf8(text, probe);
                if (!is_space(c)) break;
                previous = j;
                j = probe;
                if (c == '\r' || c == '\n') last_newline_end = j;
            }
            if (last_newline_end != size_t(-1)) {
                at = last_newline_end;
                emit_plain(text.substr(start, at - start));
                continue;
            }
            if (j == text.size()) {
                at = j;
                emit_plain(text.substr(start, at - start));
                continue;
            }
            if (previous > start) {
                at = previous;
                emit_plain(text.substr(start, at - start));
                continue;
            }
            at = j;
            emit_plain(text.substr(start, at - start));
            continue;
        }

        // A single codepoint that no branch above consumed.
        at = next;
        emit_plain(text.substr(start, at - start));
    }
    return out;
}

std::vector<int32_t> Tokenizer::bpe(std::string_view piece) const {
    const auto& table = byte_to_unicode();
    struct Node {
        std::string text;
        int prev = -1, next = -1;
        bool alive = true;
    };
    std::vector<Node> nodes;
    nodes.reserve(piece.size());
    for (unsigned char byte : piece) nodes.push_back(Node{table[byte], int(nodes.size()) - 1, -1, true});
    for (size_t i = 0; i + 1 < nodes.size(); ++i) nodes[i].next = int(i) + 1;
    if (nodes.empty()) return {};
    const auto rank_of = [&](int left, int right) -> int32_t {
        if (left < 0 || right < 0 || !nodes[size_t(left)].alive || !nodes[size_t(right)].alive)
            return INT32_MAX;
        const auto found = impl_->ranks.find(nodes[size_t(left)].text + '\x1f' + nodes[size_t(right)].text);
        return found == impl_->ranks.end() ? INT32_MAX : found->second;
    };
    struct Merge {
        int32_t rank;
        int left, right;
        bool operator<(const Merge& other) const {
            return rank != other.rank ? rank > other.rank : left > other.left;
        }
    };
    std::priority_queue<Merge> queue;
    for (int i = 0; i + 1 < int(nodes.size()); ++i) {
        const int32_t rank = rank_of(i, i + 1);
        if (rank != INT32_MAX) queue.push({rank, i, i + 1});
    }
    while (!queue.empty()) {
        const Merge merge = queue.top();
        queue.pop();
        if (merge.left < 0 || merge.right < 0 || !nodes[size_t(merge.left)].alive ||
            !nodes[size_t(merge.right)].alive || nodes[size_t(merge.left)].next != merge.right ||
            nodes[size_t(merge.right)].prev != merge.left)
            continue;
        if (rank_of(merge.left, merge.right) != merge.rank) continue;
        Node& left = nodes[size_t(merge.left)];
        Node& right = nodes[size_t(merge.right)];
        left.text += right.text;
        right.alive = false;
        const int after = right.next;
        left.next = after;
        if (after >= 0) nodes[size_t(after)].prev = merge.left;
        if (left.prev >= 0) {
            const int32_t rank = rank_of(left.prev, merge.left);
            if (rank != INT32_MAX) queue.push({rank, left.prev, merge.left});
        }
        if (after >= 0) {
            const int32_t rank = rank_of(merge.left, after);
            if (rank != INT32_MAX) queue.push({rank, merge.left, after});
        }
    }
    std::vector<int32_t> out;
    out.reserve(nodes.size());
    int head = 0;
    while (head < int(nodes.size()) && !nodes[size_t(head)].alive) ++head;
    for (int at = head; at >= 0; at = nodes[size_t(at)].next) {
        const auto found = impl_->ids.find(nodes[size_t(at)].text);
        if (found == impl_->ids.end()) throw std::runtime_error("tokenizer: BPE produced a token outside the vocabulary");
        out.push_back(found->second);
    }
    return out;
}

std::string Tokenizer::decode(const int32_t* tokens, size_t count, bool skip_special) const {
    std::string out;
    for (size_t i = 0; i < count; ++i) {
        const int32_t id = tokens[i];
        require(id >= 0 && size_t(id) < impl_->tokens.size(), "tokenizer: token ID outside vocabulary");
        if (skip_special && is_special(id)) continue;
        const std::string& value = impl_->tokens[size_t(id)];
        size_t at = 0;
        while (at < value.size()) {
            const uint32_t cp = decode_utf8(value, at);
            const auto found = impl_->reverse.find(cp);
            if (found != impl_->reverse.end()) out.push_back(char(found->second));
            else out += utf8(cp);
        }
    }
    return out;
}

} // namespace ps5_native
