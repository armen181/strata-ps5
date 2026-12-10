// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <string>

namespace ps5_native {

// Number of leading bytes that form whole UTF-8 code points. A tokenizer can
// split a multi-byte character across two tokens, so a streaming caller must
// hold the trailing partial character until the next token completes it.
// Invalid lead bytes are emitted on their own so a malformed stream cannot
// stall the output forever.
inline size_t utf8_complete_prefix(const std::string& text) {
    size_t at = 0;
    while (at < text.size()) {
        const unsigned char lead = static_cast<unsigned char>(text[at]);
        size_t length = 1;
        if (lead < 0x80) length = 1;
        else if ((lead & 0xe0) == 0xc0) length = 2;
        else if ((lead & 0xf0) == 0xe0) length = 3;
        else if ((lead & 0xf8) == 0xf0) length = 4;
        if (at + length > text.size()) return at;
        at += length;
    }
    return at;
}

// The largest index at or below `limit` that is a code-point boundary. A stop
// window is measured in BYTES, so subtracting it from a character boundary can
// land inside a multi-byte character; streaming consumers that serialize each
// chunk (SSE, JSON) need every chunk to be valid UTF-8 on its own, not only the
// concatenation.
inline size_t utf8_boundary_at_or_below(const std::string& text, size_t limit) {
    size_t at = utf8_complete_prefix(text);
    if (limit < at) at = limit;
    // 0b10xxxxxx is a continuation byte, never the start of a character.
    while (at > 0 && at < text.size() &&
           (static_cast<unsigned char>(text[at]) & 0xc0) == 0x80) --at;
    return at;
}

// Bytes of `text` a streaming caller may release now: whole code points, minus
// a `hold_bytes` window kept back for a stop string that may start inside it.
// The window is a byte count, so the subtraction is rounded down to a character
// boundary; every returned chunk is therefore valid UTF-8 on its own.
inline size_t utf8_releasable(const std::string& text, size_t hold_bytes) {
    const size_t complete = utf8_complete_prefix(text);
    return utf8_boundary_at_or_below(text, complete > hold_bytes ? complete - hold_bytes : 0);
}

} // namespace ps5_native
