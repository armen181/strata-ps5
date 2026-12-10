// SPDX-License-Identifier: MIT
#include "ps5_native/stop_match.hpp"
#include "ps5_native/utf8.hpp"

#include <cstdio>
#include <stdexcept>

namespace {
using namespace ps5_native;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

void earliest_among_strings() {
    // The old engine loop returned the first *configured* string that matched
    // anywhere, so a match far into the text could hide an earlier one.
    const std::string text = "abcdefghij";
    const StopMatch match = find_stop(text, {"hij", "cd"});
    check(match.found, "earliest match not found");
    check(match.at == 2, "earliest match offset differs");
    check(match.length == 2 && match.index == 1, "earliest match identity differs");
    // The reverse order must produce the same offset.
    const StopMatch reversed = find_stop(text, {"cd", "hij"});
    check(reversed.at == 2 && reversed.index == 0, "list order changed the stop offset");
}

void overlapping_and_ties() {
    // Overlapping occurrences: "aba" and "ba" both match at offset 1 in "ababa".
    const StopMatch overlap = find_stop("ababa", {"aba", "ba"});
    check(overlap.found && overlap.at == 0, "overlapping stop offset differs");
    // Same offset: the longest match wins, so the withheld text is shortest.
    const StopMatch tie = find_stop("xxabcd", {"abc", "abcd"});
    check(tie.at == 2 && tie.length == 4, "longest stop at one offset was not chosen");
    // Equal strings keep the earlier list entry, so the result is stable.
    const StopMatch duplicate = find_stop("zzstop", {"stop", "stop"});
    check(duplicate.found && duplicate.index == 0, "duplicate stop entry order changed");
    // Empty entries are ignored rather than matching at offset 0.
    const StopMatch empty = find_stop("text", {"", "ex"});
    check(empty.found && empty.at == 1, "empty stop entry matched");
}

void split_utf8() {
    // A stop string containing a multi-byte character cannot match a partial
    // code point. Feeding the bytes one at a time, the complete prefix length
    // is what a streaming caller may emit.
    // Note: "a\xc3\xa9b" is a trap - a hex escape consumes every following hex
    // digit, so the literals are split to keep the final 'b' a plain character.
    const std::string full = "a\xc3\xa9" "b";   // "aéb"
    const std::string lead = "a\xc3";
    const std::string stop = "\xc3\xa9";
    check(find_stop(lead, {stop}).found == false, "partial UTF-8 stop matched");
    check(find_stop(full, {stop}).found, "complete UTF-8 stop did not match");
    const StopMatch match = find_stop(full, {stop});
    check(match.at == 1 && match.length == 2, "UTF-8 stop offset differs");
    // The visible prefix is valid UTF-8.
    const std::string visible = full.substr(0, match.at);
    check(utf8_complete_prefix(visible) == visible.size(), "visible prefix split a character");
    check(utf8_complete_prefix(lead) == 1, "partial trailing character was reported complete");
    check(utf8_complete_prefix(full.substr(0, 3)) == 3, "complete character was held back");
    // An invalid lead byte is emitted alone instead of stalling the stream.
    check(utf8_complete_prefix("\xff") == 1, "invalid lead byte stalled the stream");
    check(utf8_complete_prefix("\xe2\x82") == 0, "truncated three-byte character was emitted");
}


// Strict per-chunk validation: every emitted chunk must be whole code points on
// its own, because an SSE event or a JSON string is decoded independently and
// the concatenation test the engine already had cannot see a split.
bool strict_utf8(const std::string& text) {
    size_t at = 0;
    while (at < text.size()) {
        const unsigned char lead = static_cast<unsigned char>(text[at]);
        size_t length = 0;
        if (lead < 0x80) length = 1;
        else if ((lead & 0xe0) == 0xc0) length = 2;
        else if ((lead & 0xf0) == 0xe0) length = 3;
        else if ((lead & 0xf8) == 0xf0) length = 4;
        else return false;
        if (at + length > text.size()) return false;
        for (size_t i = 1; i < length; ++i)
            if ((static_cast<unsigned char>(text[at + i]) & 0xc0) != 0x80) return false;
        at += length;
    }
    return true;
}

// The third audit's streaming case: stop "zz" over "€AUDIT_TAIL". The stop
// window is one byte, so the old code released two bytes of the three-byte euro
// sign. Feed the text one byte at a time, as a byte-level tokenizer does, and
// check every chunk with an independent strict decoder.
void stop_window_never_splits_utf8() {
    const std::string text = "\xe2\x82\xac" "AUDIT_TAIL";   // € AUDIT_TAIL
    for (size_t hold : {size_t(1), size_t(2), size_t(3)}) {   // stops of 2, 3, 4 bytes
        std::string emitted;
        size_t sent = 0;
        for (size_t end = 1; end <= text.size(); ++end) {
            const std::string visible = text.substr(0, end);
            const size_t limit = utf8_releasable(visible, hold);
            check(limit >= sent, "release point moved backwards");
            const std::string chunk = visible.substr(sent, limit - sent);
            check(strict_utf8(chunk), "a streamed chunk is not valid UTF-8 on its own");
            emitted += chunk;
            sent = limit;
        }
        // The hold is released when the request ends, as the engine's final
        // flush does; the text ends on a character boundary here.
        const size_t limit = utf8_complete_prefix(text);
        const std::string tail = text.substr(sent, limit - sent);
        check(strict_utf8(tail), "the final chunk is not valid UTF-8");
        emitted += tail;
        check(emitted == text, "streamed text differs from the source");
        // A one-byte hold may release the whole character only once the next
        // byte exists; it must never release part of it.
        check(utf8_releasable("\xe2\x82\xac", hold) == 0,
              "a complete character was withheld from the end");
    }
}
void no_match() {
    check(!find_stop("", {"x"}).found, "empty text produced a match");
    check(!find_stop("abc", {}).found, "empty stop list produced a match");
    check(!find_stop("abc", {"x", "y"}).found, "absent stop produced a match");
}
} // namespace

int main() {
    try {
        earliest_among_strings();
        overlapping_and_ties();
        split_utf8();
        stop_window_never_splits_utf8();
        no_match();
        std::printf("{\"schema\":\"strata-native-stop-match-v1\",\"status\":\"ok\","
                    "\"cases\":5,\"earliest\":true,\"longest_tie\":true,\"utf8\":true,"
                    "\"stop_window_utf8\":true}\n");
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"schema\":\"strata-native-stop-match-v1\",\"status\":\"error\","
                    "\"error\":\"%s\"}\n", error.what());
        return 1;
    }
}
