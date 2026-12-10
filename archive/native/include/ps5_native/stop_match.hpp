// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace ps5_native {

// One occurrence of a configured stop string inside the incremental decoded
// text. `at` is the byte offset where the visible text ends, `length` is the
// matched stop's byte length.
struct StopMatch {
    size_t at = 0;
    size_t length = 0;
    size_t index = 0;   // position in the configured list
    bool found = false;
};

// Earliest complete occurrence among *all* configured stop strings. The old
// loop returned the first configured string that matched anywhere, which made
// the withheld text depend on the order of the list rather than on the stream.
// Ties at the same offset resolve to the longest match, then to the earlier
// entry, so the result is deterministic.
//
// Matching is byte exact, so a multi-byte UTF-8 stop cannot match a partial
// character: the bytes of a complete character are appended together.
StopMatch find_stop(const std::string& text, const std::vector<std::string>& stops);

} // namespace ps5_native
