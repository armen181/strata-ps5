// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

namespace ps5_native {

struct SuffixDraft {
    std::vector<int32_t> tokens;
    uint32_t match_length = 0;   // suffix length that matched
    uint32_t source_index = 0;   // start of the earlier occurrence
};

// Bounded suffix drafter: find the most recent earlier occurrence of a suffix
// of `committed` and propose the tokens that followed it. It searches only the
// newest `search_window` tokens so drafting cost stays bounded. Returns an
// empty token list when no useful match exists.
SuffixDraft propose_suffix(const std::vector<int32_t>& committed, uint32_t max_tokens,
                           uint32_t max_suffix_length = 8, uint32_t search_window = 4096);

struct DraftVerification {
    uint32_t accepted = 0;
    bool all = false;
};

// Greedy verification. `current` is the logits before the first draft;
// `logits_after(i)` returns the target logits after draft i. A draft is
// accepted only while its ID equals the target argmax at that position.
DraftVerification verify_greedy_drafts(const std::vector<int32_t>& drafts, const float* current,
                                       uint32_t vocabulary,
                                       const std::function<const float*(uint32_t)>& logits_after);

} // namespace ps5_native
