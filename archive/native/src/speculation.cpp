// SPDX-License-Identifier: MIT
#include "ps5_native/speculation.hpp"

#include <algorithm>
#include <stdexcept>

namespace ps5_native {
SuffixDraft propose_suffix(const std::vector<int32_t>& committed, uint32_t max_tokens,
                           uint32_t max_suffix_length, uint32_t search_window) {
    SuffixDraft draft;
    const size_t n = committed.size();
    if (n < 2 || !max_tokens || max_suffix_length < 2 || !search_window) return draft;
    const size_t first = n > size_t(search_window) ? n - search_window : 0;
    const uint32_t longest = uint32_t(std::min<size_t>({size_t(max_suffix_length), n - 1, 64}));
    for (uint32_t length = longest; length >= 2; --length) {
        const size_t suffix = n - length;
        // Most recent earlier occurrence wins, so repeated text drafts locally.
        size_t start = suffix;
        while (start > first) {
            --start;
            if (start + length >= n) continue;
            bool same = true;
            for (uint32_t i = 0; i < length; ++i)
                if (committed[start + i] != committed[suffix + i]) { same = false; break; }
            if (!same) continue;
            const size_t continuation = start + length;
            const size_t available = n - continuation;
            const size_t take = std::min<size_t>(max_tokens, available);
            if (!take) continue;
            draft.tokens.assign(committed.begin() + ptrdiff_t(continuation),
                                committed.begin() + ptrdiff_t(continuation + take));
            draft.match_length = length;
            draft.source_index = uint32_t(start);
            return draft;
        }
    }
    return draft;
}

DraftVerification verify_greedy_drafts(const std::vector<int32_t>& drafts, const float* current,
                                       uint32_t vocabulary,
                                       const std::function<const float*(uint32_t)>& logits_after) {
    DraftVerification result;
    if (!current || !vocabulary || !logits_after)
        throw std::runtime_error("invalid greedy draft verification arguments");
    const auto argmax = [vocabulary](const float* logits) {
        int32_t best = 0;
        for (uint32_t i = 1; i < vocabulary; ++i)
            if (logits[i] > logits[best]) best = int32_t(i);
        return best;
    };
    for (size_t i = 0; i < drafts.size(); ++i) {
        const float* logits = i == 0 ? current : logits_after(uint32_t(i - 1));
        if (!logits) throw std::runtime_error("missing verification logits");
        if (argmax(logits) != drafts[i]) return result;
        ++result.accepted;
    }
    result.all = true;
    return result;
}
} // namespace ps5_native
