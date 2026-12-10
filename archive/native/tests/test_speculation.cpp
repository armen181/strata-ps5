// SPDX-License-Identifier: MIT
#include "ps5_native/speculation.hpp"
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using namespace ps5_native;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void test_repeat() {
    const std::vector<int32_t> tokens{5, 6, 7, 8, 5, 6};
    const auto draft = propose_suffix(tokens, 2);
    check(draft.match_length == 2, "wrong suffix match length");
    check(draft.source_index == 0, "wrong suffix source");
    check(draft.tokens.size() == 2 && draft.tokens[0] == 7 && draft.tokens[1] == 8,
          "wrong suffix continuation");
}
void test_longest() {
    const std::vector<int32_t> tokens{9, 1, 2, 3, 4, 9, 1, 2, 3, 4};
    const auto draft = propose_suffix(tokens, 3);
    check(draft.match_length == 5, "longest suffix was not preferred");
    check(draft.tokens.size() == 3 && draft.tokens[0] == 9 && draft.tokens[1] == 1,
          "wrong continuation after longest match");
}
void test_bounded_and_empty() {
    std::vector<int32_t> tokens;
    for (int i = 0; i < 10000; ++i) tokens.push_back(i);
    const auto none = propose_suffix(tokens, 4);
    check(none.tokens.empty(), "unique sequence produced a draft");
    const std::vector<int32_t> two{1, 2, 1};
    const auto draft = propose_suffix(two, 4);
    check(draft.tokens.empty(), "draft appeared without a two-token suffix match");
    check(propose_suffix({}, 4).tokens.empty(), "empty sequence produced a draft");
    check(propose_suffix({1, 2, 3}, 0).tokens.empty(), "zero draft budget produced a draft");
}
void test_verification() {
    const std::vector<float> first{0.1f, 2.0f, 0.0f, 0.0f};      // argmax 1
    const std::vector<float> second{0.0f, 0.0f, 3.0f, 0.0f};     // argmax 2
    auto after = [&](uint32_t index) { return index == 0 ? second.data() : nullptr; };
    auto all = verify_greedy_drafts({1, 2}, first.data(), 4, after);
    check(all.all && all.accepted == 2, "matching drafts were not accepted");
    auto partial = verify_greedy_drafts({1, 0, 2}, first.data(), 4, after);
    check(!partial.all && partial.accepted == 1, "mismatching draft was accepted");
    auto none = verify_greedy_drafts({3}, first.data(), 4, after);
    check(!none.all && none.accepted == 0, "wrong first draft was accepted");
    check(verify_greedy_drafts({}, first.data(), 4, after).all, "empty draft set failed");
}
}
int main() {
    try {
        test_repeat();
        test_longest();
        test_bounded_and_empty();
        test_verification();
        std::puts("{\"schema\":\"strata-native-suffix-drafter-v1\",\"status\":\"ok\"}");
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"schema\":\"strata-native-suffix-drafter-v1\",\"status\":\"error\",\"error\":\"%s\"}\n",
                    error.what());
        return 1;
    }
}
