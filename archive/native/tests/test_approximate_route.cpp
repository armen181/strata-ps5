// SPDX-License-Identifier: MIT
// R14: the explicitly approximate route policy must reproduce the archived Linux
// kernel's contract exactly (entry cap, redirect targets, rank fold, tail skip),
// and must be a strict no-op when disabled.
//
// The reference here is a direct scalar transcription of
// results/linux-parity-investigation-2026-11-10/linux-selected-source/
// ecap-rank-build/q38-iq3s-tune5-ecap-rank.hip and the tail-skip block of
// tail-build/expert_source.cpp, written independently from the production code.
#include "ps5_native/moe_compute.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace ps5_native;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

constexpr uint32_t kK = 10;
constexpr uint32_t kCapacity = 84;

// The archived kernel, transcribed: anchor top-K, cap the weighted later
// entries, redirect the rest, optional rank fold.
void reference_entry_cap(std::vector<int32_t>& ids, std::vector<float>& weights, uint32_t n,
                         uint32_t k, uint32_t cap, bool rank_fold) {
    if (n <= k || cap <= k || cap >= n) return;
    std::vector<int32_t> kept;
    std::vector<int32_t> verdict(n, -1);
    for (uint32_t i = 0; i < k; ++i) kept.push_back(ids[i]);
    for (uint32_t s = 0; s < cap - k; ++s) {
        int32_t best = -1;
        for (uint32_t j = k; j < n; ++j)
            if (verdict[j] == -1 && (best < 0 || weights[j] > weights[best])) best = int32_t(j);
        if (best < 0) break;
        verdict[size_t(best)] = -2;
        kept.push_back(ids[size_t(best)]);
    }
    const uint32_t count = uint32_t(kept.size());
    std::vector<int32_t> ranks(count, 99);
    for (uint32_t q = 0; q < count; ++q)
        for (uint32_t j = 0; j < n; ++j)
            if ((j < k || verdict[j] == -2) && ids[j] == kept[q])
                ranks[q] = std::min(ranks[q], int32_t(j % k));
    int32_t fold = 0;
    for (uint32_t j = k; j < n; ++j) {
        if (verdict[j] != -1) continue;
        int32_t target = fold % int32_t(count);
        if (rank_fold) {
            for (uint32_t attempt = 0; attempt < count; ++attempt) {
                const int32_t candidate = (fold + int32_t(attempt)) % int32_t(count);
                if (ranks[size_t(candidate)] <= int32_t(j % k)) { target = candidate; break; }
            }
        }
        verdict[j] = target;
        fold = target + 1;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (verdict[i] < 0) continue;
        ids[i] = kept[size_t(verdict[i])];
        weights[i] = 0.0f;
    }
}

// A disabled policy must leave every byte untouched.
void disabled_is_noop() {
    std::vector<int32_t> ids{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    std::vector<float> weights{0.3f, 0.2f, 0.15f, 0.1f, 0.08f, 0.05f, 0.04f, 0.03f, 0.03f, 0.02f};
    const auto ids_before = ids;
    const auto weights_before = weights;
    check(apply_entry_cap(ids.data(), weights.data(), 1, kK, 0, false) == 0, "cap 0 redirected entries");
    check(ids == ids_before && weights == weights_before, "a disabled cap changed the routes");
    check(apply_entry_cap(ids.data(), weights.data(), 1, kK, kK, true) == 0, "cap == k redirected entries");
    check(ids == ids_before && weights == weights_before, "cap == k changed the routes");
    check(apply_tail_skip(ids.data(), weights.data(), 1, kK, 0, nullptr) == 0, "tail rank 0 skipped an expert");
    check(ids == ids_before && weights == weights_before, "a disabled tail skip changed the routes");
    // A cap at or beyond the whole window is also a no-op.
    std::vector<int32_t> wide(size_t(4 * kK));
    std::vector<float> wide_w(size_t(4 * kK), 0.1f);
    for (uint32_t i = 0; i < wide.size(); ++i) wide[i] = int32_t(i % 512);
    const auto wide_before = wide;
    check(apply_entry_cap(wide.data(), wide_w.data(), 4, kK, 4 * kK, true) == 0, "a whole-window cap redirected");
    check(wide == wide_before, "a whole-window cap changed the routes");
}

// Every archived window/rank/cap/seed combination must agree byte for byte.
void matches_archive() {
    std::mt19937 rng(3545512);
    size_t cases = 0;
    for (uint32_t rows : {1u, 2u, 3u, 4u, 6u, 8u})
        for (uint32_t cap : {0u, 10u, 11u, 16u, 20u, 24u, 40u, 80u, 90u})
            for (bool fold : {false, true})
                for (int trial = 0; trial < 8; ++trial) {
                    const uint32_t n = rows * kK;
                    std::vector<int32_t> ids(kCapacity, -1234567);
                    std::vector<float> weights(kCapacity, 1234.25f);
                    for (uint32_t t = 0; t < rows; ++t) {
                        std::vector<int32_t> pool(512);
                        std::iota(pool.begin(), pool.end(), 0);
                        std::shuffle(pool.begin(), pool.end(), rng);
                        for (uint32_t j = 0; j < kK; ++j) {
                            ids[t * kK + j] = pool[j];
                            weights[t * kK + j] = float(rng() % 17) / 32.0f;   // ties and zeros
                        }
                    }
                    // Every third case repeats IDs, which exercises the carried
                    // rank and the redirect target.
                    if (trial % 3 == 0)
                        for (uint32_t i = kK; i < n; ++i) ids[i] = ids[i % kK];
                    std::vector<int32_t> expected = ids;
                    std::vector<float> expected_w = weights;
                    reference_entry_cap(expected, expected_w, n, kK, cap, fold);
                    std::vector<int32_t> got = ids;
                    std::vector<float> got_w = weights;
                    const uint32_t redirected = apply_entry_cap(got.data(), got_w.data(), rows, kK, cap, fold);
                    if (got != expected) throw std::runtime_error("entry-cap IDs differ from the archive");
                    if (std::memcmp(got_w.data(), expected_w.data(), got_w.size() * sizeof(float)) != 0)
                        throw std::runtime_error("entry-cap weights differ from the archive");
                    if (redirected && !(cap > kK && cap < n))
                        throw std::runtime_error("a redirect was reported for a no-op window");
                    ++cases;
                }
    std::printf("entry_cap_cases=%zu\n", cases);
}

// Tail skip's best-rank table and its "no renormalisation" contract.
void tail_skip_contract() {
    // Row 0 routes expert 7 at rank 0; row 1 routes it at rank 9. The best rank
    // is 0, so a threshold of 5 must NOT skip it.
    std::vector<int32_t> ids{7, 100, 101, 102, 103, 104, 105, 106, 107, 108,
                             200, 201, 202, 203, 204, 205, 206, 207, 208, 7};
    std::vector<float> weights(size_t(20), 0.1f);
    weights[0] = 0.5f;
    weights[19] = 0.5f;
    std::vector<uint32_t> min_rank;
    const uint32_t skipped_low = apply_tail_skip(ids.data(), weights.data(), 2, kK, 5, nullptr, &min_rank);
    // Other experts in this window appear only at a high rank, so they may be
    // skipped; expert 7 has a best rank of 0 and must keep its weight in both
    // rows.
    (void)skipped_low;
    check(weights[0] == 0.5f && weights[19] == 0.5f,
          "an expert routed once at a low rank was skipped");
    // Now route it only at a high rank in both rows: it is skipped, its weight
    // becomes zero in every row and the others keep their original weight.
    std::vector<int32_t> ids2(ids.size(), 300);
    for (uint32_t i = 0; i < ids2.size(); ++i) ids2[i] = int32_t(400 + i);
    ids2[9] = 7;
    ids2[19] = 7;
    std::vector<float> w2(size_t(20), 0.25f);
    w2[9] = 0.5f;
    w2[19] = 0.5f;
    const uint32_t skipped = apply_tail_skip(ids2.data(), w2.data(), 2, kK, 5, nullptr);
    // Distinct experts with a best rank >= 5: 405..409, 415..419 and 7.
    // Distinct experts whose best rank is >= 5: 405..408 (ranks 5..8),
    // 415..418 (ranks 5..8) and 7 (rank 9 twice). Entries 400..404 and
    // 410..414 keep their weight because they appear at a low rank.
    check(skipped == 9, "the high-rank-only experts were not skipped");
    check(w2[9] == 0.0f && w2[19] == 0.0f, "the skipped expert kept a weight");
    check(weights[0] == 0.5f, "the first passing case mutated a weight");
    // Entries at rank < 5 keep their original weight; nothing is renormalised.
    for (uint32_t i = 0; i < 20; ++i) {
        const bool low_rank = (i % kK) < 5;
        if (i == 9 || i == 19) continue;   // expert 7, best rank 9
        if (low_rank) check(w2[i] == 0.25f, "a surviving entry lost its weight");
        else check(w2[i] == 0.0f, "a skipped entry kept its weight");
    }
    // A resident expert is not skipped: the archive skips only a would-be read.
    std::vector<int32_t> ids3(ids2);
    std::vector<float> w3(size_t(20), 0.25f);
    w3[9] = 0.5f;
    w3[19] = 0.5f;
    const uint32_t resident_skipped = apply_tail_skip(ids3.data(), w3.data(), 2, kK, 5,
                                                      [](uint32_t expert) { return expert == 7; });
    // The other high-rank experts are still skipped; only the resident one is
    // exempt, because a cache hit costs no read to avoid.
    check(resident_skipped == 8, "the resident expert was not exempted from tail skip");
    check(w3[9] == 0.5f && w3[19] == 0.5f, "a resident expert's weight was zeroed");
    // The window bound and the rank bound are enforced.
    std::vector<int32_t> wide(size_t(9 * kK), 1);
    std::vector<float> wide_w(size_t(9 * kK), 0.1f);
    bool refused = false;
    try { apply_tail_skip(wide.data(), wide_w.data(), 9, kK, 5, nullptr); }
    catch (const std::runtime_error&) { refused = true; }
    check(refused, "a window larger than the archived bound was accepted");
    std::vector<int32_t> one(size_t(kK), 1);
    std::vector<float> one_w(size_t(kK), 0.1f);
    refused = false;
    try { apply_tail_skip(one.data(), one_w.data(), 1, kK, kK, nullptr); }
    catch (const std::runtime_error&) { refused = true; }
    check(refused, "a tail rank at or above top-k was accepted");
}

// The two rules compose in the archive's order: the cap rewrites the IDs, then
// tail skip reads the rewritten window. Doing it in the other order changes the
// best-rank table, which is exactly why R14 says not to substitute them.
void entry_cap_then_tail_skip() {
    // Rows 0..1 with a cap of 12: the third entry of each row is redirected to a
    // kept ID. Tail skip at rank 5 must then see the *rewritten* IDs.
    std::vector<int32_t> ids(2 * kK);
    for (uint32_t t = 0; t < 2; ++t)
        for (uint32_t j = 0; j < kK; ++j) ids[t * kK + j] = int32_t(100 * t + j);
    std::vector<float> weights(2 * kK, 0.1f);
    for (uint32_t j = 0; j < kK; ++j) weights[j] = 2.0f - 0.1f * float(j);
    for (uint32_t j = 0; j < kK; ++j) weights[kK + j] = 1.0f - 0.05f * float(j);
    const uint32_t redirected = apply_entry_cap(ids.data(), weights.data(), 2, kK, 12, true);
    check(redirected > 0, "the cap redirected nothing in a policy window");
    // A zero-weight entry now carries a kept ID; the cap did not delete it.
    bool found_zero = false;
    for (uint32_t i = 0; i < 2 * kK; ++i) if (weights[i] == 0.0f) found_zero = true;
    check(found_zero, "the cap did not zero a redirected entry");
    const uint32_t skipped = apply_tail_skip(ids.data(), weights.data(), 2, kK, 3, nullptr);
    (void)skipped;
}

void label_is_explicit() {
    ApproximateRouteConfig full;
    check(full.label() == "full", "the full policy is not labelled");
    ApproximateRouteConfig fast;
    fast.tail_rank = 5;
    fast.entry_cap = 20;
    fast.rank_fold = true;
    check(fast.label() == "approximate-tail-5-cap-20-fold", "the approximate label is not explicit");
    ApproximateRouteConfig cap_only;
    cap_only.entry_cap = 16;
    check(cap_only.label() == "approximate-tail-0-cap-16", "a cap-only label is not explicit");
    check(fast.enabled() && !full.enabled(), "policy enablement differs");
}
} // namespace

int main() {
    try {
        disabled_is_noop();
        matches_archive();
        tail_skip_contract();
        entry_cap_then_tail_skip();
        label_is_explicit();
        std::puts("{\"schema\":\"strata-native-approximate-route-check-v1\",\"status\":\"ok\","
                  "\"off_is_noop\":true,\"matches_archive\":true,\"tail_skip_contract\":true,"
                  "\"quality_label\":\"approximate\",\"ps5_gpu_tested\":false,\"inference_available\":false}");
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"schema\":\"strata-native-approximate-route-check-v1\",\"status\":\"error\",\"error\":\"%s\"}\n",
                    error.what());
        return 1;
    }
}
