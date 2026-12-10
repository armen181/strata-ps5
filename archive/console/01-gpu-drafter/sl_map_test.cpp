// sl_map_test.cpp - host check of the shortlist's id-map update (round-2 spec 01, STRATA_PS5_MTP_SL).
//
//   g++ -std=c++20 -O2 -Wall -Wextra sl_map_test.cpp -o sl_map_test && ./sl_map_test
//
// It compiles the same sl_helper.inc that mtp_draft_patch.py inserts into mtp.cpp, with tiny stubs for the
// device calls, and checks:
//   1. a round adds its committed tokens to the free slots (once, in order), and the map + inverse map agree;
//   2. a new request resets the slots and takes the prompt's most recent tokens first;
//   3. a slot already holding a token is skipped (no duplicate in the candidate list);
//   4. a full slot set accepts nothing more and logs once;
//   5. a drafter whose map is not the shortlist's (--batch-mtp) is left alone by ps5_sl_note.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// The names mtp.cpp gets from cuda_runtime.h, stubbed for the host: the update logic is what this test checks.
using cudaError_t = int;
using cudaStream_t = void*;
static constexpr cudaError_t cudaSuccess = 0;
static constexpr int cudaMemcpyHostToDevice = 1;
static cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, int, cudaStream_t) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}

#include "sl_helper.inc"

namespace ps5sl {
bool map_scatter(const int32_t* map, int32_t* inv, int base, int from, int to, void*) {
    for (int s = from; s < to; ++s)
        if (map[base + s] >= 0 && inv != nullptr) inv[map[base + s]] = base + s;
    return true;
}
bool map_clear(int32_t* map, int32_t* inv, int base, int from, int to, void*) {
    for (int s = from; s < to; ++s) {
        const int32_t id = map[base + s];
        if (id >= 0 && inv != nullptr) inv[id] = -1;
        map[base + s] = -1;
    }
    return true;
}
}  // namespace ps5sl

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("  FAIL line %d: %s\n", __LINE__, #cond); ++failures; } } while (0)

int main() {
    // A 16-token vocabulary; the "shortlist" is {0, 1}; three context slots.
    int32_t map[5] = {0, 1, -1, -1, -1};
    int32_t inv[16];
    std::fill(inv, inv + 16, -1);
    inv[0] = 0;
    inv[1] = 1;
    int32_t stage[3] = {};

    g_ps5_sl.on = true;
    g_ps5_sl.map = map;
    g_ps5_sl.n_s = 2;
    g_ps5_sl.cap_c = 3;
    g_ps5_sl.n_c = 0;
    g_ps5_sl.member.assign(16, 0);
    g_ps5_sl.member[0] = g_ps5_sl.member[1] = 1;
    g_ps5_sl.h_stage = stage;

    // 1. this round committed 2, 3, 2 (the duplicate and the shortlist id are skipped)
    const int32_t toks[] = {2, 3, 2};
    CHECK(ps5_sl_note(toks, 3, map, inv, 16, nullptr));
    CHECK(g_ps5_sl.n_c == 2);
    CHECK(map[2] == 2 && map[3] == 3 && map[4] == -1);
    CHECK(inv[2] == 2 && inv[3] == 3);
    std::printf("round: slots %d, map [%d %d %d]\n", g_ps5_sl.n_c, map[2], map[3], map[4]);

    // 2. a new request (prompt 9 8 7, most recent first) resets the slots and takes 7, 8; 9 is the third slot
    const int64_t prompt[] = {9, 8, 7};
    ps5_mtp_sl_context(prompt, 3);
    CHECK(ps5_sl_note(toks, 0, map, inv, 16, nullptr));
    CHECK(g_ps5_sl.n_c == 3);
    CHECK(inv[2] == -1 && inv[3] == -1);   // the old slots are cleared, both ways
    CHECK(map[2] == 7 && map[3] == 8 && map[4] == 9);
    CHECK(inv[7] == 2 && inv[8] == 3 && inv[9] == 4);
    std::printf("request: slots %d, map [%d %d %d]\n", g_ps5_sl.n_c, map[2], map[3], map[4]);

    // 3. full: nothing more is added, and no duplicate is created
    const int32_t more[] = {5, 6};
    CHECK(ps5_sl_note(more, 2, map, inv, 16, nullptr));
    CHECK(g_ps5_sl.n_c == 3);
    CHECK(inv[5] == -1 && inv[6] == -1);
    CHECK(g_ps5_sl.full_logged);

    // 4. another drafter's map (a --batch-mtp slot) is untouched
    int32_t other[5] = {-1, -1, -1, -1, -1};
    g_ps5_sl.reset = true;   // even a pending reset must not run for another map
    CHECK(ps5_sl_note(toks, 1, other, inv, 16, nullptr));
    CHECK(other[0] == -1 && g_ps5_sl.n_c == 3);

    std::printf("shortlist map test: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
