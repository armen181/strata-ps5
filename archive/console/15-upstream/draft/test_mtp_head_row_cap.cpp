// test_mtp_head_row_cap.cpp (strata-ps5, 1 Dec 2026): host test of ps5_mtp_head_row_cap.inc (patch mtp-head-buf,
// up_draft.py), the cases of upstream 0e091d4f9's mtp_head_rule_test. No GPU.
//
//   c++ -O2 -std=c++20 -Wall -Wextra -o /tmp/test_mtp_head_row_cap test_mtp_head_row_cap.cpp && /tmp/test_mtp_head_row_cap
#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ps5_mtp_head_row_cap.inc"

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    const int64_t n = 2560;
    const int64_t iq4_xs = n / 256 * 136, q4_0 = n / 32 * 18, q6_k = n / 256 * 210, q8_0 = n / 32 * 34;
    CHECK(iq4_xs == 1360 && q4_0 == 1440 && q6_k == 2100 && q8_0 == 2720);
    CHECK(ps5_mtp_head_row_cap(iq4_xs, n, true) == q4_0);              // the IQ2_XS head under --mtp-q4 head|all (xI4n)
    CHECK(ps5_mtp_head_row_cap(iq4_xs, n, false) == iq4_xs);           // --mtp-q4 off: as before
    CHECK(ps5_mtp_head_row_cap(q6_k, n, true) == q6_k);                // IQ3_S's Q6_K head: as before
    CHECK(ps5_mtp_head_row_cap(q8_0, n, true) == q8_0);
    CHECK(ps5_mtp_head_row_cap(q4_0, n, true) == q4_0);
    CHECK(ps5_mtp_head_row_cap(iq4_xs, 2564, true) == iq4_xs);         // no Q4_0 row for an n_embd that is no multiple of 32
    CHECK(ps5_mtp_head_row_cap(iq4_xs, 0, true) == iq4_xs);            // (bind_bytes before load: no geometry)
    // a subset of 32,768 ids (arithmetic only): 2.5 MiB more than the head's own rows
    CHECK(32768 * (ps5_mtp_head_row_cap(iq4_xs, n, true) - iq4_xs) == 32768 * 80);
    if (failed) { std::fprintf(stderr, "test_mtp_head_row_cap: %d failed\n", failed); return 1; }
    std::printf("test_mtp_head_row_cap: ok\n");
    return 0;
}
