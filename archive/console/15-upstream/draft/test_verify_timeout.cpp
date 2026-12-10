// test_verify_timeout.cpp (strata-ps5, 1 Dec 2026): host test of ps5_verify_timeout.inc (patch verify-timeout,
// up_draft.py). No GPU: the stream query and the store fence are stubs.
//
//   c++ -O2 -std=c++20 -Wall -Wextra -o /tmp/test_verify_timeout test_verify_timeout.cpp && /tmp/test_verify_timeout
//   STRATA_VERIFY_TIMEOUT_S=30 /tmp/test_verify_timeout 30
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

using cudaStream_t = struct FakeStream*;
static int g_queries = 0;
static int cudaStreamQuery(cudaStream_t) { ++g_queries; return 0; }
static int g_fences = 0;
#define strata_store_fence() (++g_fences)

#include "ps5_verify_timeout.inc"

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main(int argc, char** argv) {
    const int64_t s = argc > 1 ? std::atoll(argv[1]) : 20;   // the timeout this run expects (the variable's value)
    const double tmo = (double) s * 1000.0;
    CHECK(ps5_verify_timeout_ms() == s * 1000);
    alignas(64) uint32_t fa = 7, fb = 6, fl = 1;
    FakeStream* st = reinterpret_cast<FakeStream*>(&fa);
    int dummy = 0;
    // before the timeout: go on, nothing stored, no query
    CHECK(ps5_verify_wait_on(tmo - 1.0, &dummy, 100, 7, {&fa, &fb, &fl}, st));
    CHECK(g_queries == 0 && g_fences == 0);
    // the first call past it: the flags at >= prev stored again (values unchanged), one query, and the wait goes on
    CHECK(ps5_verify_wait_on(tmo + 1.0, &dummy, 100, 7, {&fa, &fb, &fl}, st));
    CHECK(fa == 7 && fb == 6 && fl == 1);
    CHECK(g_queries == 1 && g_fences == 1);
    // the same stall: 5 s more, then it gives up; nothing is published twice
    CHECK(ps5_verify_wait_on(tmo + 4999.0, &dummy, 100, 7, {&fa, &fb, &fl}, st));
    CHECK(!ps5_verify_wait_on(tmo + 5001.0, &dummy, 100, 7, {&fa, &fb, &fl}, st));
    CHECK(g_queries == 1);
    // a new stall (another start time) is published again
    CHECK(ps5_verify_wait_on(tmo + 1.0, &dummy, 200, 7, {&fa, &fb, &fl}, st));
    CHECK(g_queries == 2);
    // another waiter with the same start time is its own stall
    int other = 0;
    CHECK(ps5_verify_wait_on(tmo + 1.0, &other, 200, 7, {&fa, &fb, &fl}, nullptr));
    CHECK(g_queries == 2 && g_fences == 3);   // (no stream: no query)
    // prev 0 (the first layer): nothing is stored, the grace still applies
    CHECK(ps5_verify_wait_on(tmo + 1.0, &dummy, 300, 0, {&fa, &fb, &fl}, st));
    CHECK(!ps5_verify_wait_on(tmo + 6000.0, &dummy, 300, 0, {&fa, &fb, &fl}, st));
    if (failed) { std::fprintf(stderr, "test_verify_timeout: %d failed\n", failed); return 1; }
    std::printf("test_verify_timeout: ok (timeout %lld s)\n", (long long) s);
    return 0;
}
