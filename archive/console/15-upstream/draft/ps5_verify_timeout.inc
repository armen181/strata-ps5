// ---- strata-ps5 r42 verify-timeout (1 Dec 2026; 15-upstream/up_draft.py), ported from upstream Strata 53f59c064 (#5718).
// STRATA_VERIFY_TIMEOUT_S=N: how long a verify window waits for the GPU to reach a layer before it gives up (default 20 s,
// as before; upstream's HIP default is 30). Before it gives up, once per stall, the host flags already raised (A, B and
// the PLE/service flag) are written again behind a full fence and the stream is queried, and the wait gets 5 s more: a
// GPU held up by memory reclaim, or a host write it has not seen yet, then goes on instead of ending the engine. Upstream
// stores each flag again; here a compare-and-swap with the value read stores it only while it is unchanged, so a flag a
// host function raises meanwhile is never lowered. No output changes: only how long a stalled window waits.
namespace {
int64_t ps5_verify_timeout_ms() {
    static const int64_t ms = [] {
        const char* e = std::getenv("STRATA_VERIFY_TIMEOUT_S");
        const long long s = e != nullptr && e[0] != '\0' ? std::atoll(e) : 0;
        const long long use = s > 0 && s <= 86400 ? s : 20;
        if (use != 20)
            std::fprintf(stderr, "strata verify: STRATA_VERIFY_TIMEOUT_S=%lld: a window waits up to %lld s for the GPU "
                                 "(then its flags are published again and it waits 5 s more)\n", use, use);
        return (int64_t) use * 1000;
    }();
    return ms;
}
// True while a wait without progress for `waited_ms` may go on. Past the timeout, once per stall (`who` and `since`
// name it): the flags in `flags` that hold at least `prev` are stored again, the stream is queried, and 5 s more follow.
bool ps5_verify_wait_on(double waited_ms, const void* who, int64_t since, uint32_t prev,
                        std::initializer_list<uint32_t*> flags, cudaStream_t stream) {
    const int64_t tmo = ps5_verify_timeout_ms();
    if (waited_ms <= (double) tmo) return true;
    static thread_local const void* rep_who = nullptr;
    static thread_local int64_t rep_since = 0;
    if (rep_who == who && rep_since == since) return waited_ms <= (double) (tmo + 5000);
    rep_who = who;
    rep_since = since;
    int stored = 0;
    for (uint32_t* f : flags) {
        if (f == nullptr || prev == 0) continue;
#if defined(_WIN32)
        const uint32_t v = *(volatile uint32_t*) f;
        if (v >= prev) { *(volatile uint32_t*) f = v; ++stored; }
#else
        uint32_t v = __atomic_load_n(f, __ATOMIC_SEQ_CST);
        if (v >= prev && __atomic_compare_exchange_n(f, &v, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) ++stored;
#endif
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
    if (stream != nullptr) (void) cudaStreamQuery(stream);
    std::fprintf(stderr, "strata verify: no progress for %.0f ms: %d host flag(s) published again; waiting 5 s more "
                         "(STRATA_VERIFY_TIMEOUT_S, #5718)\n", waited_ms, stored);
    return true;
}
}  // namespace

