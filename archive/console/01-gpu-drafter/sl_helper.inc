// ---- 11 Nov 2026, round-2 spec 01, opt-in STRATA_PS5_MTP_SL=<file of int32 token ids> (ps5-mtp-sl.o): the draft head
// over that shortlist plus STRATA_PS5_MTP_SL_CTX context slots (default 8192, 0 = none) that take the request's prompt
// and generated tokens, read IN PLACE from the main Q6_K head (no copy). The coupled sampler, the penalties and the
// id maps are the draft-vocabulary subset's own (dvocab_ = shortlist + slots, dinv_ its inverse); an empty slot has the
// logit -inf. Drafts only: the verify window decides every token.
namespace ps5sl {
bool head_gather(int ggml_type, const void* w, long long row_bytes, const int32_t* ids, int n, const float* x,
                 int n_in, float* y, void* stream);
bool map_scatter(const int32_t* map, int32_t* inv, int base, int from, int to, void* stream);
bool map_clear(int32_t* map, int32_t* inv, int base, int from, int to, void* stream);
}  // namespace ps5sl
static const char* ps5_sl_path() {
    static const char* const p = [] { const char* v = std::getenv("STRATA_PS5_MTP_SL"); return v != nullptr && v[0] != 0 ? v : nullptr; }();
    return p;
}
static int ps5_sl_ctx_cap() {
    static const int c = [] {
        const char* v = std::getenv("STRATA_PS5_MTP_SL_CTX");
        const int x = v != nullptr ? std::atoi(v) : 8192;
        return x < 0 ? 0 : (x > 65536 ? 65536 : x);
    }();
    return c;
}
struct Ps5SlState {
    bool on = false;                 // bind() set the shortlist up
    int32_t* map = nullptr;          // the dvocab_ of the drafter that owns this state (other drafters are untouched)
    int n_s = 0, cap_c = 0, n_c = 0; // shortlist size, context slots, slots in use
    std::vector<uint8_t> member;     // per token id: 1 = in the shortlist or in a slot
    std::vector<int32_t> c_ids;      // the slots' ids, host copy
    std::vector<int32_t> pending;    // a new request's prompt ids (most recent first), added at the next round
    bool reset = false;              // a new request: the slots start over
    int32_t* h_stage = nullptr;      // pinned staging for the new slot ids (cap_c ints)
    bool full_logged = false;
};
static Ps5SlState g_ps5_sl;
// True only for the drafter whose map bind() prepared: --batch-mtp's slot drafters (a full head, or their own
// subset) and any other drafter in the process must not take the shortlist path.
static bool ps5_sl_owns(const int32_t* map) { return g_ps5_sl.on && map != nullptr && map == g_ps5_sl.map; }
// The slots take the ids of `toks` (and a new request's prompt, once) that are in neither set; the map entries and their
// inverse go to the device on `cs` before the round graph that reads them. Runs on the decode thread only.
static bool ps5_sl_note(const int32_t* toks, int n, int32_t* map, int32_t* inv, int64_t n_vocab, cudaStream_t cs) {
    Ps5SlState& s = g_ps5_sl;
    if (!s.on || s.cap_c == 0 || map != s.map) return true;
    if (s.reset) {
        if (s.n_c > 0 && !ps5sl::map_clear(map, inv, s.n_s, 0, s.n_c, cs)) return false;
        for (int32_t id : s.c_ids) s.member[(size_t) id] = 0;
        s.c_ids.clear();
        s.n_c = 0;
        s.reset = false;
        s.full_logged = false;
    }
    int k = 0;
    auto add = [&](int64_t id) {
        if (id < 0 || id >= n_vocab || s.member[(size_t) id] || s.n_c + k >= s.cap_c) return;
        s.member[(size_t) id] = 1;
        s.h_stage[k++] = (int32_t) id;
        s.c_ids.push_back((int32_t) id);
    };
    for (int32_t id : s.pending) add(id);
    s.pending.clear();
    for (int i = 0; i < n; ++i) add(toks[i]);
    if (s.n_c + k >= s.cap_c && !s.full_logged) {
        std::fprintf(stderr, "strata ps5: STRATA_PS5_MTP_SL: all %d context slots are in use; later new tokens are not "
                             "added until the next request\n", s.cap_c);
        s.full_logged = true;
    }
    if (k == 0) return true;
    if (cudaMemcpyAsync(map + s.n_s + s.n_c, s.h_stage, (size_t) k * sizeof(int32_t), cudaMemcpyHostToDevice, cs) != cudaSuccess)
        return false;
    if (!ps5sl::map_scatter(map, inv, s.n_s, s.n_c, s.n_c + k, cs)) return false;
    s.n_c += k;
    return true;
}
// The serve loop calls this at a request's start (generate.cpp, this patch): the slots start over from this prompt at
// the next draft round. A no-op unless STRATA_PS5_MTP_SL is on.
void ps5_mtp_sl_context(const int64_t* ids, int64_t n) {
    Ps5SlState& s = g_ps5_sl;
    if (!s.on || s.cap_c == 0 || ids == nullptr || n < 0) return;
    s.reset = true;
    s.pending.clear();
    const int64_t keep = std::min<int64_t>(n, 8 * (int64_t) s.cap_c);   // the prompt's tail, most recent token first
    s.pending.reserve((size_t) keep);
    for (int64_t i = n - 1; i >= n - keep; --i) s.pending.push_back((int32_t) ids[i]);
}
