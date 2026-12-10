"""up_read: SSD read scheduling for exact decode (1 Dec 2026, 15-upstream read area). Opt-in; unset, the engine runs
the code it ran before (a few branches on static flags). Both patches apply on r41 alone, in either order, and beside
up_kernels / up_draft / up_cache (check_patch_chain, both orders). Decode is SSD-bound: IQ2_XS window 85-97 ms, of it
47-58 ms SSD wait and ~30 ms GPU (n12-exact/RESULTS.md sections 26 and 29).

ra-yield     STRATA_PS5_RA_CHUNK_KIB=K (64..8192, e.g. 512) turns it on; STRATA_PS5_RA_YIELD=1,
             STRATA_PS5_RA_YIELD_KEEP=n (0), STRATA_PS5_RA_INFLIGHT=n (64), STRATA_PS5_RA_DROP=0|1 (1).
  What:   demand_predict (the read-ahead thread's next-layer prediction, pred-late's late reads, bonus-ahead's layer-0
          reads; expert_source.cpp) reads in pieces of K KiB from the calling thread's own AIO context instead of one
          ~1.4-2 MB io_submit request per expert, and:
          - late slot binding: an expert's slot is reserved only when its first piece is about to go out (at most
            RA_INFLIGHT pieces in flight per thread), so a prediction that is never started evicts nothing;
          - per-expert publication: each expert is published (and its join woken) as soon as its own pieces landed;
            today a join waits for the whole read-ahead batch (up to 8 + 2 reads) because the batch publishes at once;
          - RA_YIELD=1: while the serving thread's demand batch is in flight (from its reservations until its own reads
            and its joins are done: retain_demands_impl), no new speculative piece goes out, except the pieces of an
            expert that batch joined (promotion: a joined key is wanted, its pieces never wait); RA_YIELD_KEEP=n lets
            up to n other pieces stay in flight meanwhile (a softer yield);
          - drop of stale work (RA_DROP, default on): an expert whose layer's plan began without joining it, or whose
            window ended, gets no further pieces and is dropped (slot freed, publish(false)) once its pieces in flight
            have landed; candidates never started are never reserved. demand_ahead_failed_ is set only by a read error,
            as before, so a drop never fails a join. Joined keys are recorded under demand_mu_ in the same critical
            section that sets demand_ahead_layer_, so the read-ahead thread can never drop an expert a plan joined.
            The hot extension's gate (demand_ahead_closed_) stops only experts nobody joined.
          - mirror-read: every piece goes through n12m_route (one N12MirrorBatch per submission, kept until its pieces
            land); a failed or short read of the copy is read again from experts.bin (pread_full), as read_direct does.
          - blob-align (up_cache, STRATA_PS5_BLOB_ALIGN): offsets come from layer_offsets_ themselves: the stride of
            layer l is (layer_offsets_[l+1] - layer_offsets_[l]) / n_expert; for the last layer the packed stride is
            used only when every layer is packed, else that layer's read-ahead takes the old path. No reference to
            n15_blob_stride, so the patch builds and reads the right bytes with or without blob-align.
  Why:    RESULTS sections 7-8: one ~0.5-0.6 ms drive gap per layer; a used read-ahead read saves 0.29 ms of a window,
          an unused one costs 0.54 ms because it delays the layer's own reads (model fitted on four IQ3_S arms within
          0.7 ms). Today the next layer's read-ahead (predicted after the hit pass, ~0.4 ms after flag A) is submitted
          while the current layer's own reads are in flight and shares the drive with them. Yield moves it behind them
          (flag B earlier), drop removes the stale tail (~23-25% of read-ahead reads are never used: 0.755-0.765 used
          of ~170 per IQ3_S window, section 21), late binding stops evicting cache entries for reads that never start.
  Gain:   unknown sign, estimated -3% .. +3% (survey README item 5: <= 2-3%). Against: afterB (whole batch after the
          layer's reads) -4.5% (section 8, xM2), late reads by queue depth -2.2..-2.6% (section 12), a timely second
          late thread -1.6% (section 13): speculative reads that arrive late are worth little, and read-ahead that
          overlaps the layer's reads had value. For: per-expert publication can only shorten joins; drops cut bytes
          (IQ2_XS 123-139 MB/token, section 29). Measure; RA_CHUNK_KIB alone (no yield) isolates the publication part.
  Source: upstream Strata 1f6bd2d34 engine/include/strata/core/ssd_stream_scheduler.hpp (TwoPriorityExpertScheduler:
          512 KiB prefetch chunks, demand preempts at chunk boundaries, drop_stale, promote_to_demand, late slot
          binding); project-maya PR #1019, 290d3bf9 (MAYA_GLM_AHEAD_YIELD, rd_busy / rd_want; MIT). Re-implemented on
          our AIO path; no code copied verbatim.
  Risks:  host-only C++ (no GPU code). The read-ahead thread now loops (30 us io_getevents timeout, a ~2-5 us pause
          while held) and takes demand_mu_ once per iteration. Unverified on hardware: 512 KiB AIO pieces on the
          DRAM-less drive, the lock traffic. With RA_YIELD=1 the read-ahead of layer L+1 waits for layer L's reads and
          joins, so it may cover fewer misses (that is the trade). Every expert the GPU uses is still read whole before
          it is published; only speculative reads change, so answers cannot change.
  Report: stderr every 4800 calls: "strata ps5 ra-yield: calls; experts read in pieces; dropped (MB read for them);
          calls held by the yield"; the usual "strata ps5 pred ahead" line still counts reads / used / joined / stale.

miss-groups  STRATA_PS5_MISS_GROUPS=N (2..4; unset or 1: off). Needs STRATA_PS5_DEMAND_OVERLAP=1 without
             STRATA_PS5_DEMAND_SPLIT, --pcie-mode direct, STRATA_VERIFY_DEVICE_PLAN=0, STRATA_PCIE_BALANCE=0 (the
             served configs); otherwise it says so at start or the graph holds no group nodes and nothing changes.
  What:   today the GPU computes a layer's missed experts in one pass after flag B (all own reads landed and every
          joined read-ahead expert published; verify.cpp post()). With N groups the window graph gets N-1 more passes
          between the hit pass (and the prediction) and flag B's wait: pass k waits for its own mapped flag F_k and
          copies its count into a spare word of the device plan (wait_copy_i32_from_mapped, pl + plan_i32_ + k),
          copies the plan again unless the count is 0 (copy_i32_from_mapped_unless), and runs the miss kernels
          (grouped(), the B pass's launch shape, kPcieGroupRows) on segment k of ptr2 / start2 (cap / N slots each).
          Host (expert_source.cpp): the plan is published at flag A exactly as before (all missed experts in segment
          0). read_direct's completion loop on the serving thread marks each own read that landed whole (by its slot
          address); when k/N of the layer's own reads have landed and some are still in flight, the landed ones not
          yet passed on become group k: segment k and a fresh entry range for their rows, segment 0 written again with
          the rest (reads in flight + joined read-ahead experts), the count to its mapped word, a fence, F_k up. When
          every own read has landed and a joined read-ahead expert is still pending, the landed ones go out as one more
          group before the join wait. Groups never formed go out empty (count 0) as soon as none can form any more, at
          the latest right before flag B; flag B keeps group 0 (counts[3] = what is left).
          Dynamic (by landing order, not a fixed split): the reads of one batch land close together when the drive
          interleaves them (4 Nov queued split: only 40.5% of batches could be released before the last read,
          ps5/QWEN38_QUEUED_STATE.md), and a fixed group whose reads land last would add a full pass after flag B.
  Bit-identity: each missed expert is computed by the same kernels (native_expert_grouped / ps5 expert_down, the miss
          pass's gy = kPcieGroupRows, so em0 = 0 as before) from the same inputs with its own rows (dst, tok); only
          its launch and the scratch position of its entries change. Every output row (token, rank) is written once
          by a plain store; moe_hit_add and the combine add rows per token in rank order. A group passed on keeps its
          segment and entry range for the rest of the step; later rewrites touch only segment 0, the entries after
          the passed groups and new segments, and the device copies the whole plan again after each flag (its last
          copy after the host's last write). The 4 Nov demand split (two launches at offsets 0 and cap/2) matched
          every output id and window hash. Still flagged: needs an answer-hash check (the four hashes).
  Deadlock: one in-order stream (GPU_MAX_HW_QUEUES=1); the new waits are 1-block spin kernels on host-written words,
          and every F_k of a step rises no later than that step's flag B, from the thread that raises B: the pool
          raises the remaining F_k right before B (n12_mg_finish), and Verifier::raise_flag raises them first whenever
          it raises flag B (empty plans, failed steps: counts 0, zeroed by set_plan_slot at every step).
          release_gpu_waits sets them to UINT32_MAX with the other flags; stage_inputs / stage_batch reset them to 0
          with flags A and B. So a new wait never outlasts the flag-B wait right after it, and no grid waits on GPU
          work (the read-ahead's predictions, ps5_pred_record, are published before the new waits). The pool forms
          groups only in a window whose graph stage_inputs saw with the nodes (a graph with nodes but no groups only
          runs empty passes: the safe direction).
  Gain:   small, possibly negative. Bound: the misses' compute, 3.6 ms per IQ2_XS window (section 26: staged 3.6 of
          21.0 ms expert compute; 77.4 ms window), ~75 us a layer for a few misses, mostly fixed launch cost, so an
          early group saves little; an empty group raised at flag B adds ~4-6 empty kernels (~15-25 us) to the
          critical path (~0.7-1.2 ms a window at N=2). Estimate IQ2_XS -1% .. +1%, IQ3_S (8.2 misses a layer)
          0 .. +2%. Prior: the 4 Nov queued split (first half released on landing) 16.20 vs 16.24 t/s.
  Source: upstream 1f6bd2d34 SlotProjState::proj_ready[3] (per-projection readiness for CPU compute threads) and
          project-maya PR #1019 MAYA_GLM_XSTREAM (pieces go to the GPU as they land; MIT): the idea; the design (group
          flags in a captured graph, relayout by landing order) is ours.
  Risks:  changes the verify window graph (post()) and the cold part of the plan; host code only, no new GPU kernel
          (wait_copy_i32_from_mapped, copy_i32_from_mapped_unless, grouped() as they are). Unverified: the extra
          passes' cost on gfx1013, how often early groups form.

How to test on the console (build r42 = r41 + these; fresh server per run; interleave arms):
  1. q38_variant_build.py r42 <r41 list + ra-yield miss-groups>. With every new variable unset, xI5s4 (IQ2_XS) and
     xXm (IQ3_S) on s7 / s13 against r41: the same answer hashes (docs/08-benchmark.md; IQ2_XS s7 38645699,
     s13 820be4d6, s11 1052b9e3, s19 c37415d5; IQ3_S 23312b78, 390ef457, 1c7ac4fd, 07dab4a4) and the same speed.
  2. ra-yield on xI5s4, p8k, 1,000 tokens, s7 s13 (the best then s11 s19): + STRATA_PS5_RA_CHUNK_KIB=512;
     + RA_CHUNK_KIB=512 RA_YIELD=1; + ... RA_YIELD=1 RA_YIELD_KEEP=2; + ... RA_YIELD=1 RA_DROP=0; RA_CHUNK_KIB=1024
     RA_YIELD=1. Read ms/window, MB/token, the "pred ahead" line (reads, used, joined, stale) and the "ra-yield" line;
     optionally inflight_probe (section 7) for drive busy and gaps. With STRATA_PS5_MIRROR set, the "strata ps5 mirror"
     line must still show reads on both drives.
  3. miss-groups: STRATA_PS5_MISS_GROUPS=2 and =3 on xI5s4 and xXm, s7 s13. The start line "STRATA_PS5_MISS_GROUPS=N:"
     must appear. STRATA_VERIFY_PROFILE=1 (s7, 300 tokens): waitB and "PCIe grp" against the control. Answers must equal
     the hashes above (this is the exactness check of the relayout).
  4. Both together only after each alone.
Host test of the miss-group relayout (PC, g++): python3 -I console/15-upstream/read/test_miss_groups.py - it compiles
the tracker text of this file against a mock plan and checks random layers (rows kept, segments consistent, flags in
order, counts; 40,000 layers under ASan/UBSan: PASS on 1 Dec). Host syntax/type check of the patched sources without
ROCm: python3 -I console/15-upstream/read/syntax_check.py --serve-tree DIR <check_patch_chain work folder> (1 Dec:
r41 + all four areas, both orders: no error, no new warning).
"""
ES = 'v/t5/tail-build/expert_source.cpp'
VER = 'v/t5/ecap-rank-build/verify.cpp'

# =====================================================================================================================
# ra-yield (expert_source.cpp)
# =====================================================================================================================
RA_HELPERS = r'''// ---- n12 ra-yield (1 Dec 2026, opt-in; console/15-upstream/up_read.py). STRATA_PS5_RA_CHUNK_KIB=K: the read-ahead's
// reads (demand_predict) go out in pieces of K KiB from the calling thread's own AIO context; an expert's slot is
// reserved only when its first piece is about to go out (STRATA_PS5_RA_INFLIGHT pieces in flight, default 64), and
// each expert is published as soon as its own pieces landed. STRATA_PS5_RA_YIELD=1: while the serving thread's demand
// batch is in flight (its reads, then its joins) no new piece goes out but those of an expert it joined
// (STRATA_PS5_RA_YIELD_KEEP=n: n others may stay in flight). STRATA_PS5_RA_DROP=0 keeps stale experts: by default one
// whose layer's plan began without joining it (or whose window ended) gets no further pieces and is dropped once its
// pieces in flight landed. Ported from upstream Strata 1f6bd2d34 (ssd_stream_scheduler.hpp: TwoPriorityExpertScheduler,
// 512 KiB prefetch chunks, demand preemption, drop_stale, promote_to_demand, late slot binding) and project-maya PR
// #1019, 290d3bf9 (MAYA_GLM_AHEAD_YIELD; MIT). STRATA_PS5_RA_CHUNK_KIB unset: demand_predict as before.
namespace {
uint64_t n12_ra_piece() {
    static const uint64_t b = [] {
        const char* v = std::getenv("STRATA_PS5_RA_CHUNK_KIB");
        const long long k = v != nullptr ? std::atoll(v) : 0;
        return k >= 64 && k <= 8192 ? (uint64_t) (k / 4 * 4) << 10 : (uint64_t) 0;   // whole 4 KiB pages
    }();
    return b;
}
int n12_ra_env(const char* name, int fallback, int lo, int hi) {
    const char* v = std::getenv(name);
    const int x = v != nullptr && *v != 0 ? std::atoi(v) : fallback;
    return x < lo || x > hi ? fallback : x;
}
int n12_ra_inflight() { static const int n = n12_ra_env("STRATA_PS5_RA_INFLIGHT", 64, 1, 64); return n; }
int n12_ra_keep() { static const int n = n12_ra_env("STRATA_PS5_RA_YIELD_KEEP", 0, 0, 64); return n; }
bool n12_ra_yield() { static const bool on = n12_ra_env("STRATA_PS5_RA_YIELD", 0, 0, 1) == 1; return on; }
bool n12_ra_drop() { static const bool on = n12_ra_env("STRATA_PS5_RA_DROP", 1, 0, 1) == 1; return on; }
// the serving thread's demand batch: from the end of its reservations until its reads and joins are done
std::atomic<int> g_n12_ra_busy{0};
struct N12RaBusy {
    const bool on;
    explicit N12RaBusy(bool b) : on(b) { if (on) g_n12_ra_busy.fetch_add(1, std::memory_order_acq_rel); }
    ~N12RaBusy() { if (on) g_n12_ra_busy.fetch_sub(1, std::memory_order_acq_rel); }
    N12RaBusy(const N12RaBusy&) = delete;
    N12RaBusy& operator=(const N12RaBusy&) = delete;
};
// the keys the serving thread's current plan joined: written and read under demand_mu_ only
std::vector<size_t>& n12_ra_joined_keys() { static std::vector<size_t> k; return k; }
void n12_ra_join_reset() { if (n12_ra_piece() != 0) n12_ra_joined_keys().clear(); }
void n12_ra_join_note(size_t key) { if (n12_ra_piece() != 0) n12_ra_joined_keys().push_back(key); }
[[maybe_unused]] bool n12_ra_joined(size_t key) {
    const std::vector<size_t>& k = n12_ra_joined_keys();
    return std::find(k.begin(), k.end(), key) != k.end();
}
#if defined(__linux__)
struct N12RaStats {
    std::atomic<uint64_t> calls{0}, fills{0}, pieces{0}, dropped{0}, dropped_bytes{0}, held{0};
};
N12RaStats g_n12_ra;
struct N12RaCtx {
    aio_context_t ctx = 0;
    ~N12RaCtx() { if (ctx != 0) (void) syscall(SYS_io_destroy, ctx); }
};
thread_local N12RaCtx t_n12_ra;
aio_context_t n12_ra_ctx() {   // this thread's own context (64 requests), kept for its next call
    if (t_n12_ra.ctx == 0 && syscall(SYS_io_setup, 64L, &t_n12_ra.ctx) != 0) t_n12_ra.ctx = 0;
    return t_n12_ra.ctx;
}
void n12_ra_pause() {
#if defined(__x86_64__) || defined(__i386__)
    for (int i = 0; i < 128; ++i) __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}
#endif
}  // namespace

'''

_RA_DP_OLD = r'''void FileExpertSource::demand_predict(int64_t layer, const int32_t* ids, size_t n, uint64_t ticket, size_t limit) {
    if (layer<0 || layer>=n_layers_ || !ids || !limit || limit>16) return;   // n12 pred-limit16 (was 8)
'''
_RA_DP_BLOCK = r'''#if defined(__linux__)
    // n12 ra-yield (STRATA_PS5_RA_CHUNK_KIB): the pieces, as the note above says; any other case reads as before
    static const bool n12_ra_direct = [] {
        const char* v = std::getenv("STRATA_PS5_DEMAND_DIRECT_IO");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    // the blob stride of this layer from the layout itself (a padded experts.bin, up_cache blob-align, included)
    uint64_t n12_stride = 0;
    if (n12_ra_piece() != 0 && layer + 1 < n_layers_)
        n12_stride = (layer_offsets_[(size_t) layer + 1] - layer_offsets_[(size_t) layer]) / (uint64_t) n_expert_;
    else if (n12_ra_piece() != 0) {   // the last layer: the packed stride, if every layer is packed
        n12_stride = layer_blob_bytes_[(size_t) layer];
        for (int64_t l = 0; l + 1 < n_layers_; ++l)
            if (layer_offsets_[(size_t) l + 1] - layer_offsets_[(size_t) l] != layer_blob_bytes_[(size_t) l] * (uint64_t) n_expert_)
                n12_stride = 0;
    }
    if (n12_ra_piece() != 0 && n12_ra_direct && role_ptr_.empty() && complement_registered_ && complement_pinned_ &&
        complement_device_ && !(direct_.empty() && pdirect_.empty()) && n12_stride >= layer_blob_bytes_[(size_t) layer] &&
        ((layer_offsets_[(size_t) layer] | n12_stride | layer_blob_bytes_[(size_t) layer]) & 511) == 0 && n12_ra_ctx() != 0) {
        struct RaFill { size_t key, q; int32_t e; uint8_t* dst; uint64_t off, next, done; int inflight; bool wanted, stop, fail, whole; };
        struct RaReq { int fd; uint64_t a0, size, pos; int n12_main = -1; uint8_t n12_dev = 0; size_t f = 0, mb = 0; };
        constexpr size_t kNone = detail::DemandSlots::none;
        const uint64_t bytes = layer_blob_bytes_[(size_t) layer], piece = n12_ra_piece();
        const int fd0 = (int) (intptr_t) (direct_.empty() ? pdirect_ : direct_)[0];
        const int max_q = n12_ra_inflight(), keep = n12_ra_keep();
        RaFill fl[16];
        size_t nf = 0, cand = 0;
        std::vector<RaReq> rq, now;
        rq.reserve(64);
        now.reserve(64);
        std::deque<N12MirrorBatch> mbs;   // n12 mirror-read: one per submission, kept until its pieces have landed
        int inflight = 0;
        uint64_t got = 0;
        bool first = true, dead = false, held = false;
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t calls = g_n12_ra.calls.fetch_add(1, std::memory_order_relaxed) + 1;
        const auto fail_in_flight = [&] {   // the context is unusable: io_destroy waits for what is in flight
            (void) syscall(SYS_io_destroy, t_n12_ra.ctx);
            t_n12_ra.ctx = 0;
            for (size_t f = 0; f < nf; ++f)
                if (fl[f].inflight > 0) { fl[f].inflight = 0; fl[f].fail = true; }
            inflight = 0;
            dead = true;
        };
        for (;;) {
            bool stale = false, yield = false, notify = false;
            {
                std::lock_guard<std::mutex> lock(demand_mu_);
                stale = ticket != kN12Boundary && (ticket != demand_ahead_ticket_ || layer <= demand_ahead_layer_);
                const bool broken = dead || !demand_active_ || demand_ahead_failed_;
                const bool gate = demand_ahead_closed_;
                if (first && (stale || broken || gate)) { ++demand_ahead_stale_; break; }   // as before: nothing reserved
                first = false;
                yield = n12_ra_yield() && g_n12_ra_busy.load(std::memory_order_acquire) > 0;
                uint64_t queued = 0;   // bytes of the reserved experts not yet sent
                for (size_t f = 0; f < nf; ++f) {
                    RaFill& x = fl[f];
                    if (x.q == kNone) continue;   // published
                    x.wanted = n12_ra_joined(x.key);
                    if (!x.stop && x.next < bytes && (broken || (!x.wanted && (gate || (stale && n12_ra_drop())))))
                        x.stop = true;
                    if (x.inflight > 0 || (!x.fail && !x.stop && x.done < bytes)) {
                        if (!x.stop && !x.fail) queued += bytes - x.next;
                        continue;
                    }
                    const bool ok = !x.fail && x.done == bytes;
                    demand_slots_.publish(x.q, ok);
                    if (!ok) demand_ahead_mark_[x.key] = 0;
                    const auto it = std::find_if(demand_ahead_pending_.begin(), demand_ahead_pending_.end(),
                                                 [&](const auto& p) { return p.key == x.key && p.slot == x.q; });
                    if (it != demand_ahead_pending_.end()) demand_ahead_pending_.erase(it);
                    if (ok) {
                        ++demand_ahead_reads_;
                        demand_ahead_bytes_ += bytes;
                        g_n12_ra.fills.fetch_add(1, std::memory_order_relaxed);
                    } else if (!x.fail) {
                        g_n12_ra.dropped.fetch_add(1, std::memory_order_relaxed);
                        g_n12_ra.dropped_bytes.fetch_add(x.done, std::memory_order_relaxed);
                    }
                    if (x.fail) demand_ahead_failed_ = true;   // a read that failed, as before
                    x.q = kNone;
                    notify = true;
                }
                // late slot binding: the next candidates are reserved only while the reserved ones leave room
                while (!stale && !broken && !gate && !yield && nf < limit && cand < n && queued < (uint64_t) max_q * piece) {
                    const int32_t e = ids[cand++];
                    if (e < 0 || e >= n_expert_) continue;
                    const size_t key = (size_t) layer * (size_t) n_expert_ + (size_t) e;
                    if (demand_slots_.contains(key)) continue;   // no LRU mutation for a cached prediction
                    size_t victim = kNone;
                    const size_t q = demand_slots_.reserve(key, bytes, &victim);
                    if (q == kNone) continue;
                    if (victim != kNone && demand_ahead_mark_[victim]) { ++demand_ahead_wasted_; demand_ahead_mark_[victim] = 0; }
                    demand_ahead_mark_[key] = 1;
                    demand_ahead_pending_.push_back({key, q});
                    uint8_t* dst = const_cast<uint8_t*>(ps5_hot_host(this, complement_host_, demand_slots_.slot(q).offset));
                    fl[nf++] = RaFill{key, q, e, dst, layer_offsets_[(size_t) layer] + (uint64_t) e * n12_stride, 0, 0, 0,
                                      false, false, false, ((uintptr_t) dst & 511) != 0};
                    queued += bytes;
                }
                if (yield && (cand < n || queued > 0)) held = true;
                if (notify && lf_join_spin()) g_lf_ahead_gen.fetch_add(1, std::memory_order_acq_rel);   // round 2 spec 04
            }
            if (notify) demand_ahead_cv_.notify_all();
            // the pieces: a joined expert's first, the others unless the demand batch is in flight
            now.clear();
            for (int pass = 0; pass < 2 && !dead; ++pass)
                for (size_t f = 0; f < nf; ++f) {
                    RaFill& x = fl[f];
                    if (x.q == kNone || x.stop || x.fail || x.next >= bytes || x.wanted != (pass == 0)) continue;
                    const auto room = [&] {
                        const int out = inflight + (int) now.size();
                        return out < max_q && (pass == 0 || !yield || out < keep);
                    };
                    if (x.whole) {   // a slot that is not 512-aligned: one ordinary read on this thread
                        if (!room() || !now.empty() || inflight > 0) continue;
                        Fill whole{x.q, layer, (int64_t) x.e, x.dst};
                        bool ok = false;
                        try { ok = read_direct(&whole, 1); } catch (...) { ok = false; }
                        x.next = bytes;
                        if (ok) { x.done = bytes; got += bytes; } else x.fail = true;
                        continue;
                    }
                    while (x.next < bytes && room()) {
                        RaReq r;
                        r.fd = fd0;
                        r.a0 = x.off + x.next;
                        r.size = std::min<uint64_t>(piece, bytes - x.next);
                        r.pos = (uint64_t) (uintptr_t) (x.dst + x.next);
                        r.f = f;
                        now.push_back(r);
                        x.next += r.size;
                        ++x.inflight;
                    }
                }
            if (!now.empty()) {
                if (g_n12m.on.load(std::memory_order_acquire)) {   // n12 mirror-read: each piece to the drive expected to finish it first
                    mbs.emplace_back();
                    n12m_route(now, true, mbs.back());
                    for (RaReq& r : now) r.mb = mbs.size() - 1;
                }
                iocb cb[64];
                iocb* cbp[64];
                const size_t base = rq.size();
                for (size_t i = 0; i < now.size(); ++i) {
                    rq.push_back(now[i]);
                    std::memset(&cb[i], 0, sizeof cb[i]);
                    cb[i].aio_lio_opcode = IOCB_CMD_PREAD;
                    cb[i].aio_fildes = (uint32_t) now[i].fd;
                    cb[i].aio_buf = now[i].pos;
                    cb[i].aio_nbytes = now[i].size;
                    cb[i].aio_offset = (int64_t) now[i].a0;
                    cb[i].aio_data = (uint64_t) (base + i);
                    cbp[i] = &cb[i];
                }
                size_t sent = 0;
                while (sent < now.size()) {
                    const long r = syscall(SYS_io_submit, t_n12_ra.ctx, (long) (now.size() - sent), cbp + sent);
                    if (r > 0) { sent += (size_t) r; continue; }
                    if (r < 0 && errno == EINTR) continue;
                    break;
                }
                inflight += (int) sent;
                g_n12_ra.pieces.fetch_add(sent, std::memory_order_relaxed);
                for (size_t i = sent; i < now.size(); ++i) {   // refused: these pieces never went out
                    const RaReq& r = rq[base + i];
                    if (r.n12_dev != 0) mbs[r.mb].done(r.n12_dev, r.size);
                    --fl[r.f].inflight;
                    fl[r.f].fail = true;
                }
            }
            bool active = false;
            for (size_t f = 0; f < nf; ++f) active = active || fl[f].q != kNone;
            if (!active && (stale || dead || nf >= limit || cand >= n)) break;
            if (inflight == 0) { n12_ra_pause(); continue; }
            io_event ev[64];
            struct timespec ts{0, 30000};   // 30 us: the yield and the joins are looked at again
            const long r = syscall(SYS_io_getevents, t_n12_ra.ctx, 1L, 64L, ev, &ts);
            if (r < 0) {
                if (errno != EINTR) fail_in_flight();
                continue;
            }
            for (long j = 0; j < r; ++j) {
                const size_t i = (size_t) ev[j].data;
                if (i >= rq.size()) { fail_in_flight(); break; }   // (not ours: cannot happen)
                const RaReq& q = rq[i];
                RaFill& x = fl[q.f];
                if (q.n12_dev != 0) mbs[q.mb].done(q.n12_dev, q.size);
                bool good = ev[j].res == (int64_t) q.size && ev[j].res2 == 0;
                if (!good && q.n12_dev == 2) {   // n12 mirror-read: a failed or short read of the copy, again from experts.bin
                    good = pread_full(q.n12_main, (uint8_t*) (uintptr_t) q.pos, q.size, q.a0);
                    const uint64_t nfail = g_n12m.failed.fetch_add(1, std::memory_order_relaxed) + 1;
                    std::fprintf(stderr, "strata ps5 mirror: copy read failed at %llu (%lld); read from experts.bin%s\n",
                                 (unsigned long long) q.a0, (long long) ev[j].res, nfail >= 8 ? "; the copy is off" : "");
                    if (nfail >= 8) g_n12m.on.store(false);
                }
                if (good) { x.done += q.size; got += q.size; } else x.fail = true;
                --x.inflight;
                --inflight;
            }
        }
        if (held) g_n12_ra.held.fetch_add(1, std::memory_order_relaxed);
        file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                           std::memory_order_relaxed);
        file_read_bytes_.fetch_add(got, std::memory_order_relaxed);
        if (calls % 4800 == 0)
            std::fprintf(stderr, "strata ps5 ra-yield: %llu calls; %llu experts read in %llu pieces of %llu KiB; %llu dropped "
                                 "(%.1f MB read for them); %llu calls held by the yield%s\n",
                         (unsigned long long) calls, (unsigned long long) g_n12_ra.fills.load(),
                         (unsigned long long) g_n12_ra.pieces.load(), (unsigned long long) (piece >> 10),
                         (unsigned long long) g_n12_ra.dropped.load(), (double) g_n12_ra.dropped_bytes.load() / 1e6,
                         (unsigned long long) g_n12_ra.held.load(), n12_ra_yield() ? "" : " (yield off)");
        return;
    }
#endif
'''

_RA_LAYER_OLD = '        demand_ahead_layer_=layer;\n'
_RA_LAYER_NEW = ('        demand_ahead_layer_=layer;\n'
                 '        n12_ra_join_reset();   // n12 ra-yield: this plan\'s joins (read under demand_mu_ by the read-ahead)\n')
_RA_JOIN_OLD = '                    pending[j]=joined[j]=1; joined_keys.push_back(i);\n'
_RA_JOIN_NEW = ('                    pending[j]=joined[j]=1; joined_keys.push_back(i);\n'
                '                    n12_ra_join_note(i);   // n12 ra-yield: a joined expert never yields and is never dropped\n')
_RA_BUSY_OLD = '    lf_mark(LF_LOCK_REL);   // round 2 spec 04\n'
_RA_BUSY_NEW = ('    lf_mark(LF_LOCK_REL);   // round 2 spec 04\n'
                '    // n12 ra-yield (STRATA_PS5_RA_YIELD=1): the read-ahead\'s other pieces stand back until this batch\'s reads and joins are done\n'
                '    const N12RaBusy n12_ra_busy(n12_ra_yield() && (!fills.empty() || !joined_keys.empty()));\n')

PATCHES = {
    'ra-yield': dict(edits=[(ES, [(_RA_DP_OLD, RA_HELPERS + _RA_DP_OLD + _RA_DP_BLOCK),
                                  (_RA_LAYER_OLD, _RA_LAYER_NEW),
                                  (_RA_JOIN_OLD, _RA_JOIN_NEW),
                                  (_RA_BUSY_OLD, _RA_BUSY_NEW)])],
                     objects=[]),
}

# =====================================================================================================================
# miss-groups (expert_source.cpp: the plan, the landing hook, the release; verify.cpp: flags and graph nodes)
# =====================================================================================================================
# The tracker (before read_direct). read/test_miss_groups.py compiles the text between [MG-BEGIN] and [MG-END].
MG_TRACKER = r'''// ---- n12 miss-groups (1 Dec 2026, opt-in STRATA_PS5_MISS_GROUPS=N, 2..4; console/15-upstream/up_read.py) [MG-BEGIN]
// A layer's missed experts in up to N passes instead of one after flag B. The plan goes out at flag A as before (every
// missed expert in segment 0 of ptr2 / start2). When k/N of the layer's own reads have landed and some are still in
// flight (read_direct's completion loop), the landed ones not yet passed on become group k: its own segment
// (k * cap / N) and a fresh entry range for its rows, segment 0 written again with the rest (reads in flight and the
// read-ahead's joined experts), its count to a mapped word and its flag (verify.cpp) up; the GPU copies the plan again
// and computes the group. Groups never formed go out empty, before flag B, which keeps group 0. Every expert keeps its
// own rows (dst, tok), so every output row is the same: bit-identical. Off (unset, another verifier, a batch window,
// the demand split, the serial control): the plan as before.
int n12_mg_current(const void* verifier, uint32_t** flags, int32_t** counts, uint32_t* want, int64_t* cap);   // verify.cpp
namespace {
constexpr int kN12MgCold = 256;
struct N12MgTrack {
    int n = 1;                          // groups of this step (1: off)
    bool planned = false, armed = false;
    GpuPlanSink* P = nullptr;
    uint32_t* flag = nullptr;           // flag[k], k = 1..n-1 (mapped)
    int32_t* count = nullptr;           // count[k] (mapped; this token group's, zeroed at each step by the verifier)
    uint32_t want = 0;
    int64_t seg = 0;                    // a segment of ptr2 / start2: cap / n
    int cold = 0, e0 = 0, entries = 0, cursor = 0, next = 1, n_own = 0, n_landed = 0, left0 = 0;
    int32_t e[kN12MgCold], r0[kN12MgCold], r1[kN12MgCold];   // expert, its rows [r0, r1) in rows_*
    unsigned long long ptr[kN12MgCold];
    uint8_t landed[kN12MgCold], passed[kN12MgCold];
    const uint8_t* dst[kN12MgCold];     // an own read's destination (nullptr: a joined read-ahead expert)
    int32_t rows_dst[kN12MgCold], rows_tok[kN12MgCold];
};
thread_local N12MgTrack tl_n12_mg;
void n12_mg_raise(uint32_t* f, uint32_t v) {   // only rises (Verifier::raise_flag's rule)
    std::atomic_ref<uint32_t> a(*f);
    uint32_t cur = a.load();
    while (cur < v && !a.compare_exchange_weak(cur, v)) {}
}
// the groups not formed yet go out empty (their counts are 0): nothing more can be passed on in this step
void n12_mg_flush() {
    N12MgTrack& t = tl_n12_mg;
    if (t.n < 2) return;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int k = t.next; k < t.n; ++k) n12_mg_raise(t.flag + k, t.want);
    t.next = t.n;
}
// the pool, as a step's overlap plan starts
[[maybe_unused]] void n12_mg_begin(GpuPlanSink& P, bool excluded) {
    N12MgTrack& t = tl_n12_mg;
    t.planned = t.armed = false;
    t.P = &P;
    t.n = 1;
    t.next = 1;
    int64_t cap = 0;
    if (!excluded && P.ctx != nullptr) t.n = n12_mg_current(P.ctx, &t.flag, &t.count, &t.want, &cap);
    if (t.n < 2 || t.n > 4 || t.flag == nullptr || t.count == nullptr || cap != (int64_t) P.cap || cap / t.n < 2) t.n = 1;
    t.seg = t.n > 1 ? cap / t.n : 0;
}
// ready_plan, after the cold experts were laid out (segment 0, plan order): keep what a later group needs
[[maybe_unused]] void n12_mg_plan(GpuPlanSink& P, const int32_t* ids, const int64_t* distinct, int nd, const bool* skip_d,
                                  const bool* is_cold, int cold, int entries) {
    N12MgTrack& t = tl_n12_mg;
    t.planned = false;
    if (t.n < 2 || &P != t.P) return;
    const int e0 = cold > 0 ? P.start2[0] : 0;
    bool fit = cold >= 2 && cold <= kN12MgCold && (int64_t) cold <= (int64_t) P.cap && e0 >= 0 && e0 <= entries &&
               entries - e0 <= kN12MgCold && P.start2[cold] == entries;
    int c = 0;
    for (int q = 0; fit && q < nd; ++q) {
        if (skip_d[q] || !is_cold[q]) continue;
        if (c == cold) { fit = false; break; }
        t.e[c++] = ids[distinct[q]];
    }
    fit = fit && c == cold;
    for (int i = 0; fit && i < cold; ++i) {
        t.ptr[i] = P.ptr2[i];
        t.r0[i] = P.start2[i] - e0;
        t.r1[i] = P.start2[i + 1] - e0;
        if (t.r0[i] < 0 || t.r1[i] < t.r0[i] || t.r1[i] > entries - e0) fit = false;
        t.landed[i] = t.passed[i] = 0;
        t.dst[i] = nullptr;
    }
    if (!fit) { n12_mg_flush(); return; }   // one group: the plan as it is, the others empty at once
    for (int x = e0; x < entries; ++x) { t.rows_dst[x - e0] = P.dst[x]; t.rows_tok[x - e0] = P.tok[x]; }
    t.cold = cold;
    t.e0 = t.cursor = e0;
    t.entries = entries;
    t.n_own = t.n_landed = 0;
    t.left0 = cold;
    t.planned = true;
}
// retain_demands_impl, once the plan is out: the own reads (fills) by destination
template <class F>
void n12_mg_bind(const std::vector<F>& fills) {
    N12MgTrack& t = tl_n12_mg;
    t.armed = false;
    if (!t.planned) return;
    for (const F& f : fills)
        for (int i = 0; i < t.cold; ++i)
            if (t.dst[i] == nullptr && t.e[i] == (int32_t) f.e) { t.dst[i] = f.dst; ++t.n_own; break; }
    t.armed = t.n_own > 0;
    if (!t.armed) n12_mg_flush();   // every missed expert is a joined read-ahead one: group 0
}
// group t.next: the landed own reads not passed on yet; segment 0 again: every other expert not passed on
bool n12_mg_pass() {
    N12MgTrack& t = tl_n12_mg;
    GpuPlanSink& P = *t.P;
    const int k = t.next;
    int nk = 0, n0 = 0;
    for (int i = 0; i < t.cold; ++i)
        if (!t.passed[i]) { if (t.landed[i]) ++nk; else ++n0; }
    if (k >= t.n || nk == 0 || nk >= t.seg || n0 >= t.seg) return false;   // nothing new, or a segment would overflow
    int at = t.cursor, j = 0;
    const int64_t s = (int64_t) k * t.seg;
    for (int i = 0; i < t.cold; ++i) {   // group k: rows after the groups already passed on, which stay as they are
        if (t.passed[i] || !t.landed[i]) continue;
        P.ptr2[s + j] = t.ptr[i];
        P.start2[s + j] = at;
        for (int x = t.r0[i]; x < t.r1[i]; ++x) { P.dst[at] = t.rows_dst[x]; P.tok[at] = t.rows_tok[x]; ++at; }
        t.passed[i] = 1;
        ++j;
    }
    P.start2[s + j] = at;
    t.cursor = at;
    j = 0;
    for (int i = 0; i < t.cold; ++i) {   // group 0 (flag B): the rest
        if (t.passed[i]) continue;
        P.ptr2[j] = t.ptr[i];
        P.start2[j] = at;
        for (int x = t.r0[i]; x < t.r1[i]; ++x) { P.dst[at] = t.rows_dst[x]; P.tok[at] = t.rows_tok[x]; ++at; }
        ++j;
    }
    P.start2[j] = at;
    t.left0 = n0;
    t.count[k] = nk;
    std::atomic_thread_fence(std::memory_order_seq_cst);   // the plan and the count before the flag
    n12_mg_raise(t.flag + k, t.want);
    ++t.next;
    return true;
}
// read_direct's completion loop: an own read landed (its destination)
[[maybe_unused]] void n12_mg_landed(const uint8_t* d) {
    N12MgTrack& t = tl_n12_mg;
    for (int i = 0; i < t.cold; ++i)
        if (t.dst[i] == d && !t.landed[i]) { t.landed[i] = 1; ++t.n_landed; break; }
    while (t.next < t.n && t.n_landed < t.n_own && (int64_t) t.n_landed * t.n >= (int64_t) t.next * t.n_own &&
           n12_mg_pass()) {}
}
// retain_demands_impl, every own read done (ok) or not: while joined read-ahead experts are still on their way, the
// landed ones go out as one more group; then the groups not formed go out empty
[[maybe_unused]] void n12_mg_reads_done(bool ok, bool join_pending) {
    N12MgTrack& t = tl_n12_mg;
    if (!t.armed) return;
    t.armed = false;
    if (ok && join_pending && t.next < t.n) {
        for (int i = 0; i < t.cold; ++i)
            if (t.dst[i] != nullptr && !t.landed[i]) { t.landed[i] = 1; ++t.n_landed; }
        (void) n12_mg_pass();
    }
    n12_mg_flush();
}
// the pool, after the reads and joins, before flag B: the count flag B takes (counts[3])
[[maybe_unused]] int n12_mg_finish(bool ok, int cold) {
    N12MgTrack& t = tl_n12_mg;
    t.armed = false;
    n12_mg_flush();
    if (!t.planned) return ok ? cold : 0;
    t.planned = false;
    return ok ? t.left0 : 0;
}
}  // namespace
// [MG-END]

'''

_MG_RD_OLD = r'''bool FileExpertSource::read_direct(const Fill* fills, size_t n, const DemandProgress* progress,
                                   bool* progress_called, bool exact_stage) const {
'''
_MG_HOOK_OLD = r'''            done += (size_t) r;
            if (ok && gate && queued == wn && gate->claim_first()) {
'''
_MG_HOOK_NEW = r'''            done += (size_t) r;
            if (direct_dst && tl_n12_mg.armed)   // n12 miss-groups: the own reads that landed whole (by destination)
                for (long j = 0; j < r; ++j) {
                    const size_t ri = (size_t) sc.ev[(size_t) j].data;
                    if (ri < sc.req.size() && sc.got[ri] == (int64_t) sc.req[ri].size)
                        n12_mg_landed((const uint8_t*) (uintptr_t) sc.req[ri].pos);
                }
            if (ok && gate && queued == wn && gate->claim_first()) {
'''
_MG_BIND_OLD = '        ++demand_overlap_batches_;\n'
_MG_BIND_NEW = ('        ++demand_overlap_batches_;\n'
                '        n12_mg_bind(fills);   // n12 miss-groups: the own reads\' destinations\n')
_MG_DONE_OLD = '    lf_mark(LF_READS_DONE);   // round 2 spec 04\n'
_MG_DONE_NEW = r'''    if (tl_n12_mg.armed) {   // n12 miss-groups: the own reads are done; is a joined read-ahead expert still on its way?
        bool n12_jp = false;
        if (ok && !joined_keys.empty()) {
            std::lock_guard<std::mutex> n12_lk(demand_mu_);
            for (const auto& p : demand_ahead_pending_)
                if (std::find(joined_keys.begin(), joined_keys.end(), p.key) != joined_keys.end()) { n12_jp = true; break; }
        }
        n12_mg_reads_done(ok, n12_jp);
    }
''' + _MG_DONE_OLD
_MG_BEGIN_OLD = ('            P.counts[2] = P.counts[3] = 0;\n'
                 '            if (P.demand_split) *P.split_second_complete = 0;\n')
_MG_BEGIN_NEW = _MG_BEGIN_OLD + ('            n12_mg_begin(P, P.demand_split || serial_control);   // n12 miss-groups '
                                 '(STRATA_PS5_MISS_GROUPS)\n')
_MG_PLAN_OLD = ('                if (!P.demand_split) P.start2[cold] = entries;\n'
                '                P.counts[0] = hot; P.counts[1] = entries;\n')
_MG_PLAN_NEW = ('                if (!P.demand_split) P.start2[cold] = entries;\n'
                '                if (!P.demand_split) n12_mg_plan(P, ids, distinct, nd, skip_d, is_cold, cold, entries);   '
                '// n12 miss-groups\n'
                '                P.counts[0] = hot; P.counts[1] = entries;\n')
_MG_FINISH_OLD = '            } else P.counts[3] = ok ? cold : 0;\n'
_MG_FINISH_NEW = ('            } else P.counts[3] = n12_mg_finish(ok, cold);   // n12 miss-groups: the early groups\' flags '
                  'first; flag B keeps group 0\n')

# ---- verify.cpp
MG_VER_HELPERS = r'''
// ---- n12 miss-groups (1 Dec 2026, opt-in STRATA_PS5_MISS_GROUPS=N, 2..4; console/15-upstream/up_read.py): groups
// 1..N-1 of a layer's missed experts, each computed after its own mapped flag, before flag B's group 0 (post()). The
// words: flags [1, 4) (a step's ring, as flag B), counts [8 + 4 * token group + k]. Every flag of a step rises no later
// than its flag B (raise_flag below; the pool raises the rest right before B), so these waits never outlast the wait
// for B that follows them. One verifier owns it (the PS5 serve path); the pool forms groups only in a window whose
// graph holds the nodes.
namespace {
struct N12Mg {
    std::atomic<const void*> owner{nullptr};
    uint32_t* h = nullptr;              // mapped host words
    uint32_t* m = nullptr;              // the same, for the GPU
    const uint32_t* h_flagB = nullptr;
    int64_t cap = 0;
    int grp = 0;
    uint32_t want = 0;
    bool live = false;
    uint8_t nodes[64] = {};             // the window graph of T holds the group nodes
};
N12Mg g_n12_mg;
int n12_mg_n() {
    static const int n = [] {
        const char* v = std::getenv("STRATA_PS5_MISS_GROUPS");
        const int x = v != nullptr ? std::atoi(v) : 0;
        return x >= 2 && x <= 4 ? x : 1;
    }();
    return n;
}
bool n12_mg_mine(const void* v) {
    return v != nullptr && g_n12_mg.owner.load(std::memory_order_acquire) == v && g_n12_mg.h != nullptr;
}
void n12_mg_set(uint32_t* f, uint32_t v) {   // only rises
    std::atomic_ref<uint32_t> a(*f);
    uint32_t cur = a.load();
    while (cur < v && !a.compare_exchange_weak(cur, v)) {}
}
// a step begins (set_plan_slot): its token group's counts start at 0
void n12_mg_step(const void* v, int grp, uint32_t want) {
    if (!n12_mg_mine(v)) return;
    g_n12_mg.grp = grp & 1;
    g_n12_mg.want = want;
    for (int k = 1; k < 4; ++k) *(volatile uint32_t*) (g_n12_mg.h + 8 + 4 * (grp & 1) + k) = 0;
}
// a window begins (stage_inputs, stage_batch): its flags start at 0
void n12_mg_window(const void* v, int T, bool window) {
    if (!n12_mg_mine(v)) return;
    for (int k = 1; k < 4; ++k) *(volatile uint32_t*) (g_n12_mg.h + k) = 0;
    g_n12_mg.live = window && T >= 0 && T < 64 && g_n12_mg.nodes[T] != 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
// flag B of a step rises: every group flag first (an empty plan or a failed step: their counts are 0)
void n12_mg_on_b(const uint32_t* flag, uint32_t value) {
    if (g_n12_mg.owner.load(std::memory_order_acquire) == nullptr || g_n12_mg.h == nullptr || flag != g_n12_mg.h_flagB) return;
    for (int k = 1; k < n12_mg_n(); ++k) n12_mg_set(g_n12_mg.h + k, value);
}
void n12_mg_release(const void* v) {   // release_gpu_waits
    if (!n12_mg_mine(v)) return;
    for (int k = 1; k < 4; ++k) *(volatile uint32_t*) (g_n12_mg.h + k) = UINT32_MAX;
}
// the window graph of T: whether post() records the group nodes
bool n12_mg_nodes(const void* v, int T, bool batch, bool ok, int64_t capx) {
    if (!n12_mg_mine(v) || batch) return false;
    const bool on = ok && n12_mg_n() > 1 && capx == g_n12_mg.cap && capx / n12_mg_n() >= 2;
    if (T >= 0 && T < 64) g_n12_mg.nodes[T] = on ? 1 : 0;
    return on;
}
}  // namespace
// expert_source.cpp (the pool, on the serving thread): this step's group flags and counts, or 1 (no groups)
int n12_mg_current(const void* verifier, uint32_t** flags, int32_t** counts, uint32_t* want, int64_t* cap) {
    if (!n12_mg_mine(verifier) || !g_n12_mg.live) return 1;
    *flags = g_n12_mg.h;
    *counts = (int32_t*) (g_n12_mg.h + 8 + 4 * g_n12_mg.grp);
    *want = g_n12_mg.want;
    *cap = g_n12_mg.cap;
    return n12_mg_n();
}
'''
_MGV_DEF_OLD = 'Ps5Pred g_ps5_pred;\n}  // namespace\n'
_MGV_DEF_NEW = _MGV_DEF_OLD + MG_VER_HELPERS
_MGV_INIT_OLD = r'''            std::fprintf(stderr, "strata: experimental demand split: first cold after B, second cold after rows\n");
        }
'''
_MGV_INIT_NEW = _MGV_INIT_OLD + r'''        if (n12_mg_n() > 1 && g_n12_mg.owner.load() == nullptr) {   // n12 miss-groups: the group flags and counts
            if (!sink_.demand_overlap || sink_.demand_split)
                std::fprintf(stderr, "strata: STRATA_PS5_MISS_GROUPS=%d needs STRATA_PS5_DEMAND_OVERLAP=1 without the demand "
                                     "split: off\n", n12_mg_n());
            else if (!mapped(64, (void**) &g_n12_mg.h, (void**) &g_n12_mg.m)) {
                (void) cudaGetLastError();
                g_n12_mg.h = g_n12_mg.m = nullptr;
                std::fprintf(stderr, "strata: STRATA_PS5_MISS_GROUPS=%d: no mapped words: off\n", n12_mg_n());
            } else {
                g_n12_mg.cap = cap;
                g_n12_mg.h_flagB = h_flagB_;
                g_n12_mg.owner.store(this, std::memory_order_release);
                std::fprintf(stderr, "strata: STRATA_PS5_MISS_GROUPS=%d: a layer's missed experts in up to %d passes, each as "
                                     "its reads land (graphs with a device plan or the PCIe balance keep one pass)\n",
                             n12_mg_n(), n12_mg_n());
            }
        }
'''
_MGV_SLOT_OLD = 'void Verifier::set_plan_slot(int grp) {\n    const int64_t cap = sink_.cap;\n'
_MGV_SLOT_NEW = ('void Verifier::set_plan_slot(int grp) {\n'
                 '    n12_mg_step(this, grp, (uint32_t) (cur_layer_ + 1));   // n12 miss-groups: this step\'s counts start at 0\n'
                 '    const int64_t cap = sink_.cap;\n')
_MGV_RAISE_OLD = 'void Verifier::raise_flag(uint32_t* flag, uint32_t value) {\n'
_MGV_RAISE_NEW = ('void Verifier::raise_flag(uint32_t* flag, uint32_t value) {\n'
                  '    n12_mg_on_b(flag, value);   // n12 miss-groups: the group flags rise no later than flag B\n')
_MGV_WIN_OLD = ('    *(volatile uint32_t*) h_flagB_ = 0;\n'
                '    if (g_ps5_pred.owner == this) {   // STRATA_PS5_PRED_DIAG: only this window\'s predictions count\n')
_MGV_WIN_NEW = ('    *(volatile uint32_t*) h_flagB_ = 0;\n'
                '    n12_mg_window(this, T, true);   // n12 miss-groups: this window\'s group flags start at 0\n'
                '    if (g_ps5_pred.owner == this) {   // STRATA_PS5_PRED_DIAG: only this window\'s predictions count\n')
_MGV_BATCH_OLD = ('    *(volatile uint32_t*) h_flagB_ = 0;\n'
                  '    std::atomic_thread_fence(std::memory_order_seq_cst);\n'
                  '    last_t_ = S;\n')
_MGV_BATCH_NEW = ('    *(volatile uint32_t*) h_flagB_ = 0;\n'
                  '    n12_mg_window(this, S, false);   // n12 miss-groups: a batch window holds no group nodes\n'
                  '    std::atomic_thread_fence(std::memory_order_seq_cst);\n'
                  '    last_t_ = S;\n')
_MGV_REL_OLD = ('    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_, hflag_in_h_})   // + an overlapped split\'s hand-off wait\n'
                '        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;\n')
_MGV_REL_NEW = _MGV_REL_OLD + '    n12_mg_release(this);   // n12 miss-groups: the group flags too\n'
_MGV_POST_OLD = ('            stamp(l, 20, grp);\n'
                 '            if (device_plan_) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);\n')
_MGV_POST_NEW = r'''            stamp(l, 20, grp);
            // n12 miss-groups (STRATA_PS5_MISS_GROUPS=N): groups 1..N-1 of the missed experts, each after its own flag
            // (up no later than flag B): its count to a spare word of the device plan, the plan again unless the group is
            // empty, then the group in its segment of ptr2 / start2, launched as the B group below
            if (n12_mg_nodes(this, T, batch_rec_, !device_plan_ && sink_.demand_overlap && !sink_.demand_split &&
                                                      sink_.pcie_mode == 1 && m_bal_ == nullptr, capx))
                for (int k = 1; k < n12_mg_n(); ++k) {
                    int32_t* gn = pl + plan_i32_ + k;
                    wait_copy_i32_from_mapped(g_n12_mg.m + k, ring, gn, (const int32_t*) (g_n12_mg.m + 8 + 4 * grp + k), 1, cs);
                    copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_,
                                                (const uint32_t*) gn, 0u, cs);
                    const int64_t seg = capx / n12_mg_n() * k;
                    grouped(p_ptr2 + seg, p_start2 + seg, gn, kPcieGroupRows, hit_out, false);
                }
            if (device_plan_) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);
'''

PATCHES['miss-groups'] = dict(
    edits=[(ES, [(_MG_RD_OLD, MG_TRACKER + _MG_RD_OLD),
                 (_MG_HOOK_OLD, _MG_HOOK_NEW),
                 (_MG_BIND_OLD, _MG_BIND_NEW),
                 (_MG_DONE_OLD, _MG_DONE_NEW),
                 (_MG_BEGIN_OLD, _MG_BEGIN_NEW),
                 (_MG_PLAN_OLD, _MG_PLAN_NEW),
                 (_MG_FINISH_OLD, _MG_FINISH_NEW)]),
           (VER, [(_MGV_DEF_OLD, _MGV_DEF_NEW),
                  (_MGV_INIT_OLD, _MGV_INIT_NEW),
                  (_MGV_SLOT_OLD, _MGV_SLOT_NEW),
                  (_MGV_RAISE_OLD, _MGV_RAISE_NEW),
                  (_MGV_WIN_OLD, _MGV_WIN_NEW),
                  (_MGV_BATCH_OLD, _MGV_BATCH_NEW),
                  (_MGV_REL_OLD, _MGV_REL_NEW),
                  (_MGV_POST_OLD, _MGV_POST_NEW)])],
    objects=[])
