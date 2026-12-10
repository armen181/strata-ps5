"""up_cache: cache admission, hot-extension keep, 16 KiB-aligned expert blobs (strata-ps5, 1 Dec 2026).

Three opt-in patches for q38_variant_build.py, written against r41 (console/variants/r41.txt: every anchor below is
text after r41's 47 patches). Each applies alone after r41 and in any order with the other two. With their variables
unset the engine runs the code it ran before (new code sits behind a static env flag; the only reshaped statements are
a loop header whose extra iterations never happen unset, two `if` conditions that gain `&& !keep`, and a `const` that
loses its qualifier). Tools in 15-upstream/cache/ (all CPU only): bpt_sim_admit.py, q38_align_pack.py,
nvme_alignbench.c. Nothing here was compiled: this PC has no ROCm (unverified; see "Risks" per patch).

admit-bypass  STRATA_PS5_ADMIT_BYPASS=1 (needs STRATA_PS5_SPILL_POOL=N > 0, STRATA_PS5_DEMAND_POLICY=cycle-frequency)
    What: a demand miss whose eviction score is below the score of the victim its reservation would evict is read into a
      spill buffer of r41's spill-pool and NOT cached; the victim stays. An empty victim slot always admits. The
      candidates of a layer are deferred to the end of that layer, so the misses that find no slot at all (the
      spill-pool's own case) take spill buffers first; a candidate with no buffer free is admitted as before. Only on
      the planned demand path without the split callback (the served one: STRATA_PS5_DEMAND_AHEAD is set). Spill
      buffers count as direct-read destinations once this has used one (registered, 4 KiB-aligned, one per read), so a
      layer with a bypassed miss keeps the direct-to-slot reads. Log: "admit-bypass N: layer L expert E read past the
      cache" at N = 1..4 and powers of two.
    Files: v/t5/tail-build/include/strata/core/demand_slots.hpp (DemandSlots::admit_would_lose, the victim scan of
      reserve() without the reservation), v/t5/tail-build/expert_source.cpp (helpers, ps5_hot_contains,
      retain_demands_impl's reservation loop). Only the tail-build copy of demand_slots.hpp gets the method:
      expert_source.cpp is its only caller, and a new inline member function changes no object layout, so the other
      two copies (included by generate.cpp / verify.cpp and prefill.cpp) need no edit and their objects no rebuild.
    Why: project-maya PR #1208 commit bfd36b9c (ik2 IK2_LFU, MIT), claimed on an RTX 3070 8 GB: 219.8 -> 192.6 MiB per
      token fetched, decode +8.2%, greedy output bit-exact.
    Simulated first (cache/bpt_sim_admit.py, reusing 02-bytes-per-token/bpt_sim.py unchanged) on the four recorded RTR1
      traces (Strata-analysis ps5/02-bytes-per-token/results/traces: IQ3_S, 11 Nov bpt1 build, ECAP 16 / tail rank 6
      era, 768 MiB hot extension, 1,000 decode tokens each), replayed from the hot-extension snapshot with read-ahead 4
      as gate G1 does; the baseline reproduces seed 7's measured 105.2 MB/token as 105.04. MB/token, no admission ->
      with admission:
        rule                          seed 7          seed 11         seed 13         seed 19
        score count/age (cf)          105.04 +0.00%   111.10 +0.00%   105.94 -0.00%   106.34 -0.01%   30-155 bypasses
        score, served CF_SHAPE=2      104.69 +0.00%   110.45 +0.00%   104.35 +0.00%   105.44 +0.00%   0-2 bypasses
        raw counts (Maya-like LFU)    +2.09%          +2.23%          +2.08%          +2.08%          (shape 2: +1.2..+1.8%)
      A spill pool of 16, 48 or unlimited gives the same numbers. Reason: our eviction score ages (count / age, or
      (count - 0.5) / age^2) and the victim is the lowest-scoring slot of a 2,400-slot cache, which almost always
      scores below a key demanded right now (age 1). Maya's IK2_LFU score is a raw count with no age; that rule bites,
      and on our traces it reads more, not less. Expected gain for us: none. Low priority: build it only to confirm.
    Risks: none to the answers (a bypassed expert is computed from its spill buffer by the same kernels; the plan, the
      hot/cold grouping and the summation order are unchanged). The spill buffers are reused layer by layer (the
      spill-pool argument: the host plans layer L+1 only after the GPU rang L+1's doorbell, after layer L's expert
      kernels), which spill-pool exercised rarely and this would exercise often: check the answer hashes. Pool size:
      a layer may defer up to ~40 misses in exact mode (2.66 MB each on IQ3_S layer 47); STRATA_PS5_SPILL_POOL=48 pins
      128 MB; with fewer buffers the rest is admitted. Not compiled here.
    Test on the console: the 4 answer hashes of docs/08-benchmark.md (p8k, seeds 7 13 11 19, fresh servers) with
      STRATA_PS5_ADMIT_BYPASS=1 STRATA_PS5_SPILL_POOL=48 on r42; an interleaved A/B against the same binary unset:
      decode t/s, decode_mb_per_tok, the log's bypass count. Offline: python3 -I cache/bpt_sim_admit.py TRACE.rtr1 ...

hot-keep  STRATA_PS5_HOT_KEEP=1 (with STRATA_PS5_SERVE_RELEASE_PREFILL=1 and STRATA_PS5_DECODE_HOT_MIB, as served)
    What: the decode-only hot extension becomes a stack of separately registered chunks (STRATA_PS5_HOT_KEEP_CHUNK_MIB,
      default 512) instead of one region. A request no longer closes it at its start and rebuilds it empty after its
      prompt. Once the prompt's chunk size is known (after the adaptive-chunk step, before the workspace rebuild) every
      chunk is kept if the prompt's measured need fits beside them, else whole chunks go back from the top until it does:
        need = the workspace rebuild of this chunk size (only if this request rebuilds it; MemAvailable and device
               free measured around init_prompt_paths in this process)
             + max(the rest of a prompt phase without K/V growth, measured in this process,
                   STRATA_PS5_HOT_KEEP_MARGIN_MIB, default 512)
        kept while MemAvailable >= need + STRATA_PS5_HOT_KEEP_FLOOR_MIB (default 1024) and device free >= the
             workspace's device need + STRATA_PS5_HOT_KEEP_DEV_MARGIN_MIB (default 256)
      All of it is released, as before, when the prompt may grow the lazy K/V (n + chunk + 64 > pinned cells), when
      this chunk size's workspace was never measured in this process (so a server's first request, and the first short
      prompt after long ones, behave as today), or when nothing is held. After the prompt (workspace released) the K/V
      is pinned first as STRATA_PS5_HOT_ADAPT does (the top chunks give way to it), then new chunks go on top, up to
      STRATA_PS5_DECODE_HOT_MIB and what fits (ps5_hot_adapt_size with STRATA_PS5_HOT_ADAPT; inside, always the
      STRATA_PS5_HOT_ADAPTIVE rule: STRATA_PS5_HOT_FLOOR_MIB + STRATA_PS5_HOT_GROWTH_MIB, the GTT line, the device
      margin; per chunk the admission's GTT / device / STRATA_PS5_RAM_RESERVE_MIB checks, paced first touch and the
      mapped-alias byte check). hot-adapt's decode-time K/V growth path (release all, grow, re-admit) works unchanged
      on chunks. A prompt that runs beside kept chunks also finds the kept experts (resident_blob / device_alias consult
      the demand cache), so it reads fewer blobs from the SSD.
      Logs: "hot extension: X of Y MiB kept through this prompt (...)", "hot extension for decode: X MiB kept with its
      contents + Y MiB new", "PS5 mapped hot extension: N bytes added/released ... (STRATA_PS5_HOT_KEEP)".
    Files: v/t5/tail-build/expert_source.cpp (chunk state, ps5_hot_host / ps5_hot_device / ps5_hot_contains,
      FileExpertSource::close, a chunk branch at the top of ps5_decode_hot, n15_hot_keep_bytes()),
      v/t5/loan-chunk1024-build/generate.cpp (measurement helpers, the request-start decision, the post-prompt top-up).
    Why: the close/rebuild costs ~1.5 s per request with a 4.6 GiB extension (posix_memalign + paced memset +
      cudaHostRegister) and starts each decode with an empty extension (refilled from the SSD). Sources: project-maya
      PRs #1432 (HY4_LEND, "a prompt takes back only the room its chunk needs"; claimed decode +34% / +63% on 2x Quadro
      RTX 5000) and #1311 (--lend), MIT: the same idea the other way round (there the idle prompt arena is lent to
      experts between prompts). Expected: ~0 on the p8k benchmark (a server's first request has nothing to keep); on
      follow-up turns a shorter time to first token (no full rebuild) and a warm cache in the first decode windows.
      Unmeasured.
    Risks (safety first; the console has ~650-960 MiB free at peak): chunks are kept only where measured needs leave
      room above a 1 GiB floor, never for a prompt that may grow the K/V; the layer-major prompt, the lazy K/V and the
      chunk admission keep their own RAM guards (they decline rather than fail). Residual: (1) a prompt phase whose
      transient peak exceeds what was measured at its end plus the 512 MiB margin (raise STRATA_PS5_HOT_KEEP_MARGIN_MIB
      if `min_available` drops); (2) a workspace rebuild that still fails for memory ends the request ("ERR PS5 prompt
      rebuild failed"), as it would today; (3) chunks given back for a prompt come back cold after it; (4) not
      compiled here. Unset, the single-region code runs.
    Test on the console: (a) r42 with STRATA_PS5_HOT_KEEP unset reproduces the 4 hashes; (b) set, the 4 hashes (each a
      fresh server's first request: must equal unset) and `min_available`; (c) follow-ups: 06-turns/q38_turns_check.py
      --fixture p8k (3 turns) with and without: TTFT of turns 2-3, `min_available`, decode t/s and MB/token of turn 2,
      the "kept through this prompt" lines; (d) a long second prompt after a short one in one server (e.g. p2k then
      p32k) must release all ("may grow the K/V") and finish; (e) 15-upstream/q38_memcheck.sh around (c).

blob-align  STRATA_PS5_BLOB_ALIGN=16384 (a power of two, 4096..1048576; anything else: off, with a warning)
    What: the engine reads experts.bin with every expert blob on an N-byte boundary: layer l's blobs are
      stride = round_up(blob, N) apart and the layer starts where the previous layer's padded blobs end. It computes
      these offsets itself from native_experts.txt (which stays the original: the layout loader requires contiguous
      offsets), checks that experts.bin has exactly the aligned size (else it refuses to start, so a packed file with
      the variable, or an aligned file without it, never runs), and uses the stride wherever FileExpertSource addresses
      the file: open (offsets, size, mapping), mapped_blob, read_direct (the direct-cache and direct-stage checks and
      the request windows on Linux; the identical Windows line too) and the page-cache release after the cache
      complement is built. Still one read of blob bytes per expert, now from an aligned offset; slot sizes, O_DIRECT
      rounding (512 B direct, 4 KiB otherwise) and stage buffers are unchanged.
      The pack: python3 -I cache/q38_align_pack.py /data/models/qwen38-iq3-s/contiguous-pack writes contiguous-pack-a16/
      beside it (never overwrites; checks free space; reads every blob back from the drive and compares it with the
      source; native_experts.txt and the rest are symlinks). Point the config's pack/experts path at it. A mirror drive
      (STRATA_PS5_MIRROR) must then hold a copy of the aligned file.
    Files: v/t5/tail-build/expert_source.cpp only.
    Why: a DRAM-less NVMe with a 16 KiB indirection unit reads whole units; a blob that starts mid-unit costs one more
      unit. Upstream: Inkling's 16 KiB-aligned .strata v1.1/v2 files (engine/src/inkling2/ink_cold_store.hpp on main,
      STRATA_INK_COLD_16K, "zero NVMe 16K IU read-amp"). Expected for IQ3_S (its native_experts.txt): 0.33% fewer
      16 KiB units per blob read on average; padding 213.5 MiB (0.45% of the file). That is the ceiling if the drive
      charges whole units; unknown otherwise. Run cache/nvme_alignbench.c on the console first (read only, ~2 min):
      if 16 KiB-aligned 2,176,000-byte reads are not faster than shifted ones, do not build the 50 GB copy.
    Risks: none to the answers (the same bytes; the size check refuses a pack/variable mismatch). A read path added
      later that computes `layer_offsets_[l] + e * blob` itself (e.g. another area's late-read or read-ahead code)
      must use n15_blob_stride(blob), or it reads wrong bytes from the aligned pack: grep layer_offsets_ after merging.
      Conversation checkpoints made on the packed pack do not match the aligned one (the model fingerprint reads
      experts.bin's head and tail): expected, they are rebuilt. Not compiled here.
    Test on the console: nvme_alignbench first; then the pack (~50 GB written and read back); then r42 + the aligned
      pack + STRATA_PS5_BLOB_ALIGN=16384: the 4 answer hashes, and an interleaved A/B against the packed pack with the
      variable unset: decode t/s and MB/token (MB/token must be equal; only t/s may move).
"""

ES = 'v/t5/tail-build/expert_source.cpp'
DS = 'v/t5/tail-build/include/strata/core/demand_slots.hpp'
GEN = 'v/t5/loan-chunk1024-build/generate.cpp'

# Shared anchors. Every patch below inserts before or after them and leaves them intact, so the three patches apply in
# any order.
_TOP = ('// One private serial engine/source. No public class fields or vtable change.\n'
        'struct Ps5HotExtension {\n')
_CONTAINS = 'bool ps5_hot_contains(const void* owner,uintptr_t p,uint64_t n) {\n'

# ------------------------------------------------------------------------------------------------------- admit-bypass
_AB_DS_OLD = '    const Slot& slot(size_t q) const { return slots_.at(q); }\n'
_AB_DS_NEW = r'''    // 15-upstream admit-bypass (STRATA_PS5_ADMIT_BYPASS=1, opt-in; the rule of project-maya bfd36b9c, MIT): true when
    // reserve(key,bytes) would now evict an occupied slot whose owner scores above `key` itself. The victim is chosen as
    // reserve() chooses it; nothing changes but the priority cache, which reserve() fills the same way.
    bool admit_would_lose(size_t key, uint64_t bytes) {
        if (counts_.empty() || key >= index_.size() || !bytes || index_[key] != none) return false;
        if (prepared_event_!=policy_event_) {
            for (size_t q=0;q<slots_.size();++q) priority_[q]=score(slots_[q].owner);
            prepared_event_=policy_event_;
        }
        static const bool extra_fit=[] {
            const char* v=std::getenv("STRATA_PS5_DECODE_HOT_MIB");return v && std::strtoull(v,nullptr,10)>0;
        }();
        size_t best = none;
        for (size_t q = 0; q < slots_.size(); ++q) {
            const Slot& s = slots_[q];
            if (!s.ready || s.epoch == epoch_ || s.capacity < bytes) continue;
            if (extra_fit && best!=none && s.capacity!=slots_[best].capacity) {
                if (s.capacity<slots_[best].capacity) best=q;
                continue;
            }
            if (best == none || (s.owner == none && slots_[best].owner != none) ||
                ((s.owner == none) == (slots_[best].owner == none) &&
                 prefer(s,slots_[best],q,best))) best = q;
        }
        return best != none && slots_[best].owner != none && score(key) < priority_[best];
    }
''' + _AB_DS_OLD

_AB_HELPERS = r'''// ---- 15-upstream admit-bypass (STRATA_PS5_ADMIT_BYPASS=1, opt-in; project-maya bfd36b9c, MIT): a demand miss that scores
// below the victim it would evict is read into a spill buffer (STRATA_PS5_SPILL_POOL) instead of the cache. n15_spill_range:
// the pool's bytes once this has used it, a legal direct-read destination like a cache slot (registered, 4 KiB-aligned
// buffers of the largest blob, one read each).
bool n15_admit_bypass_on() {
    static const bool on=[]{const char* v=std::getenv("STRATA_PS5_ADMIT_BYPASS");return v && v[0]=='1' && !v[1];}();
    return on;
}
struct N15SpillRange { uintptr_t base=0; uint64_t bytes=0; } n15_spill_range;
uint64_t n15_ab_bypassed=0;
'''

_AB_CONTAINS_NEW = _CONTAINS + r'''    if (n15_spill_range.bytes && p>=n15_spill_range.base && p-n15_spill_range.base<=n15_spill_range.bytes &&
        n<=n15_spill_range.bytes-(p-n15_spill_range.base)) return true;   // 15-upstream admit-bypass: a spill buffer
'''

_AB_LOOP_OLD = '''        for (size_t j = 0; j < n; ++j) {
            if (joined[j]) continue;
            const size_t i = (size_t)layer * (size_t)n_expert_ + (size_t)experts[j];
            if (demand_slots_.find(i) != detail::DemandSlots::none) continue;
            size_t victim = detail::DemandSlots::none;
'''
_AB_LOOP_NEW = r'''        // 15-upstream admit-bypass (STRATA_PS5_ADMIT_BYPASS=1): a miss that would evict a better-scoring expert is deferred
        // to the end of this layer, then read into a free spill buffer and not cached; with no buffer free it is admitted
        // as before. Unset, the deferred list stays empty and this is the old loop over j.
        std::vector<size_t> n15_ab_late;
        for (size_t n15_jj = 0; n15_jj < n + n15_ab_late.size(); ++n15_jj) {
            const size_t j = n15_jj < n ? n15_jj : n15_ab_late[n15_jj - n];
            if (joined[j]) continue;
            const size_t i = (size_t)layer * (size_t)n_expert_ + (size_t)experts[j];
            if (demand_slots_.find(i) != detail::DemandSlots::none) continue;
            if (plan && !progress && n15_admit_bypass_on()) {
                if (n15_jj < n) {
                    if (demand_slots_.admit_would_lose(i,bytes)) { n15_ab_late.push_back(j); continue; }
                } else {
                    uint8_t *ab_host = nullptr, *ab_dev = nullptr;
                    if (n12_spill_take(*std::max_element(layer_blob_bytes_.begin(), layer_blob_bytes_.end()), bytes,
                                       &ab_host, &ab_dev)) {
                        n15_spill_range = {(uintptr_t) g_n12_spill.host, g_n12_spill.slot * (uint64_t) g_n12_spill.count};
                        fills.push_back({detail::DemandSlots::none, layer, experts[j], ab_host});
                        aliases[j] = (unsigned long long) ab_dev;
                        pending[j] = 1;
                        ++n15_ab_bypassed;
                        if (n15_ab_bypassed <= 4 || (n15_ab_bypassed & (n15_ab_bypassed - 1)) == 0)
                            std::fprintf(stderr, "strata PS5: admit-bypass %llu: layer %lld expert %d read past the cache "
                                                 "(STRATA_PS5_ADMIT_BYPASS)\n", (unsigned long long) n15_ab_bypassed,
                                         (long long) layer, (int) experts[j]);
                        continue;
                    }
                }
            }
            size_t victim = detail::DemandSlots::none;
'''

PATCHES = {
    'admit-bypass': dict(edits=[
        (DS, [(_AB_DS_OLD, _AB_DS_NEW)]),
        (ES, [(_TOP, _AB_HELPERS + _TOP),
              (_CONTAINS, _AB_CONTAINS_NEW),
              (_AB_LOOP_OLD, _AB_LOOP_NEW)]),
    ], objects=[]),
}

# ----------------------------------------------------------------------------------------------------------- hot-keep
_HK_HELPERS = r'''// ---- 15-upstream hot-keep (STRATA_PS5_HOT_KEEP=1, opt-in; the idea of project-maya #1432 / #1311, MIT): the decode-only
// hot extension is a stack of separately registered chunks (STRATA_PS5_HOT_KEEP_CHUNK_MIB, default 512), not one region.
// ps5_decode_hot(false, keep) gives back whole chunks from the top until at most `keep` bytes remain (0: all of them);
// ps5_decode_hot(true, add) puts up to `add` more bytes of chunks on top. The chunks that stay keep their slots and
// contents across requests. Unset: n15_keep stays empty with a null owner, and every path is the old one.
struct N15HotChunk { uint8_t* host=nullptr; const uint8_t* device=nullptr; uint64_t start=0,bytes=0; size_t first_slot=0; };
struct N15HotKeep { const void* owner=nullptr; std::vector<N15HotChunk> chunks; uint64_t bytes=0; size_t cycle=0; } n15_keep;
bool n15_hot_keep_on() {
    static const bool on=[]{const char* v=std::getenv("STRATA_PS5_HOT_KEEP");return v && v[0]=='1' && !v[1];}();
    return on;
}
const N15HotChunk* n15_keep_chunk(const void* owner,uint64_t off) {
    if (n15_keep.owner!=owner) return nullptr;
    for (const auto& c:n15_keep.chunks) if (off>=c.start && off-c.start<c.bytes) return &c;
    return nullptr;
}
'''

_HK_HOST_OLD = 'const uint8_t* ps5_hot_host(const void* owner,const uint8_t* base,uint64_t off) {\n'
_HK_HOST_NEW = _HK_HOST_OLD + r'''    if (n15_keep.owner==owner && !n15_keep.chunks.empty() && off>=n15_keep.chunks.front().start) {   // 15-upstream hot-keep
        const N15HotChunk* c=n15_keep_chunk(owner,off);
        return c ? c->host+(off-c->start) : nullptr;
    }
'''
_HK_DEV_OLD = 'const uint8_t* ps5_hot_device(const void* owner,const uint8_t* base,uint64_t off) {\n'
_HK_DEV_NEW = _HK_DEV_OLD + r'''    if (n15_keep.owner==owner && !n15_keep.chunks.empty() && off>=n15_keep.chunks.front().start) {   // 15-upstream hot-keep
        const N15HotChunk* c=n15_keep_chunk(owner,off);
        return c ? c->device+(off-c->start) : nullptr;
    }
'''
_HK_CONTAINS_NEW = _CONTAINS + r'''    if (n15_keep.owner==owner)   // 15-upstream hot-keep: inside one chunk of the kept extension
        for (const auto& c:n15_keep.chunks)
            if (p>=(uintptr_t)c.host && p-(uintptr_t)c.host<=c.bytes && n<=c.bytes-(p-(uintptr_t)c.host)) return true;
'''

_HK_EXTERN_OLD = 'std::atomic<uint64_t> demand_queued_early{0}, demand_queued_all{0};\n}\n'
_HK_EXTERN_NEW = _HK_EXTERN_OLD + r'''// 15-upstream hot-keep: the bytes the kept extension holds now (generate.cpp sizes a prompt and the top-up by it)
uint64_t n15_hot_keep_bytes() { return n15_keep.bytes; }
'''

_HK_CLOSE_OLD = '    if (ps5_hot.owner==this) {\n        std::string e;\n'
_HK_CLOSE_NEW = r'''    if (n15_keep.owner==this) {   // 15-upstream hot-keep: the kept chunks end with the source
        std::string e;
        if (cudaDeviceSynchronize()!=cudaSuccess || !ps5_decode_hot(false,0,e)) {
            std::fprintf(stderr,"PS5 hot extension cleanup failed: %s\n",e.c_str());std::abort();
        }
    }
''' + _HK_CLOSE_OLD

_HK_DH_OLD = ('    demand_ahead_cv_.wait(lock,[&]{return demand_ahead_pending_.empty();});\n'
              '    if (!enable) {\n')
_HK_DH_NEW = '    demand_ahead_cv_.wait(lock,[&]{return demand_ahead_pending_.empty();});\n' + r'''    if (n15_hot_keep_on()) {   // 15-upstream hot-keep: the extension as chunks (see n15_keep)
        const char* ka=std::getenv("STRATA_PS5_DEMAND_AHEAD");
        const bool k_bounded=hot_ahead && ka && ka[0]>='1' && ka[0]<='8' && !ka[1];
        if (!enable) {   // keep at most `requested` bytes (0: release all): whole chunks from the top
            const uint64_t before=n15_keep.bytes;
            while (!n15_keep.chunks.empty() && n15_keep.bytes>requested) {
                const N15HotChunk c=n15_keep.chunks.back();
                if (n15_keep.owner!=this || !demand_slots_.drop_tail_slots(c.first_slot)) {
                    err="hot extension ownership/pending teardown rejected (STRATA_PS5_HOT_KEEP)";return false;
                }
                if (cudaHostUnregister(c.host)!=cudaSuccess) {
                    (void)cudaGetLastError();err="hot extension unregister failed (STRATA_PS5_HOT_KEEP)";return false;
                }
                std::free(c.host);
                n15_keep.bytes-=c.bytes;
                n15_keep.chunks.pop_back();
            }
            if (n15_keep.chunks.empty()) n15_keep=N15HotKeep{};
            if (before!=n15_keep.bytes)
                std::fprintf(stderr,"PS5 mapped hot extension: %llu bytes released, %zu chunks (%llu bytes) kept with their "
                                    "slots and contents (STRATA_PS5_HOT_KEEP)\n",(unsigned long long)(before-n15_keep.bytes),
                             n15_keep.chunks.size(),(unsigned long long)n15_keep.bytes);
            return true;
        }
        const char* k_iq3s_env=std::getenv("STRATA_PS5_IQ3S_PHASE");
        const bool k_iq3s=k_iq3s_env && std::strcmp(k_iq3s_env,"1")==0 && n_expert_==512;
        const char* k_large_env=std::getenv("STRATA_PS5_IQ3S_LARGE_HOT");
        const bool k_large=k_iq3s && k_large_env && std::strcmp(k_large_env,"1")==0;
        const uint64_t k_large_max=[] { const char* m=std::getenv("STRATA_PS5_HOT_MAX_MIB"); const long long x=m ? std::atoll(m) : 0;
                                        return x>=2304 && x<=6144 ? (uint64_t)x : (uint64_t)2304; }();
        const uint64_t k_max=(k_large ? k_large_max : 768ull)<<20;
        const auto k_gate=[&](bool admitted) {   // as the admission below: the prediction gate opens for decode
            const char* hs=std::getenv("STRATA_PS5_HOT_SOFT");
            if (k_bounded && (admitted || (hs && hs[0]=='1'))) { demand_ahead_layer_=-1; demand_ahead_closed_=false; }
        };
        if (!demand_active_ || ps5_hot.owner || !complement_registered_ || !complement_pinned_ || !complement_device_ ||
            demand_cold_arena_ || !role_ptr_.empty() || n_layers_!=48 || (n_expert_!=256 && !k_iq3s) ||
            !ka || (std::strcmp(ka,"0") && !k_bounded)) {
            k_gate(false);
            err="hot extension (STRATA_PS5_HOT_KEEP) requires serial mapped 48-layer Coder or explicit IQ3_S512 phase, "
                "prediction off or explicit bounded hot-ahead";
            return false;
        }
        // what may be added: under the cap, and what fits above STRATA_PS5_HOT_FLOOR_MIB + STRATA_PS5_HOT_GROWTH_MIB of
        // RAM, under the GTT line and the device margin (the STRATA_PS5_HOT_ADAPTIVE rule, applied here always)
        uint64_t want=std::min<uint64_t>(requested,k_max>n15_keep.bytes ? k_max-n15_keep.bytes : 0);
        {
            uint64_t av=0,cm=0,gt=0;
            size_t fd=0,td=0;
            std::ifstream gf("/sys/class/drm/card0/device/mem_info_gtt_used");
            if (!available_memory_bytes(av,&cm) || !(gf>>gt) || cudaMemGetInfo(&fd,&td)!=cudaSuccess) {
                (void)cudaGetLastError();want=0;
            } else {
                const uint64_t floor_b=ps5_env_mib("STRATA_PS5_HOT_FLOOR_MIB",1024,256,8192)+
                                       ps5_env_mib("STRATA_PS5_HOT_GROWTH_MIB",192,1,4096);
                const uint64_t ram=std::min(av,cm),gline=n12_hot_gtt_line();
                uint64_t fit=ram>floor_b ? ram-floor_b : 0;
                fit=std::min<uint64_t>(fit,gt<gline ? gline-gt : 0);
                const long long dm=n12_hot_dev_margin_mib(257);
                if (dm>=0) fit=std::min<uint64_t>(fit,(uint64_t)fd>((uint64_t)dm<<20) ? (uint64_t)fd-((uint64_t)dm<<20) : 0);
                want=std::min(want,fit);
            }
        }
        const uint64_t chunk_b=ps5_env_mib("STRATA_PS5_HOT_KEEP_CHUNK_MIB",512,64,4096);
        const uint64_t reserve=ps5_env_mib("STRATA_PS5_RAM_RESERVE_MIB",1280,256,8192);
        const uint64_t big=*std::max_element(layer_blob_bytes_.begin(),layer_blob_bytes_.end());
        uint64_t added=0;
        std::string why;
        while (want>added && want-added>=big) {
            const uint64_t room=std::min<uint64_t>(chunk_b,want-added);
            std::vector<uint64_t> caps;
            uint64_t actual=0;
            size_t cycle=n15_keep.cycle;
            if (n15_keep.chunks.empty()) {   // STRATA_PS5_HOT_LARGE_EXTRA: its largest slots first, as the admission below
                const char* lx=std::getenv("STRATA_PS5_HOT_LARGE_EXTRA");
                const long nx=lx ? std::strtol(lx,nullptr,10) : 0;
                for (long i=0;i<nx && big<=room-actual;++i) { caps.push_back(big);actual+=big; }
            }
            for (;;) {   // the original capacity mix: layer 0..47 sizes in turn, continued from the chunk below
                const uint64_t nb=layer_blob_bytes_[cycle];
                if (nb>room-actual) break;
                caps.push_back(nb);actual+=nb;cycle=(cycle+1)%48;
            }
            if (caps.empty()) break;
            const uint64_t allocation=(actual+4095)&~4095ull;
            uint64_t available=0,commit=0,gtt=0;
            size_t free_device=0,total_device=0;
            std::ifstream gtt_file("/sys/class/drm/card0/device/mem_info_gtt_used");
            const long long dm=n12_hot_dev_margin_mib(256);
            if (!(gtt_file>>gtt) || gtt>n12_hot_gtt_line() || allocation>n12_hot_gtt_line()-gtt ||
                cudaMemGetInfo(&free_device,&total_device)!=cudaSuccess || (dm>=0 && free_device<allocation+((uint64_t)dm<<20)) ||
                !available_memory_bytes(available,&commit) || std::min(available,commit)<allocation+reserve) {
                (void)cudaGetLastError();why="GTT/device/RAM reserve";break;
            }
            void* raw=nullptr;
            if (posix_memalign(&raw,4096,(size_t)allocation) || !raw) { why="aligned allocation";break; }
            auto* host=(uint8_t*)raw;
            bool touched=true;
            for (uint64_t at=0;at<allocation;at+=32ull<<20) {   // paced first touch, as the admission below
                const uint64_t m=std::min<uint64_t>(32ull<<20,allocation-at);
                if (!available_memory_bytes(available,&commit) || std::min(available,commit)<m+reserve) { touched=false;break; }
                std::memset(host+at,0,(size_t)m);
            }
            if (!touched) { std::free(raw);why="paced first-touch reserve";break; }
            if (cudaHostRegister(raw,(size_t)allocation,cudaHostRegisterMapped|cudaHostRegisterPortable)!=cudaSuccess) {
                (void)cudaGetLastError();std::free(raw);why="host registration";break;
            }
            void* alias=nullptr;
            if (cudaHostGetDevicePointer(&alias,raw,0)!=cudaSuccess || !alias) {
                (void)cudaGetLastError();(void)cudaHostUnregister(raw);std::free(raw);why="device alias";break;
            }
            uint8_t check[256];
            for (size_t i=0;i<sizeof(check);++i) host[i]=(uint8_t)(17*i+23);
            bool same=cudaMemcpy(check,alias,sizeof(check),cudaMemcpyDeviceToHost)==cudaSuccess;
            for (size_t i=0;i<sizeof(check);++i) same=same && check[i]==(uint8_t)(17*i+23);
            if (!same) { (void)cudaGetLastError();(void)cudaHostUnregister(raw);std::free(raw);why="mapped-alias byte check";break; }
            const uint64_t start=complement_bytes_+n15_keep.bytes;   // logical offsets right above the chunks below
            const size_t first=demand_slots_.size();
            if (!demand_slots_.append_empty_region(start,caps)) {
                (void)cudaHostUnregister(raw);std::free(raw);why="logical slot bounds";break;
            }
            n15_keep.owner=this;
            n15_keep.chunks.push_back(N15HotChunk{host,(const uint8_t*)alias,start,actual,first});
            n15_keep.bytes+=actual;
            n15_keep.cycle=cycle;
            added+=actual;
        }
        if (added || !why.empty())
            std::fprintf(stderr,"PS5 mapped hot extension: %llu bytes added (%zu chunks, %llu bytes, total slots %zu)%s%s "
                                "(STRATA_PS5_HOT_KEEP)\n",(unsigned long long)added,n15_keep.chunks.size(),
                         (unsigned long long)n15_keep.bytes,demand_slots_.size(),why.empty() ? "" : "; stopped at the ",
                         why.c_str());
        k_gate(!n15_keep.chunks.empty());
        if (n15_keep.chunks.empty()) {
            err=std::string("hot extension (STRATA_PS5_HOT_KEEP): nothing admitted")+
                (why.empty() ? std::string(" (no room above the floor)") : "; the "+why+" check refused");
            return false;
        }
        return true;
    }
    if (!enable) {
'''

_HK_GEN_HELPERS_OLD = 'static uint64_t ps5_hot_adapt_size(uint64_t configured) {\n'
_HK_GEN_HELPERS_NEW = r'''// 15-upstream hot-keep (STRATA_PS5_HOT_KEEP=1, opt-in; expert_source.cpp keeps the decode-only extension as chunks):
// what the prompt phases of this process took from MemAvailable and from the device, measured, so that a request keeps
// only the chunks its prompt leaves room for. Nothing is kept for a prompt chunk size whose workspace was never measured.
namespace strata::core { uint64_t n15_hot_keep_bytes(); }
static bool n15_hot_keep() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PS5_HOT_KEEP"); return v != nullptr && v[0] == '1' && v[1] == 0; }();
    return on;
}
struct N15KeepMeasure {
    uint64_t ws[4] = {0, 0, 0, 0}, ws_dev[4] = {0, 0, 0, 0};   // the workspace rebuild by chunk 512/1024/2048/other
    uint64_t extra = 0;                // the rest of a prompt phase whose K/V did not grow (checkpoints, buffers)
    uint64_t a0 = 0, a_rebuilt = 0;    // MemAvailable at the keep decision and after the rebuild (0: none)
    uint64_t d0 = 0;                   // device free at the keep decision
    int64_t cells0 = -1;               // lazy K/V cells at the keep decision
    int ci = 3;
};
static N15KeepMeasure n15_km;
static int n15_chunk_index(int64_t chunk) { return chunk == 512 ? 0 : chunk == 1024 ? 1 : chunk == 2048 ? 2 : 3; }

''' + _HK_GEN_HELPERS_OLD

_HK_GEN_CLOSE_OLD = '''                if (ps5_decode_hot_bytes) {
                    if (ps5_decode_hot_bytes==UINT64_MAX || cudaDeviceSynchronize()!=cudaSuccess ||
'''
_HK_GEN_CLOSE_NEW = '''                if (ps5_decode_hot_bytes && !n15_hot_keep()) {   // 15-upstream hot-keep: decided below, after the chunk choice
                    if (ps5_decode_hot_bytes==UINT64_MAX || cudaDeviceSynchronize()!=cudaSuccess ||
'''

_HK_GEN_DECIDE_OLD = '''                if (ps5_pf_rebuild) {
                    const auto rebuild_t0 = Clock::now();
'''
_HK_GEN_DECIDE_NEW = r'''                // 15-upstream hot-keep (STRATA_PS5_HOT_KEEP=1): the extension's chunks stay through this prompt, slots and
                // contents, when its measured need fits beside them above STRATA_PS5_HOT_KEEP_FLOOR_MIB; else whole chunks go
                // back from the top until it does. A prompt that may grow the K/V, or whose workspace was never measured in
                // this process, releases all of it, as before.
                if (ps5_decode_hot_bytes && n15_hot_keep()) {
                    if (ps5_decode_hot_bytes == UINT64_MAX || cudaDeviceSynchronize() != cudaSuccess) {
                        std::printf("ERR PS5 hot extension close failed: invalid STRATA_PS5_DECODE_HOT_MIB or synchronize\n");
                        return 1;
                    }
                    const uint64_t kept = strata::core::n15_hot_keep_bytes();
                    const int ci = n15_chunk_index(o.prefill_chunk);
                    const bool kv_grows = strata::core::qsa_kv_host_lazy() &&
                                          (int64_t) n + (int64_t) o.prefill_chunk + 64 > strata::core::qsa_kv_host_lazy_cells();
                    const bool known = !ps5_pf_rebuild || n15_km.ws[ci] > 0;
                    const uint64_t margin = ps5_hot_adapt_env_mib("STRATA_PS5_HOT_KEEP_MARGIN_MIB", 512, 64, 8192) << 20;
                    const uint64_t floor_b = ps5_hot_adapt_env_mib("STRATA_PS5_HOT_KEEP_FLOOR_MIB", 1024, 256, 8192) << 20;
                    const uint64_t dev_margin = ps5_hot_adapt_env_mib("STRATA_PS5_HOT_KEEP_DEV_MARGIN_MIB", 256, 0, 8192) << 20;
                    const uint64_t need = (ps5_pf_rebuild ? n15_km.ws[ci] : 0) + std::max(n15_km.extra, margin);
                    const uint64_t need_dev = (ps5_pf_rebuild ? n15_km.ws_dev[ci] : 0) + dev_margin;
                    const uint64_t avail = ps5_hot_adapt_mem_available();
                    size_t fdev = 0, tdev = 0;
                    if (cudaMemGetInfo(&fdev, &tdev) != cudaSuccess) { (void) cudaGetLastError(); fdev = 0; }
                    uint64_t target = 0;   // the extension bytes this prompt keeps
                    if (kept > 0 && known && !kv_grows && avail > 0 && fdev > 0) {
                        const uint64_t short_ram = need + floor_b > avail ? need + floor_b - avail : 0;
                        const uint64_t short_dev = need_dev > (uint64_t) fdev ? need_dev - (uint64_t) fdev : 0;
                        const uint64_t give = std::max(short_ram, short_dev);
                        target = kept > give ? kept - give : 0;
                    }
                    if (!src.ps5_decode_hot(false, target, err)) {
                        std::printf("ERR PS5 hot extension close failed: %s\n", err.c_str());
                        return 1;
                    }
                    if (kept > 0)
                        std::fprintf(stderr, "strata PS5: hot extension: %llu of %llu MiB kept through this prompt (%s; need %llu MiB "
                                             "RAM + %llu MiB device, available %llu MiB, device free %llu MiB, floor %llu MiB) "
                                             "(STRATA_PS5_HOT_KEEP)\n",
                                     (unsigned long long) (strata::core::n15_hot_keep_bytes() >> 20), (unsigned long long) (kept >> 20),
                                     kv_grows ? "the prompt may grow the K/V: all released"
                                              : !known ? "this prompt chunk's workspace not measured yet: all released" : "measured",
                                     (unsigned long long) (need >> 20), (unsigned long long) (need_dev >> 20),
                                     (unsigned long long) (avail >> 20), (unsigned long long) ((uint64_t) fdev >> 20),
                                     (unsigned long long) (floor_b >> 20));
                    n15_km.a0 = ps5_hot_adapt_mem_available();
                    n15_km.d0 = 0;
                    if (cudaMemGetInfo(&fdev, &tdev) == cudaSuccess) n15_km.d0 = (uint64_t) fdev; else (void) cudaGetLastError();
                    n15_km.a_rebuilt = 0;
                    n15_km.cells0 = strata::core::qsa_kv_host_lazy() ? strata::core::qsa_kv_host_lazy_cells() : -1;
                    n15_km.ci = ci;
                }
''' + _HK_GEN_DECIDE_OLD

_HK_GEN_REBUILT_OLD = '''                    std::fprintf(stderr, "strata PS5 prompt workspace rebuilt in %.1f ms\\n",
                        std::chrono::duration<double,std::milli>(Clock::now()-rebuild_t0).count());
'''
_HK_GEN_REBUILT_NEW = _HK_GEN_REBUILT_OLD + r'''                    if (n15_hot_keep() && n15_km.a0) {   // 15-upstream hot-keep: what the workspace took (RAM, device)
                        const uint64_t a = ps5_hot_adapt_mem_available();
                        size_t fdev = 0, tdev = 0;
                        if (cudaMemGetInfo(&fdev, &tdev) != cudaSuccess) { (void) cudaGetLastError(); fdev = 0; }
                        n15_km.a_rebuilt = a;
                        if (a > 0)
                            n15_km.ws[n15_km.ci] = std::max<uint64_t>(n15_km.ws[n15_km.ci], n15_km.a0 > a ? n15_km.a0 - a : 1);
                        if (fdev > 0 && n15_km.d0 > 0)
                            n15_km.ws_dev[n15_km.ci] = std::max<uint64_t>(n15_km.ws_dev[n15_km.ci],
                                                                          n15_km.d0 > (uint64_t) fdev ? n15_km.d0 - (uint64_t) fdev : 0);
                    }
'''

_HK_GEN_RELEASE_OLD = '''                (void)cudaMemGetInfo(&free_before,&total);
                ps5_pf_streamed += sp.chain_experts_streamed();
                sp.reset();
                ps5_pf_rebuild = true;
                if (ps5_decode_hot_bytes) {
'''
_HK_GEN_RELEASE_NEW = r'''                (void)cudaMemGetInfo(&free_before,&total);
                // 15-upstream hot-keep: the rest of this prompt phase (beside the workspace), when its K/V did not grow
                if (n15_hot_keep() && n15_km.a0 &&
                    (!strata::core::qsa_kv_host_lazy() || strata::core::qsa_kv_host_lazy_cells() == n15_km.cells0)) {
                    const uint64_t base = n15_km.a_rebuilt ? n15_km.a_rebuilt : n15_km.a0;
                    const uint64_t a1 = ps5_hot_adapt_mem_available();
                    if (a1 > 0 && base > a1) n15_km.extra = std::max(n15_km.extra, base - a1);
                }
                n15_km.a0 = 0;
                ps5_pf_streamed += sp.chain_experts_streamed();
                sp.reset();
                ps5_pf_rebuild = true;
                if (ps5_decode_hot_bytes && n15_hot_keep()) {
                    // 15-upstream hot-keep: the K/V first, as STRATA_PS5_HOT_ADAPT does (the top chunks give way to it), then
                    // new chunks on top of the kept ones, up to STRATA_PS5_DECODE_HOT_MIB and what fits
                    static const bool hot_soft_k=[]{const char* v=std::getenv("STRATA_PS5_HOT_SOFT");return v && v[0]=='1';}();
                    if (ps5_hot_adapt_on() && strata::core::qsa_kv_host_lazy()) {
                        static const int64_t kv_ahead_k=(int64_t)ps5_hot_adapt_env_mib("STRATA_PS5_HOT_ADAPT_KV_AHEAD",8192,0,131072);
                        const int64_t kv_end=std::min<int64_t>((int64_t)n+std::min<int64_t>((int64_t)max_new,kv_ahead_k)+64,
                                                               o.max_context);
                        while (kv_end>strata::core::qsa_kv_host_lazy_cells() && !strata::core::qsa_kv_host_lazy_grow(kv_end)) {
                            const uint64_t k=strata::core::n15_hot_keep_bytes();
                            if (k==0) {
                                std::fprintf(stderr,"strata PS5: the K/V could not be pinned to %lld cells before decode; it grows "
                                                    "per window (STRATA_PS5_HOT_KEEP)\n",(long long)kv_end);
                                break;
                            }
                            if (!src.ps5_decode_hot(false,k-1,err)) {   // the top chunk goes
                                std::printf("ERR PS5 hot extension close failed: %s\n",err.c_str());return 1;
                            }
                        }
                    }
                    const uint64_t kept=strata::core::n15_hot_keep_bytes();
                    uint64_t add=ps5_decode_hot_bytes!=UINT64_MAX && ps5_decode_hot_bytes>kept ? ps5_decode_hot_bytes-kept : 0;
                    if (ps5_hot_adapt_on()) add=std::min<uint64_t>(add,ps5_hot_adapt_size(ps5_decode_hot_bytes));
                    err.clear();
                    if (!src.ps5_decode_hot(true,add,err)) {
                        if (!hot_soft_k) { std::printf("ERR PS5 hot extension admit failed: %s\n",err.c_str());return 1; }
                        std::fprintf(stderr,"strata PS5: hot extension not admitted for this request (%s); decoding without it "
                                            "(STRATA_PS5_HOT_SOFT)\n",err.c_str());
                    }
                    const uint64_t now_b=strata::core::n15_hot_keep_bytes();
                    std::fprintf(stderr,"strata PS5: hot extension for decode: %llu MiB kept with its contents + %llu MiB new "
                                        "(STRATA_PS5_HOT_KEEP)\n",(unsigned long long)(kept>>20),
                                 (unsigned long long)((now_b>kept ? now_b-kept : 0)>>20));
                }
                if (ps5_decode_hot_bytes && !n15_hot_keep()) {
'''

PATCHES['hot-keep'] = dict(edits=[
    (ES, [(_TOP, _HK_HELPERS + _TOP),
          (_HK_HOST_OLD, _HK_HOST_NEW),
          (_HK_DEV_OLD, _HK_DEV_NEW),
          (_CONTAINS, _HK_CONTAINS_NEW),
          (_HK_EXTERN_OLD, _HK_EXTERN_NEW),
          (_HK_CLOSE_OLD, _HK_CLOSE_NEW),
          (_HK_DH_OLD, _HK_DH_NEW)]),
    (GEN, [(_HK_GEN_HELPERS_OLD, _HK_GEN_HELPERS_NEW),
           (_HK_GEN_CLOSE_OLD, _HK_GEN_CLOSE_NEW),
           (_HK_GEN_DECIDE_OLD, _HK_GEN_DECIDE_NEW),
           (_HK_GEN_REBUILT_OLD, _HK_GEN_REBUILT_NEW),
           (_HK_GEN_RELEASE_OLD, _HK_GEN_RELEASE_NEW)]),
], objects=[])

# --------------------------------------------------------------------------------------------------------- blob-align
_BA_HELPERS = r'''// ---- 15-upstream blob-align (STRATA_PS5_BLOB_ALIGN=16384, opt-in; the 16 KiB-aligned layout of upstream Inkling's
// .strata v1.1/v2 files): experts.bin with every expert blob on an N-byte boundary (console/15-upstream/cache/
// q38_align_pack.py writes it: contiguous-pack-a16/). A layer's blobs sit round_up(blob, N) apart and each layer starts
// where the previous layer's padded blobs end. native_experts.txt stays the original (the layout loader checks that its
// offsets are contiguous); only this source's file offsets change. Unset or invalid (not a power of two in
// 4096..1048576): 0, and every offset is the old one.
uint64_t n15_blob_align() {
    static const uint64_t a=[] {
        const char* v=std::getenv("STRATA_PS5_BLOB_ALIGN");
        const unsigned long long x=v ? std::strtoull(v,nullptr,10) : 0;
        return (uint64_t)(x>=4096 && x<=(1ull<<20) && (x&(x-1))==0 ? x : 0);
    }();
    return a;
}
uint64_t n15_blob_stride(uint64_t bytes) {
    const uint64_t a=n15_blob_align();
    return a ? (bytes+a-1)/a*a : bytes;
}
'''

_BA_WANT_OLD = '    const uint64_t want = layout.total;\n'
_BA_WANT_NEW = ('    uint64_t want = layout.total;   // 15-upstream blob-align: the aligned file\'s size below when '
                'STRATA_PS5_BLOB_ALIGN is set\n')

_BA_OPEN_OLD = ('#if defined(_WIN32)\n'
                '    // UTF-8 -> UTF-16: the pack may live under a path with non-ASCII characters')
_BA_OPEN_NEW = r'''    if (n15_blob_align() != 0 && layout.native) {   // 15-upstream blob-align: the padded experts.bin's own offsets
        uint64_t at_a = 0;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            const uint64_t stride = n15_blob_stride(layer_blob_bytes[(size_t) layer]);
            if (stride > (std::numeric_limits<uint64_t>::max() - at_a) / (uint64_t) n_expert) {
                err = "FileExpertSource: the aligned expert layout overflows (STRATA_PS5_BLOB_ALIGN)";
                return false;
            }
            layer_offsets[(size_t) layer] = at_a;
            at_a += stride * (uint64_t) n_expert;
        }
        std::fprintf(stderr, "strata PS5: experts.bin is read with every blob on a %llu-byte boundary: %llu bytes, %llu more than "
                             "the packed layout (STRATA_PS5_BLOB_ALIGN)\n", (unsigned long long) n15_blob_align(),
                     (unsigned long long) at_a, (unsigned long long) (at_a - want));
        want = at_a;
    } else if (std::getenv("STRATA_PS5_BLOB_ALIGN") != nullptr) {
        std::fprintf(stderr, "strata PS5: STRATA_PS5_BLOB_ALIGN ignored (a power of two in 4096..1048576 and a native pack): "
                             "experts.bin is read packed\n");
    }
''' + _BA_OPEN_OLD

_BA_MAPPED_OLD = '    const uint64_t expert_offset = (uint64_t) expert * blob_bytes;\n'
_BA_MAPPED_NEW = '    const uint64_t expert_offset = (uint64_t) expert * n15_blob_stride(blob_bytes);   // 15-upstream blob-align\n'

_BA_RD1_OLD = '        const uint64_t off = layer_offsets_[(size_t) f.layer] + (uint64_t) f.e * bytes;\n'
_BA_RD1_NEW = ('        const uint64_t off = layer_offsets_[(size_t) f.layer] + (uint64_t) f.e * n15_blob_stride(bytes);'
               '   // 15-upstream blob-align\n')
_BA_RD2_OLD = '        const uint64_t off = layer_offsets_[(size_t)f.layer] + (uint64_t)f.e * bytes;\n'
_BA_RD2_NEW = ('        const uint64_t off = layer_offsets_[(size_t)f.layer] + (uint64_t)f.e * n15_blob_stride(bytes);'
               '   // 15-upstream blob-align\n')
_BA_RD3_OLD = '            const uint64_t off = layer_offsets_[(size_t) f.layer] + (uint64_t) f.e * per;\n'   # Windows + Linux
_BA_RD3_NEW = ('            const uint64_t off = layer_offsets_[(size_t) f.layer] + (uint64_t) f.e * n15_blob_stride(per);'
               '   // 15-upstream blob-align\n')
_BA_ADVISE_OLD = '            const uint64_t layer_bytes = blob_bytes * (uint64_t) n_expert_;\n'
_BA_ADVISE_NEW = ('            const uint64_t layer_bytes = n15_blob_stride(blob_bytes) * (uint64_t) n_expert_;'
                  '   // 15-upstream blob-align\n')

PATCHES['blob-align'] = dict(edits=[
    (ES, [(_TOP, _BA_HELPERS + _TOP),
          (_BA_WANT_OLD, _BA_WANT_NEW),
          (_BA_OPEN_OLD, _BA_OPEN_NEW),
          (_BA_MAPPED_OLD, _BA_MAPPED_NEW),
          (_BA_RD1_OLD, _BA_RD1_NEW),
          (_BA_RD2_OLD, _BA_RD2_NEW),
          (_BA_RD3_OLD, _BA_RD3_NEW, 2),
          (_BA_ADVISE_OLD, _BA_ADVISE_NEW)]),
], objects=[])
