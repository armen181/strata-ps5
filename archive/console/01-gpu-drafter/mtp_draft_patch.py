"""Round-2 spec 01 (11 Nov 2026): the MTP drafter patches for q38_variant_build.py.

Copy this folder next to q38_variant_build.py on the console as 01-gpu-drafter/ and add to the end of
q38_variant_patches.py (the same pattern as dense-mmv):

    _gd = _P(__file__).resolve().parent / '01-gpu-drafter/mtp_draft_patch.py'
    if _gd.exists():
        _s9 = _u.spec_from_file_location('mtp_draft_patch', str(_gd))
        _m9 = _u.module_from_spec(_s9)
        _s9.loader.exec_module(_m9)
        PATCHES.update(_m9.PATCHES)

Patches (each opt-in; with its variable unset the engine does what r9 does):

  mtp-nogate   STRATA_PS5_MTP_NOGATE=1   draft() launches the round graph and every step graph back to back and leaves
                                         --spec-min-p to the caller's window rule. Same drafts, same windows, same text.
  mtp-sl       STRATA_PS5_MTP_SL=<file>  the draft head over a shortlist of token ids (int32 file, the draft_vocab.bin
               [STRATA_PS5_MTP_SL_CTX=N] format) plus N context slots (default 8192; 0 = none) filled with the request's
                                         prompt and generated tokens, read in place from the main Q6_K head.
                                         Needs dense-mmv before it (its head anchor is dense-mmv's text).
  mtp-hcv2     STRATA_PS5_MTP_HCV2=1     the drafter's attention and MLP hyper-connection reads through ps5mmv::hc_v2_read
                                         (needs hc-v2 in the build and STRATA_PS5_HC_V2=1 at run time; declines otherwise).

All anchors were checked against ps5/engine-src/r9 (sha256 of mtp.cpp 7b4fdba6..., generate.cpp b8f1a2ae...) with
check_anchors.py in this folder: every old text occurs exactly once (q8_head's twice, as declared) after the r9 list.
"""

from pathlib import Path as _Path

MTP = 'base/src/core/mtp.cpp'
GEN = 'v/t5/loan-chunk1024-build/generate.cpp'

HIP_CMD = ['/opt/rocm/bin/amdclang++', '-O3', '-std=c++20', '--offload-arch=gfx1013', '-fPIC',
           '-D__HIP_PLATFORM_AMD__=1', '-x', 'hip', '-c', '{src}', '-o', '{obj}']

CPU_RELAX = '#include "strata/platform/cpu_relax.hpp"\n'

# ------------------------------------------------------------------------------------------------- mtp-nogate
NOGATE_HELPER = r'''// ---- 11 Nov 2026, round-2 spec 01, opt-in STRATA_PS5_MTP_NOGATE=1: draft() launches the round graph and every step
// graph back to back (the branch --spec-min-p 0 takes) and leaves --spec-min-p to the caller's window rule
// (spec/window_rule.hpp choose_window), which cuts the window at the first draft below it exactly as before. The drafts
// and their probabilities are the same numbers; the steps the host gate used to skip now run, and the host no longer
// waits for each step before it launches the next.
static bool ps5_mtp_nogate() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PS5_MTP_NOGATE");
        const bool o = v != nullptr && v[0] == '1' && v[1] == 0;
        if (o)
            std::fprintf(stderr, "strata ps5: STRATA_PS5_MTP_NOGATE=1: the draft round launches all its step graphs at "
                                 "once; --spec-min-p cuts the window only\n");
        return o;
    }();
    return on;
}
'''

NOGATE = dict(
    edits=[(MTP, [
        (CPU_RELAX, CPU_RELAX + NOGATE_HELPER),
        ('    if (min_p <= 0.0f && !chain_rule_ && max_steps > 0) {\n',
         '    if ((min_p <= 0.0f || ps5_mtp_nogate()) && !chain_rule_ && max_steps > 0) {\n'),
        ('        progress_at("mtp draft: waiting for the GPU");   // #2065\n',
         '        progress_at("mtp draft: waiting for the GPU");   // #2065\n'
         '        bool ple_live = true;   // STRATA_PS5_MTP_NOGATE: no PLE prefetch past the first draft below --spec-min-p\n'),
        ('            if (probs) probs[j] = ((volatile float*) h_prob_)[j];\n'
         '            prefetch_ple(drafts[j]);\n',
         '            if (probs) probs[j] = ((volatile float*) h_prob_)[j];\n'
         '            if (ple_live) prefetch_ple(drafts[j]);\n'
         '            if (min_p > 0.0f && ((volatile float*) h_prob_)[j] < min_p) ple_live = false;   // (as the gated chain stopped)\n'),
        ('        prefetch_ple(drafts[last]);\n',
         '        if (ple_live) prefetch_ple(drafts[last]);\n'),
    ])],
    objects=[],
)

# ------------------------------------------------------------------------------------------------- mtp-sl
# The host side of the shortlist (state, slot update, the request hook). Kept in sl_helper.inc so that the host
# test (sl_map_test.cpp) compiles exactly the code the engine gets.
SL_HELPER = _Path(__file__).resolve().parent.joinpath('sl_helper.inc').read_text()

SL_BIND = r'''    // STRATA_PS5_MTP_SL (11 Nov 2026, round-2 spec 01, opt-in): the shortlist + the request's tokens, gathered from the
    // main head in place. dhead_ points AT the main head (owns_draft_head_ false: never freed here), dvocab_ is the map.
    if (dhead_ == nullptr && shared == nullptr && ps5_sl_path() != nullptr && !g_ps5_sl.on) {
        // The kernel reads the main head in place. A run that unloads the head after bind (--prefill-head-alias)
        // is refused by the first draft round instead (record_rest checks head_->loaded()); a whole-run refusal here
        // cannot see a command-line flag from mtp.cpp.
        std::vector<uint8_t> raw;
        const int cap_c = ps5_sl_ctx_cap();
        const int64_t row_bytes = (int64_t) head->row_bytes();
        // STRATA_Q6_PACKED rewrites the head into planes at load (native_head.cpp): the rows the kernel reads are
        // then not GGUF Q6_K blocks. Refuse (loudly) rather than read garbage; the shortlist needs the plain head.
        const bool packed = strata::kernels::native_q6_k_packed_enabled();
        const bool usable = head->type() == 14 && g_->n_embd == 2560 && row_bytes == 2100 && !packed &&
                            (head->device() < 0 || head->device() == device_);
        if (!usable || !read_file(ps5_sl_path(), raw) || raw.size() < 4 || raw.size() % 4 != 0) {
            err = std::string("mtp: STRATA_PS5_MTP_SL: cannot use ") + ps5_sl_path() +
                  (packed ? " (STRATA_Q6_PACKED=1 packs the head: turn it off for the shortlist)"
                          : " (needs a file of int32 token ids and the plain Q6_K head, n_embd 2560, on the drafter's card)");
            return false;
        }
        const int64_t n_s = (int64_t) (raw.size() / 4);
        std::vector<int32_t> ids((size_t) (n_s + cap_c), -1);
        std::memcpy(ids.data(), raw.data(), raw.size());
        g_ps5_sl.member.assign((size_t) n_vocab_, 0);
        bool bad = n_s + cap_c > 262144;   // the coupled sampler's limit (64 lists of 4,096 logits)
        for (int64_t i = 0; i < n_s && !bad; ++i) {
            const int32_t t = ids[(size_t) i];
            if (t < 0 || t >= n_vocab_ || g_ps5_sl.member[(size_t) t]) bad = true;   // out of range or twice
            else g_ps5_sl.member[(size_t) t] = 1;
        }
        int32_t* map = nullptr;
        if (bad || cudaMalloc((void**) &map, ids.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMemcpy(map, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            (cap_c > 0 && strata::core::host_alloc_guarded((void**) &g_ps5_sl.h_stage, (size_t) cap_c * sizeof(int32_t),
                                                           cudaHostAllocDefault) != cudaSuccess)) {
            (void) cudaGetLastError();
            err = std::string("mtp: STRATA_PS5_MTP_SL: ") + (bad ? "the shortlist has an id out of range or twice, or is "
                                                                   "too long" : "its map does not fit");
            return false;
        }
        dvocab_ = map;
        n_dvocab_ = n_s + cap_c;
        dvocab_host_.assign(ids.begin(), ids.end());
        dhead_ = (uint8_t*) head->weights();
        dhead_type_ = head->type();
        dhead_plain_ = false;        // not a gathered copy: nothing shares it
        owns_draft_head_ = false;    // the main head is the verifier's; the map lives until the process ends
        g_ps5_sl.map = map;
        g_ps5_sl.n_s = (int) n_s;
        g_ps5_sl.cap_c = cap_c;
        g_ps5_sl.n_c = 0;
        g_ps5_sl.on = true;
        vram_ += ids.size() * sizeof(int32_t);
        std::fprintf(stderr, "strata ps5: STRATA_PS5_MTP_SL=%s: the draft head over %lld shortlisted tokens + %d context "
                             "slots, read in place from the Q6_K head (at most %.1f MiB a step, was %.1f)\n",
                     ps5_sl_path(), (long long) n_s, cap_c, (double) (n_s + cap_c) * (double) row_bytes / 1048576.0,
                     (double) n_vocab_ * (double) row_bytes / 1048576.0);
    }
'''

SL = dict(
    edits=[
        (MTP, [
            (CPU_RELAX, CPU_RELAX + SL_HELPER),
            # --batch-mtp: a slot drafter borrows dhead_/dvocab_ from the solo one. When the solo holds the
            # shortlist map, the slots must not share it (each slot's draft() would write the same slots on its own
            # stream). They fall back to the full head; the solo keeps the shortlist.
            ("        dvocab_ = shared->dvocab_;\n"
             "        n_dvocab_ = shared->n_dvocab_;\n"
             "        owns_draft_head_ = false;\n",
             "        dvocab_ = shared->dvocab_;\n"
             "        n_dvocab_ = shared->n_dvocab_;\n"
             "        owns_draft_head_ = false;\n"
             "        if (ps5_sl_owns(dvocab_)) {   // STRATA_PS5_MTP_SL: the slots do not share the shortlist's context map\n"
             "            dhead_ = nullptr;\n"
             "            dvocab_ = nullptr;\n"
             "            n_dvocab_ = 0;\n"
             "            std::fprintf(stderr, \"strata ps5: STRATA_PS5_MTP_SL: a --batch-mtp slot uses the full draft head (the solo\"\n"
             "                                 \" drafter keeps the shortlist)\\n\");\n"
             "        }\n"),
            # bind_bytes sizes the expert cache before bind(); with the shortlist on, no subset copy is made
            # (the kernel reads the main head's rows in place), so none must be reserved.
            ("    if (dhead_ == nullptr && owns_draft_head_ && !full_head_env()) {\n",
             "    if (dhead_ == nullptr && owns_draft_head_ && !full_head_env() && ps5_sl_path() == nullptr) {\n"),
            ("    // the draft head's token subset, when tools/draft_vocab.py wrote one\n",
             SL_BIND + "    // the draft head's token subset, when tools/draft_vocab.py wrote one\n"),
            # STRATA_PS5_MTP_SL only runs on the PS5 build: ps5mmv::dense_entry computes the full head there, and
            # the coupled sampler needs its dvocab_/dinv_ maps. The shortlist kernel itself is plain Q6_K.
            ('        const int64_t nv = sub ? n_dvocab_ : n_vocab_;\n'
             '        if (q8_head || !ps5_dense_mmv_on() ||\n',
             '        const int64_t nv = sub ? n_dvocab_ : n_vocab_;\n'
             '        if (sub && ps5_sl_owns(dvocab_)) {   // STRATA_PS5_MTP_SL: the shortlist rows of the main head, FP32 x (sample_)\n'
             '            if (!head_->loaded()) {   // --prefill-head-alias unloads the head after bind (native_head.cpp)\n'
             '                err = "mtp: STRATA_PS5_MTP_SL needs the main head resident; --prefill-head-alias unloads it";\n'
             '                return false;\n'
             '            }\n'
             '            if (!ps5sl::head_gather(dhead_type_, dhead_, (long long) head_->row_bytes(), dvocab_, (int) nv, sample_,\n'
             '                                    (int) N, head_logits_, cs)) {\n'
             '                err = "mtp: STRATA_PS5_MTP_SL: the shortlist head did not launch";\n'
             '                return false;\n'
             '            }\n'
             '        } else if (q8_head || !ps5_dense_mmv_on() ||\n'),
            ('    SessionState* const pss = ple_ss_ ? ple_ss_ : ss_;\n',
             '    // STRATA_PS5_MTP_SL: this window\'s committed tokens (and a new request\'s prompt) join the context slots first\n'
             '    if (ps5_sl_owns(dvocab_) && !ps5_sl_note(tokens, a + 1, dvocab_, dinv_, n_vocab_, cs_)) {\n'
             '        err = "mtp: STRATA_PS5_MTP_SL: the context slots could not be updated";\n'
             '        return false;\n'
             '    }\n'
             '    SessionState* const pss = ple_ss_ ? ple_ss_ : ss_;\n'),
        ]),
        (GEN, [
            ('#include "strata/program/draft_kv_plan.hpp"\n',
             '#include "strata/program/draft_kv_plan.hpp"\n'
             '// 11 Nov 2026, round-2 spec 01, opt-in STRATA_PS5_MTP_SL (mtp.cpp): a request\'s prompt seeds the drafter\'s context slots\n'
             'void ps5_mtp_sl_context(const int64_t* ids, int64_t n);\n'),
            ('            if (use_mtp) mtp.set_prompt_len(n);\n',
             '            if (use_mtp) mtp.set_prompt_len(n);\n'
             '            if (use_mtp) ps5_mtp_sl_context(ids.data(), n);   // STRATA_PS5_MTP_SL (a no-op when it is off)\n'),
        ]),
    ],
    add_files=[('01-gpu-drafter/ps5_mtp_sl.hip', 'v/t5/ecap-rank-build/ps5_mtp_sl.hip')],
    extra_objects=[dict(cmd=HIP_CMD, src='v/t5/ecap-rank-build/ps5_mtp_sl.hip', obj='v/t5/ecap-rank-build/ps5-mtp-sl.o',
                        archive=('t5/df2-loan-build', 2))],
    objects=[],
)

# ------------------------------------------------------------------------------------------------- mtp-hcv2
HCV2_HELPER = r'''// ---- 11 Nov 2026, round-2 spec 01, opt-in STRATA_PS5_MTP_HCV2=1 (ps5-hc-v2.o, from the hc-v2 patch): the drafter's
// attention / MLP / final-mixer hyper-connection reads through the verifier's coalesced persistent read. It declines
// (false, nothing launched) unless STRATA_PS5_HC_V2=1 initialised it for this T; then fused_gr_read_multi runs as before.
namespace strata::kernels { struct FusedGrArgs; }
namespace ps5mmv {
bool hc_v2_read(const strata::kernels::FusedGrArgs* a, int n_tok, void* stream);
}  // namespace ps5mmv
static bool ps5_mtp_hcv2() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PS5_MTP_HCV2");
        const bool o = v != nullptr && v[0] == '1' && v[1] == 0;
        if (o) std::fprintf(stderr, "strata ps5: STRATA_PS5_MTP_HCV2=1: the drafter's hyper-connection reads use the "
                                    "coalesced persistent read where STRATA_PS5_HC_V2 initialised it\n");
        return o;
    }();
    return on;
}
'''

HCV2 = dict(
    edits=[(MTP, [
        (CPU_RELAX, CPU_RELAX + HCV2_HELPER),
        ('            q8_attn = fused_gr_read_multi(fa, T, xn_, cs);\n',
         '            q8_attn = (ps5_mtp_hcv2() && ps5mmv::hc_v2_read(fa, T, cs)) ? false : fused_gr_read_multi(fa, T, xn_, cs);\n'),
        ('            q8_mlp = fused_gr_read_multi(fa, T, xn_, cs);\n',
         '            q8_mlp = (ps5_mtp_hcv2() && ps5mmv::hc_v2_read(fa, T, cs)) ? false : fused_gr_read_multi(fa, T, xn_, cs);\n'),
        ('            q8_head = fused_gr_read_multi(fa, T, xn_, cs);\n',
         '            q8_head = (ps5_mtp_hcv2() && ps5mmv::hc_v2_read(fa, T, cs)) ? false : fused_gr_read_multi(fa, T, xn_, cs);\n',
         2),
    ])],
    objects=[],
)

# ------------------------------------------------------------------------------------------------- mtp-depthgate
# Only if the offline study (draft_trace_analysis.py on a NOGATE trace) finds a better window rule (spec section 4.8).
DEPTH_HELPER = r'''#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
// 11 Nov 2026, round-2 spec 01, opt-in: the MTP window rule by depth. STRATA_PS5_SPEC_MIN_P_DEPTH="t0,t1,t2" keeps draft
// j only while p_j >= t_j (the last value repeats), instead of --spec-min-p at every depth; STRATA_PS5_SPEC_KEEP_STOP=1
// also verifies the first draft below the rule when the chain computed it (its probability is not 0). Unset: T as given.
static int ps5_depth_rule(const float* dprob, int T, int cap) {
    static const std::vector<float> tau = [] {
        std::vector<float> t;
        if (const char* v = std::getenv("STRATA_PS5_SPEC_MIN_P_DEPTH"))
            for (const char* s = v; *s != 0;) {
                char* e = nullptr;
                const float x = std::strtof(s, &e);
                if (e == s) break;
                t.push_back(x);
                s = *e == ',' ? e + 1 : e;
            }
        if (!t.empty()) std::fprintf(stderr, "strata ps5: STRATA_PS5_SPEC_MIN_P_DEPTH: %zu per-depth draft thresholds\n", t.size());
        return t;
    }();
    static const bool keep_stop = [] {
        const char* v = std::getenv("STRATA_PS5_SPEC_KEEP_STOP");
        const bool on = v != nullptr && v[0] == '1';
        if (on) std::fprintf(stderr, "strata ps5: STRATA_PS5_SPEC_KEEP_STOP=1: the first draft below the rule is verified too\n");
        return on;
    }();
    if (!tau.empty()) {
        T = 1;
        while (T < cap && dprob[T - 1] >= tau[std::min<size_t>((size_t) (T - 1), tau.size() - 1)]) ++T;
    }
    if (keep_stop && T < cap && dprob[T - 1] > 0.0f) ++T;
    return T;
}
'''

DEPTHGATE = dict(
    edits=[(GEN, [
        ('#include "strata/program/draft_kv_plan.hpp"\n', '#include "strata/program/draft_kv_plan.hpp"\n' + DEPTH_HELPER),
        ('                        T = strata::spec::choose_window(wr);\n',
         '                        T = strata::spec::choose_window(wr);\n'
         '                        if (use_mtp && !req_df2 && !first_window && !spec_cost) T = ps5_depth_rule(dprob.data(), T, S_mtp);\n'),
    ])],
    objects=[],
)

PATCHES = {'mtp-nogate': NOGATE, 'mtp-sl': SL, 'mtp-hcv2': HCV2, 'mtp-depthgate': DEPTHGATE}
