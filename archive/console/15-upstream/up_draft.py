"""up_draft (1 Dec 2026): the drafting rule and four robustness fixes ported from upstream Strata (after ffa80d7) and
project-maya, for q38_variant_build.py (variant r42 = r41 + these). Each anchor was checked against the text after all
47 r41 patches (engine/tools/check_patch_chain.py). Shared code lives in 15-upstream/draft/*.inc (read here and inserted
as is), so that the host tests in the same folder compile exactly the inserted text:

  cd 15-upstream/draft
  for t in window_rule verify_timeout mtp_head_row_cap mmq_ids_rows; do c++ -O2 -std=c++20 -Wall -Wextra \\
      -o /tmp/test_$t test_$t.cpp || break; done
  /tmp/test_window_rule && /tmp/test_verify_timeout && STRATA_VERIFY_TIMEOUT_S=30 /tmp/test_verify_timeout 30 && \\
      /tmp/test_mtp_head_row_cap && STRATA_PS5_MMQ_IDS_SLACK=1 /tmp/test_mmq_ids_rows on && /tmp/test_mmq_ids_rows off

(all passed on the PC, 1 Dec 2026, GCC 16.2; they need no GPU.) The engine itself was not compiled: no ROCm on the PC.
Apply order: spec-pcum verify-timeout mtp-head-buf ple-beat mmq-ids-slack (each touches its own file).

spec-pcum       STRATA_SPEC_PCUM=base[,deep[,d0,d1]] and STRATA_PS5_DRAFT_MORE=N[,sure[,streak]] (both opt-in, unset by
                default). File: v/t5/loan-chunk1024-build/generate.cpp, the serve loop only (the CLI loop is unchanged).
  What: the MTP window of a round ends where the product of its drafts' probabilities (the drafter's own estimate that
                the whole window is accepted) falls below a threshold that follows the depth (`base` to position d0,
                `deep` from d1, 16384 / 49152 by default, linear between), besides --spec-min-p on each draft. The
                drafter stops at the same token through the existing chain-rule hook (mtp.set_chain_rule; the same float
                compares and double product as the window rule), so it drafts nothing the window drops.
                DRAFT_MORE (project-maya's Hy4 --draft-more/--draft-sure/--draft-streak, `Extra`): the usual window is
                --spec - N rows; up to N rows more, one for every `streak` (default 1) windows in a row whose drafts
                were all kept, while every draft of the window is >= `sure` (default 0.8); when fewer than half of the
                added drafts are kept, they pause for 16 windows, doubling up to 512. Start the engine with --spec raised
                by N (IQ3_S: --spec 4 + N=1 keeps today's 3-row windows and adds a 4th only on a confident streak).
                maya's MAYA_DS4_DSPARK_CUM is the same cut as STRATA_SPEC_PCUM with base = deep (no depth schedule).
                Every 1,000 windows stderr gets "strata ps5 window rule: ... rows each, ... cut by the product, ... rows
                added (... kept) ...".
  Why: on the PS5 every verified row that is rejected costs SSD reads of experts no accepted token needs (13-16 ms per
                extra row, n12-exact/RESULTS.md section 29). Two drafts at p = 0.6 pass --spec-min-p 0.6 with a joint
                probability of 0.36; the product rule drops such tails. Break-even estimate 0.3-0.5 (survey
                report-prs.md #4856). Expected 0 to +2% (estimate; STRATA_SPEC_COST, a learned cost rule, lost 3%, and
                spec-min-p 0.5/0.7 were flat). DRAFT_MORE lets IQ3_S try a 4th row only on confident streaks (plain
                --spec 4 lost on IQ3_S; on IQ2_XS --spec 4 gained +1.6% with 17-20% longer windows). Unknown until run.
  Source: upstream PR #4856 (Keoian, open, cb662e73d: generate.cpp +57) for the product rule; project-maya 3ab51d48
                src/hy4/hy4_main.cpp `Extra` (MIT) for DRAFT_MORE. Per-request keys (strata_tune spec_p_cum) are not
                ported: the variables are read once at start.
  Risks: exact mode is kept only if a token's verify result does not depend on the window's length (every token is
                still verified; with STRATA_SPEC_COUPLED=1 the answers were identical across --spec 2/3/4 on 12 Nov, the
                PR saw identical greedy text on 2x RX 5700 XT): NEEDS AN ANSWER-HASH CHECK. With either variable set the
                drafter always runs its gated chain (STRATA_PS5_MTP_NOGATE has no effect, as with STRATA_SPEC_COST).
                The rule needs --spec-min-p > 0 (ours 0.6). Not compiled here.
  Test: draft/test_window_rule.cpp (host): the window equals PR #4856's loop; the gated drafter (MtpDrafter::draft's
                chain with keep() as its rule) makes exactly the drafts the window can keep plus the one that ends it;
                now()/seen() match maya's Extra step for step. Console: fresh servers, p8k 1,000 tokens, seeds 7/13/11/19:
                the 4 answer hashes of docs/08-benchmark.md must stay; then interleaved A/B: IQ3_S (--spec 3)
                STRATA_SPEC_PCUM=0.3/0.35/0.4 vs unset; IQ2_XS (--spec 4) the same; IQ3_S --spec 4 +
                STRATA_PS5_DRAFT_MORE=1 (and 1,0.9). Compare decode t/s, MB/token and the window-rule line.

verify-timeout  STRATA_VERIFY_TIMEOUT_S=N (default 20 s, as before; upstream's HIP default is 30). Unconditional part: the
                re-publish. File: v/t5/ecap-rank-build/verify.cpp.
  What: the per-layer GPU waits of the verify window (Verifier::run, the batch loop, batch_poll x2, the pipelined
                service; 5 places with seconds(20) plus the pipelined 20000.0 ms; upstream changed only the first) wait N s
                instead of a fixed 20 s; past it, once per stall, the host flags already raised (A, B, the service flag)
                are stored again behind a full fence (a compare-and-swap with the value read, so a flag a host function
                raises meanwhile is never lowered; upstream stores the value back plainly) and the stream is queried, and
                the wait gets 5 s more before the engine ends. The adaptive-tier gate wait (adapt_gate_wait) takes N
                too, without a re-publish (it waits for the tier's copy stream, not for a host flag).
  Why: 14 GB shared by CPU and GPU; a GPU delayed by memory reclaim, or a host write it has not seen, ended the engine
                ("verify: timed out at layer ..."). No output change. Unconditional because it acts only on a window that
                has made no progress for 20 s, which ended the engine before (rule 1: a pure robustness fix).
  Source: upstream 53f59c064 (#5718). Test: draft/test_verify_timeout.cpp (host, stubs for the stream and the fence).
                Console: nothing to measure; a normal run's log has no "published again" line.

mtp-head-buf    no variable (a buffer-size fix). File: base/src/core/mtp.cpp.
  What: the draft head's vocabulary-subset buffer (MtpDrafter::bind, the plain subset path), bind_bytes and the vram_
                account take the wider of the head's own row and the Q4_0 row that --mtp-q4 head|all rewrites in place.
  Why: an IQ4_XS head (IQ2_XS: 1,360 B rows) rewritten as Q4_0 (1,440 B) overflowed the buffer: config xI4n "did not
                start" (n12-exact/RESULTS.md section 27, "mtp: writing the draft head"). r41's own head paths do not
                allocate one: mtp-sl / mtp-sl-iq4xs read the main head in place (dhead_ points at it, no copy,
                make_q4_head is never called; bind_bytes skips the subset when STRATA_PS5_MTP_SL is set), and
                embed-compact copies embedding rows of their own type (cap x row_, never rewritten), so neither has
                this bug. The served configs (STRATA_MTP_FULL_HEAD=1 + STRATA_PS5_MTP_SL) never reach the changed code;
                a Q6_K head (IQ3_S, 2,100 B) is wider than Q4_0 and keeps its size. Only the config that crashes today
                changes. Source: upstream 0e091d4f9 (#5841). Test: draft/test_mtp_head_row_cap.cpp (upstream's cases).
                Console: optional, the xI4n config should now start.

ple-beat        no variable (watchdog only). File: base/src/ngram/ple_reader.cpp (libstrata_kernels.a: compiled into
                NAME/base and linked before the libraries, the builder's "direct" path of 1 Dec).
  What: every PLE table read that completes (--ple-io direct: ~16 random 4 KiB reads per prompt token) beats the
                progress counter, so a slow drive that still returns rows does not trip the serve watchdog's 60 s
                "no progress". A drive that returns nothing still ends the request. One relaxed atomic add per read; no
                output change. Source: upstream c369e7392 (#4682), one line + its include. Risk: none known; the
                builder must find exactly one object of src/ngram/ple_reader.cpp (CMakeLists: only strata_kernels).

mmq-ids-slack   STRATA_PS5_MMQ_IDS_SLACK=1 (opt-in). File: v/t2/lm-build-v3/prefill.cpp.
  What: the MoE prompt path's MMQ row-id table (ids_identity: carve, bytes_needed_impl, its three identity writes in
                bind_stage_helper / run_impl / lm_run) and the peer prefill's (set_peer) get roundup(T, 128) + 128 more
                rows, written with identity ids too. Unset: T*K rows as before (Alloc::take's 256-byte pad only).
  Why: llama.cpp's MMQ reads ids past an expert's last row: the main kernel up to J - 1 (<= 127 ids, 508 B) past it, the
                stream-k fixup up to roundup(max_rows, J) from the expert's first row (test: up to 252 ids past the
                table for late/empty experts). Our table has only Alloc's 256-byte pad. Unconfirmed static analysis:
                the pinned llama.cpp (3cf03257) is not on the PC; in its mirrored kernel (src/prefill/moe_mmq_tab.cuh)
                the main kernel copies the whole J tile unconditionally, so up to 508 B past the table are read on any
                card, and whether gfx1013 takes the stream-k path is unknown. Today the over-read stays inside our
                allocations (the next take, or the cudaMalloc's page: T*40 + 256 is a multiple of 4096 only for
                T = 96 mod 512; our chunks are 1,024 / 2,048 / 8,192), so it is latent, not live. Opt-in because the
                larger table also enlarges bytes_needed (+8.7 KB at T = 2048, +33 KB at 8192), which feeds the prompt
                path's sizing; a sizing decision that flips would change the code path. The MTP prompt pass's own
                identity table (draft_kv, B*hc rows) is left alone: its over-read (<= 480 B) stays inside the scratch
                region's per-row slack (64 B a row, >= 4 KB). gemm.cu's dense MMQ table (upstream 14dd746f6) is not
                touched (STRATA_DENSE_MMQ is not set). Source: upstream f225844d1 (#5108, quantforge-br; Maya #645).
  Test: draft/test_mmq_ids_rows.cpp (host: every index the main kernel and the stream-k fixup can read, 4,000 random
                routings x J = 8..128, against the table size). Console: grep -n "stream_k" in the pinned mmq.cuh
                (/data/build/llama-3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda/mmq.cuh) to see whether
                RDNA1 uses stream-k; p8k + a 32K prompt with STRATA_PS5_MMQ_IDS_SLACK=1: the 4 answer hashes and
                prefill t/s must not change.

Not ported (item 7, lookup trust, project-maya MAYA_DS4_LOOKUP_TRUST / PR #4040): not contained. Verifying a trusted
lookup window alone means skipping the MTP draft of a round, and the serve loop has that path only for DFlash2
(defer_df2). For the MTP it needs a new round shape: no draft_long call, the drafter's K/V caught up with mtp.prefill for
the committed rows, r41's shortlist context slots (ps5_sl_note runs only inside MtpDrafter::draft), bonus-ahead's draft
reads, the policy's costs with the skipped draft's time added, and the next window taken as the lookup window. That is
~60 lines over 4-5 places of the decode loop, untestable without the engine. It only pays with --lookup-max-t > 0 on
edit/rewrite turns (claim: +17% on code edits, Gorgon Halo; ~0 on the p8k benchmark), and our configs pass
--lookup-max-t 0. First try the config-only experiment (--lookup-max-t 8 / 12, PR #4040) on edit traffic.

Server fixes (item 6) are not an engine patch: draft/serve-fixes.patch (git apply on /home/ps5/Strata-0210, ffa80d7;
see its header).
"""
from pathlib import Path as _Path

_DRAFT = _Path(__file__).resolve().parent / 'draft'

GEN = 'v/t5/loan-chunk1024-build/generate.cpp'
VER = 'v/t5/ecap-rank-build/verify.cpp'
MTP = 'base/src/core/mtp.cpp'
PLE = 'base/src/ngram/ple_reader.cpp'
PF = 'v/t2/lm-build-v3/prefill.cpp'


def _inc(name):
    return (_DRAFT / name).read_text()


# ------------------------------------------------------------------------------------------------- spec-pcum
_PC_SETUP_OLD = ('        policy.set_sizes(lookup_size_mask(o));\n'
                 "        // a layer split's hand-off buffers hold kVerifyNarrowT rows: its windows stay at that\n")
_PC_SETUP_NEW = (_inc('ps5_window_rule.inc') +
                 '        Ps5WindowRule ps5_wr;\n'
                 '        ps5_wr.init(use_mtp, spec_cost);\n'
                 '        if (ps5_wr.on) mtp.set_chain_rule([&](int idx, float pj) { return ps5_wr.keep(idx, pj, S_mtp); });\n'
                 + _PC_SETUP_OLD)
_PC_WIN_OLD = ('                        T = strata::spec::choose_window(wr);\n'
               '                    }\n'
               '                    if (first_window) T = merge_T > 0 ? merge_T : 1;\n')
_PC_WIN_NEW = ('                        T = strata::spec::choose_window(wr);\n'
               '                        // r42 spec-pcum (STRATA_SPEC_PCUM / STRATA_PS5_DRAFT_MORE): the MTP window by the rule '
               'its drafter stopped by\n'
               '                        if (ps5_wr.on && draft_on && !req_df2 && !first_window && req_spec_min_p > 0.0)\n'
               '                            T = ps5_wr.window(dprob.data(), S_mtp, req_spec_min_p, p);\n'
               '                    }\n'
               '                    if (first_window) T = merge_T > 0 ? merge_T : 1;\n')
_PC_ARM_OLD = ('                const GatedDraftLimit draft_limit(mtp, gated_proposal, S_mtp, p + a + 1, o.max_context);\n'
               '                const bool drafted = !draft_on || eos || produced_n >= max_new ||\n')
_PC_ARM_NEW = ('                const GatedDraftLimit draft_limit(mtp, gated_proposal, S_mtp, p + a + 1, o.max_context);\n'
               "                if (ps5_wr.on) ps5_wr.arm(req_spec_min_p, p + a + 1);   // r42 spec-pcum: the next window's rule, "
               "for the drafter's chain\n"
               '                const bool drafted = !draft_on || eos || produced_n >= max_new ||\n')
_PC_SEEN_OLD = ('                if (chain_n > 0) { ++chain_windows; chain_drafts += chain_n; chain_ok += std::max(0, a - (T_mtp - 1)); }\n'
                '                if (!from_sfx && !first_window)\n')
_PC_SEEN_NEW = ('                if (chain_n > 0) { ++chain_windows; chain_drafts += chain_n; chain_ok += std::max(0, a - (T_mtp - 1)); }\n'
                '                if (ps5_wr.on && !req_df2 && !from_sfx && !first_window)   // r42 spec-pcum (STRATA_PS5_DRAFT_MORE): '
                'the streak\n'
                '                    ps5_wr.seen(T_mtp - 1, std::min(a, T_mtp - 1), S_mtp);\n'
                '                if (!from_sfx && !first_window)\n')

# ------------------------------------------------------------------------------------------------- verify-timeout
_VT_HELPER_OLD = ("// 0.1.43 (STRATA_ADAPT_OVERLAP): hold the host until the adaptive tier's copies up to `layer` have landed.  "
                  "The wait\n")
_VT_GATE_OLD = '        if (Clock::now() - t0 > std::chrono::seconds(20)) {\n'
_VT_GATE_NEW = ('        if (Clock::now() - t0 > std::chrono::milliseconds(ps5_verify_timeout_ms())) {   '
                '// r42 verify-timeout (STRATA_VERIFY_TIMEOUT_S, default 20 s)\n')
_VT_FLAGS = '{h_flagA_, h_flagB_, h_flag_}, cs_'
_VT_RUN_OLD = ('            if (now - a > std::chrono::seconds(20)) {\n'
               '                // #267: the caller ends the engine; no spin kernel may outlive it\n')
_VT_RUN_NEW = ('            if (!ps5_verify_wait_on(std::chrono::duration<double, std::milli>(now - a).count(), this,   '
               '// r42 verify-timeout\n'
               '                                    (int64_t) a.time_since_epoch().count(), want - 1, ' + _VT_FLAGS + ')) {\n'
               '                // #267: the caller ends the engine; no spin kernel may outlive it\n')
_VT_BATCH_OLD = ('            if (now - a > std::chrono::seconds(20)) {\n'
                 '                err = "verify batch: timed out at layer " + std::to_string(l) + '
                 'released_note(release_gpu_waits(5000));\n')
_VT_BATCH_NEW = ('            if (!ps5_verify_wait_on(std::chrono::duration<double, std::milli>(now - a).count(), this,   '
                 '// r42 verify-timeout\n'
                 '                                    (int64_t) a.time_since_epoch().count(), want - 1, ' + _VT_FLAGS + ')) {\n'
                 '                err = "verify batch: timed out at layer " + std::to_string(l) + '
                 'released_note(release_gpu_waits(5000));\n')
_VT_EXT_OLD = ('            if (now - last_ring() > std::chrono::seconds(20)) {\n'
               '                err = "verify batch: timed out at layer " + std::to_string(lb_ + k) +\n')
_VT_EXT_NEW = ('            if (!ps5_verify_wait_on(std::chrono::duration<double, std::milli>(now - last_ring()).count(), this,   '
               '// r42 verify-timeout\n'
               '                                    (int64_t) last_ring().time_since_epoch().count(), (uint32_t) k, '
               + _VT_FLAGS + ')) {\n'
               '                err = "verify batch: timed out at layer " + std::to_string(lb_ + k) +\n')
_VT_POLL_OLD = ('            if (now - last_ring() > std::chrono::seconds(20)) {\n'
                '                err = "verify batch: timed out at layer " + std::to_string(lb_ + b_k_) +\n')
_VT_POLL_NEW = ('            if (!ps5_verify_wait_on(std::chrono::duration<double, std::milli>(now - last_ring()).count(), this,   '
                '// r42 verify-timeout\n'
                '                                    (int64_t) last_ring().time_since_epoch().count(), (uint32_t) b_k_.load(), '
                + _VT_FLAGS + ')) {\n'
                '                err = "verify batch: timed out at layer " + std::to_string(lb_ + b_k_) +\n')
_VT_PIPE_OLD = '            if (now - fl_since_ms_ > 20000.0) {   // #267: no spin kernel may outlive the engine\n'
_VT_PIPE_NEW = ('            if (!ps5_verify_wait_on(now - fl_since_ms_, this, (int64_t) (fl_since_ms_ * 1000.0), want - 1,   '
                '// r42 verify-timeout\n'
                '                                    ' + _VT_FLAGS + ')) {   // #267: no spin kernel may outlive the engine\n')

# ------------------------------------------------------------------------------------------------- mtp-head-buf
_MH_HELPER_OLD = ("// --mtp-q4: the draft head's subset rows as Q4_0 (dequantized from the main head's format)\n"
                  'bool MtpDrafter::make_q4_head(std::string& err) {\n')
_MH_COMMENT_OLD = '    // the Q4_0 rows replace the subset in place (they are smaller)\n'
_MH_COMMENT_NEW = ('    // the Q4_0 rows replace the subset in place (r42 mtp-head-buf: the buffer holds the wider of the two rows, '
                   'ps5_mtp_head_row_cap)\n')
_MH_BYTES_OLD = ('            if (size >= 4 && size % 4 == 0) bytes += (uint64_t) (size / 4) * head_row_bytes + (uint64_t) size;\n')
_MH_BYTES_NEW = ('            if (size >= 4 && size % 4 == 0)   // r42 mtp-head-buf: the wider of the head row and the --mtp-q4 '
                 'Q4_0 row\n'
                 '                bytes += (uint64_t) (size / 4) * (uint64_t) ps5_mtp_head_row_cap((int64_t) head_row_bytes,\n'
                 '                                                                               g_ != nullptr ? g_->n_embd : 0, '
                 'q4_head_) +\n'
                 '                         (uint64_t) size;\n')
_MH_ROW_OLD = '            const int64_t row_bytes = (int64_t) head->row_bytes();   // a vocabulary row of the native head\n'
_MH_ROW_NEW = (_MH_ROW_OLD +
               '            // r42 mtp-head-buf (upstream #5841): --mtp-q4 head|all rewrites the subset as Q4_0 rows in place; an\n'
               '            // IQ4_XS head has the narrower row, so the buffer takes the wider one\n'
               '            const int64_t head_cap = ps5_mtp_head_row_cap(row_bytes, g_->n_embd, q4_head_);\n')
_MH_ALLOC_OLD = '                cudaMalloc((void**) &dhead_, (size_t) (n_dvocab_ * row_bytes)) != cudaSuccess) {\n'
_MH_ALLOC_NEW = '                cudaMalloc((void**) &dhead_, (size_t) (n_dvocab_ * head_cap)) != cudaSuccess) {\n'
_MH_VRAM_OLD = '            vram_ += (uint64_t) (n_dvocab_ * row_bytes) + raw.size();\n'
_MH_VRAM_NEW = '            vram_ += (uint64_t) (n_dvocab_ * head_cap) + raw.size();   // r42 mtp-head-buf\n'

# ------------------------------------------------------------------------------------------------- ple-beat
_PB_INC_OLD = '#include "strata/platform/aux_cpus.hpp"\n'
_PB_INC_NEW = _PB_INC_OLD + '#include "strata/core/progress.hpp"   // r42 ple-beat (upstream c369e7392, #4682)\n'
_PB_BEAT_OLD = ('        record_latency(now_us() - j.issued_us);\n'
                '        stats.bytes += c.bytes;\n')
_PB_BEAT_NEW = ('        // r42 ple-beat (upstream c369e7392, #4682): a completed table read is progress for the serve watchdog - a '
                'slow\n'
                '        // drive that still returns rows (--ple-io direct: random 4 KiB reads, 16 a token) is not a stopped engine\n'
                '        strata::core::progress_beat();\n' + _PB_BEAT_OLD)

# ------------------------------------------------------------------------------------------------- mmq-ids-slack
_MI_HELPER_OLD = 'constexpr size_t MMQ_TAIL = 4096;\n'
_MI_CARVE_OLD = '        m.ids_identity = o.take<int32_t>(T * K, ok);\n'
_MI_CARVE_NEW = ('        const size_t ps5_ids_rows = mmq_ids_rows(T);   // r42 mmq-ids-slack (STRATA_PS5_MMQ_IDS_SLACK=1): + the '
                 'tile over-read\n'
                 '        if (ps5_ids_rows == 0 && T > 0) ok = false;   // (its size overflowed)\n'
                 '        m.ids_identity = o.take<int32_t>(ps5_ids_rows, ok);\n')
_MI_COUNT_OLD = ('        o.take<int32_t>(T * K, ok);\n'
                 '        o.take<int32_t>(bounds_ints(g.n_expert), ok);\n')
_MI_COUNT_NEW = ('        const size_t ps5_ids_rows = mmq_ids_rows(T);   // r42 mmq-ids-slack: the ids_identity of carve\n'
                 '        if (ps5_ids_rows == 0 && T > 0) ok = false;\n'
                 '        o.take<int32_t>(ps5_ids_rows, ok);\n'
                 '        o.take<int32_t>(bounds_ints(g.n_expert), ok);\n')
_MI_HELP_OLD = "    mmq::iota(P.ident, T * K, P.s);           // the helper's row table: a refill may have overwritten its slots\n"
_MI_HELP_NEW = ("    mmq::iota(P.ident, (int64_t) mmq_ids_rows((size_t) T), P.s);   // the helper's row table (h.T >= T; r42 "
                "mmq-ids-slack): a refill may have overwritten its slots\n")
_MI_RUN_OLD = '    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);\n'
_MI_RUN_NEW = ('    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, (int64_t) mmq_ids_rows((size_t) m.T), m.cs);   '
               '// r42 mmq-ids-slack\n')
_MI_LM_OLD = '    if (m.ids_identity) mmq::iota(m.ids_identity, m.T * K, m.cs);\n'
_MI_LM_NEW = '    if (m.ids_identity) mmq::iota(m.ids_identity, (int64_t) mmq_ids_rows((size_t) m.T), m.cs);   // r42 mmq-ids-slack\n'
_MI_PEER_OLD = '    pp->ident = (int32_t*) take((size_t) Rt * 4);\n'
_MI_PEER_NEW = ('    const size_t ps5_ident_rows = ps5_mmq_ids_table_rows((size_t) Rt, (size_t) m.T_max);   // r42 mmq-ids-slack '
                '(opt-in)\n'
                '    if (ps5_ident_rows == 0 && Rt > 0) ok = false;\n'
                '    pp->ident = (int32_t*) take(ps5_ident_rows * 4);\n')
_MI_PIOTA_OLD = '        mmq::iota(pp->ident, pp->cap_rows, pp->s);\n'
_MI_PIOTA_NEW = '        mmq::iota(pp->ident, (int64_t) ps5_ident_rows, pp->s);   // r42 mmq-ids-slack (unset: cap_rows)\n'

PATCHES = {
    'spec-pcum': dict(edits=[(GEN, [(_PC_SETUP_OLD, _PC_SETUP_NEW), (_PC_WIN_OLD, _PC_WIN_NEW), (_PC_ARM_OLD, _PC_ARM_NEW),
                                    (_PC_SEEN_OLD, _PC_SEEN_NEW)])], objects=[]),
    'verify-timeout': dict(edits=[(VER, [(_VT_HELPER_OLD, _inc('ps5_verify_timeout.inc') + _VT_HELPER_OLD),
                                         (_VT_GATE_OLD, _VT_GATE_NEW), (_VT_RUN_OLD, _VT_RUN_NEW),
                                         (_VT_BATCH_OLD, _VT_BATCH_NEW), (_VT_EXT_OLD, _VT_EXT_NEW),
                                         (_VT_POLL_OLD, _VT_POLL_NEW), (_VT_PIPE_OLD, _VT_PIPE_NEW)])], objects=[]),
    'mtp-head-buf': dict(edits=[(MTP, [(_MH_HELPER_OLD, _inc('ps5_mtp_head_row_cap.inc') + _MH_HELPER_OLD),
                                       (_MH_COMMENT_OLD, _MH_COMMENT_NEW), (_MH_BYTES_OLD, _MH_BYTES_NEW),
                                       (_MH_ROW_OLD, _MH_ROW_NEW), (_MH_ALLOC_OLD, _MH_ALLOC_NEW),
                                       (_MH_VRAM_OLD, _MH_VRAM_NEW)])], objects=[]),
    'ple-beat': dict(edits=[(PLE, [(_PB_INC_OLD, _PB_INC_NEW), (_PB_BEAT_OLD, _PB_BEAT_NEW)])], objects=[]),
    'mmq-ids-slack': dict(edits=[(PF, [(_MI_HELPER_OLD, _MI_HELPER_OLD + _inc('ps5_mmq_ids_rows.inc')),
                                       (_MI_CARVE_OLD, _MI_CARVE_NEW), (_MI_COUNT_OLD, _MI_COUNT_NEW),
                                       (_MI_HELP_OLD, _MI_HELP_NEW), (_MI_RUN_OLD, _MI_RUN_NEW), (_MI_LM_OLD, _MI_LM_NEW),
                                       (_MI_PEER_OLD, _MI_PEER_NEW), (_MI_PIOTA_OLD, _MI_PIOTA_NEW)])], objects=[]),
}
