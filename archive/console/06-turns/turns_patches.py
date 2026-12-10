"""Round-2 spec 06 (follow-up turns and time to first token): engine patches for q38_variant_build.py.

Three opt-in patches of v/t5/loan-chunk1024-build/generate.cpp. Each old text occurs exactly once in the r9 file
(ps5/engine-src/r9/v/t5/loan-chunk1024-build/generate.cpp, sha256 b8f1a2ae...) and still once after the earlier
patches of this module (check_anchors.py proves both). Apply them after r9's 14 patches, in this order:

  turn-fold     STRATA_PS5_TURN_FOLD=1     the 4-token assistant-header part is read with the prompt; the turn
                                           checkpoint moves from the last <|im_start|> to the end of the prompt read
  prefill-keep  STRATA_PS5_PREFILL_KEEP=1  a prefill-only request (GEN 0 prefill=1: the server's turn close) keeps
                                           the prompt workspace and admits no hot extension
  turn-trace    STRATA_PS5_TURN_TRACE=1    one line per request: where the prompt stops matching the live session
                                           and each checkpoint; one line with the prompt-phase times

With the variables unset the engine behaves exactly as r9 (every new line is behind a static env flag).
Use on the console: copy this file to /data/build/q38-iq3s-rebuild-20261110/06-turns/turns_patches.py and append
to q38_variant_patches.py (the same loader as dense-mmv):

    _tp = _P(__file__).resolve().parent / '06-turns/turns_patches.py'
    if _tp.exists():
        _s = _u.spec_from_file_location('tp06', str(_tp))
        _m = _u.module_from_spec(_s)
        _s.loader.exec_module(_m)
        PATCHES.update(_m.PATCHES)
"""

GEN = 'v/t5/loan-chunk1024-build/generate.cpp'

# A start-up anchor: a comment inside the serve set-up block, printed once per process before the first request.
# Each patch inserts its own line before it, so the anchor stays unique for the next patch.
STARTUP = ('            // what is left once everything is allocated: under WDDM a GPU filled to the brim does not fail, '
           'it pages -\n')


def startup_line(var, words):
    return ('            if (const char* v = std::getenv("' + var + '"); v != nullptr && v[0] == \'1\' && v[1] == 0)\n'
            '                std::fprintf(stderr, "strata PS5: ' + var + '=1: ' + words + ' (round-2 spec 06)\\n");\n')


# ---------------------------------------------------------------------------------------------------------------
# turn-fold
CUTS = '            std::vector<int64_t> cuts = {reread_to, root_at, message_at, turn_at, n - 1};\n'
TURN_FOLD = r'''            // STRATA_PS5_TURN_FOLD=1 (round-2 spec 06, opt-in): the short assistant header after the last turn boundary
            // (<|im_start|>assistant\n<think>: 4 tokens before the last prompt token; 6 with thinking off) is read in the same
            // part as the rest of the prompt, and the turn checkpoint moves from that boundary to the end of the prompt read
            // (n - 1).  The separate 4-token chunk-major part cost 0.84-0.97 s on every request (checks logs, 10-11 Nov).
            // The next turn of the chat renders the same header for this assistant turn, so it still starts with the
            // checkpoint's tokens; a regenerate reads no prompt token.  Not with --tail-role-token, a pin, or ckpt=0
            // (turn_at is -1 then).
            static const bool ps5_turn_fold = [] {
                const char* v = std::getenv("STRATA_PS5_TURN_FOLD");
                return v != nullptr && v[0] == '1' && v[1] == 0;
            }();
            if (ps5_turn_fold && o.tail_role_token < 0 && pin_at < 0 && turn_at > read_from && turn_at < n - 1 &&
                n - 1 - turn_at <= 8) {
                if (trace)
                    std::fprintf(stderr, "strata trace: turn fold: %lld header tokens read with the prompt; checkpoint at "
                                         "%lld, not %lld\n", (long long) (n - 1 - turn_at), (long long) (n - 1),
                                 (long long) turn_at);
                turn_at = n - 1;
            }
'''

# ---------------------------------------------------------------------------------------------------------------
# prefill-keep
PF_RELEASE = ('            if (ps5_pf_release) {\n'
              '                // DFlash context ingestion and every copy/compute stream finish before\n')
PREFILL_KEEP = r'''            // STRATA_PS5_PREFILL_KEEP=1 (round-2 spec 06, opt-in): a prefill-only request (GEN 0 prefill=1, the server's
            // turn close) makes no token, so the prompt workspace is kept and no hot extension is admitted.  The next
            // request then finds the workspace built (no ~125 ms rebuild) and its hot-extension close is a no-op
            // (ps5_decode_hot(false) returns at once without an extension).  Decode requests are unchanged.
            static const bool ps5_prefill_keep = [] {
                const char* v = std::getenv("STRATA_PS5_PREFILL_KEEP");
                return v != nullptr && v[0] == '1' && v[1] == 0;
            }();
            if (ps5_pf_release && !(ps5_prefill_keep && req_prefill_only)) {
                // DFlash context ingestion and every copy/compute stream finish before
'''

# ---------------------------------------------------------------------------------------------------------------
# turn-trace
R0 = '            tr("r0");\n'
R0_NEW = R0 + '            const Clock::time_point ps5_tt_r0 = Clock::now();   // STRATA_PS5_TURN_TRACE (round-2 spec 06)\n'

RESUME_END = '''                for (const ConvCheckpoint& c : checks)
                    if ((int64_t) c.ids.size() > resume && starts_with(c.ids, c.imgs)) {
                        resume = (int64_t) c.ids.size();
                        from_live = false;
                    }
            }
'''
REUSE_TRACE = r'''            // STRATA_PS5_TURN_TRACE=1 (round-2 spec 06, opt-in): where this prompt stops matching what the engine holds -
            // the live session and each checkpoint - before batch slots and parked conversations are looked at
            static const bool ps5_turn_trace = [] {
                const char* v = std::getenv("STRATA_PS5_TURN_TRACE");
                return v != nullptr && v[0] == '1' && v[1] == 0;
            }();
            if (ps5_turn_trace) {
                auto common = [&](const std::vector<int32_t>& h) -> int64_t {
                    const int64_t m = std::min<int64_t>((int64_t) h.size(), n);
                    int64_t k = 0;
                    while (k < m && (int32_t) ids[(size_t) k] == h[(size_t) k]) ++k;
                    return k;
                };
                const int64_t live_common = live_ok ? common(live) : -1;
                std::string cks, diff;
                for (const ConvCheckpoint& c : checks)
                    cks += " " + std::to_string(c.ids.size()) + ":" + std::to_string(common(c.ids));
                if (live_ok && live_common < (int64_t) live.size() && live_common < n)
                    diff = "; first difference at " + std::to_string(live_common) + ": prompt id " +
                           std::to_string(ids[(size_t) live_common]) + ", live id " + std::to_string(live[(size_t) live_common]);
                std::fprintf(stderr, "strata turn: prompt %lld tokens, match %lld (%s); live %lld tokens%s, common %lld%s; "
                                     "checkpoints [tokens:common]%s\n",
                             (long long) n, (long long) resume, resume == 0 ? "none" : from_live ? "live" : "checkpoint",
                             (long long) (live_ok ? (int64_t) live.size() : 0), live_ok ? "" : " (not usable)",
                             (long long) live_common, diff.c_str(), cks.empty() ? " none" : cks.c_str());
            }
'''

PS = '            tr("prompt start", n - 1);\n'
PS_NEW = PS + '            const Clock::time_point ps5_tt_ps = Clock::now();   // STRATA_PS5_TURN_TRACE\n'

REFILL_END = ('            if (!refill(err)) {\n'
              '                std::printf("ERR refilling a lent slot failed: %s\\n", err.c_str());\n'
              '                return 1;\n'
              '            }\n'
              '            if (mtp_room_open && room_close("prompt done") != 0) return 1;\n')
REFILL_END_NEW = ('            const Clock::time_point ps5_tt_rd = Clock::now();   // STRATA_PS5_TURN_TRACE: every part read\n'
                  '            if (!refill(err)) {\n'
                  '                std::printf("ERR refilling a lent slot failed: %s\\n", err.c_str());\n'
                  '                return 1;\n'
                  '            }\n'
                  '            const Clock::time_point ps5_tt_rf = Clock::now();   // STRATA_PS5_TURN_TRACE: lent slots refilled\n'
                  '            if (mtp_room_open && room_close("prompt done") != 0) return 1;\n')

REUSED = ('            std::printf("REUSED %lld\\n", (long long) resume);   // the prompt is read; the first window comes '
          'next\n')
REUSED_NEW = r'''            if (ps5_turn_trace) {   // STRATA_PS5_TURN_TRACE (round-2 spec 06): the prompt phase of this request
                const Clock::time_point t_now = Clock::now();
                auto ms = [](Clock::time_point a, Clock::time_point b) {
                    return std::chrono::duration<double, std::milli>(b - a).count();
                };
                std::fprintf(stderr, "strata turn: prompt %lld = %lld reused + %lld read%s; setup %.1f ms (hot close, rebuild, "
                                     "match, restore), read %.1f ms (parts and checkpoints), refill %.1f ms, release+hot %.1f "
                                     "ms, total %.1f ms\n",
                             (long long) n, (long long) resume, (long long) std::max<int64_t>(0, n - 1 - read_from),
                             req_prefill_only ? " (prefill only)" : "", ms(ps5_tt_r0, ps5_tt_ps), ms(ps5_tt_ps, ps5_tt_rd),
                             ms(ps5_tt_rd, ps5_tt_rf), ms(ps5_tt_rf, t_now), ms(ps5_tt_r0, t_now));
            }
''' + REUSED


PATCHES = {
    'turn-fold': dict(
        edits=[(GEN, [
            (STARTUP, startup_line('STRATA_PS5_TURN_FOLD',
                                   'the assistant header is read with the prompt; the turn checkpoint is at the prompt end')
             + STARTUP),
            (CUTS, TURN_FOLD + CUTS),
        ])],
        objects=[],
    ),
    'prefill-keep': dict(
        edits=[(GEN, [
            (STARTUP, startup_line('STRATA_PS5_PREFILL_KEEP',
                                   'a prefill-only request keeps the prompt workspace and admits no hot extension')
             + STARTUP),
            (PF_RELEASE, PREFILL_KEEP),
        ])],
        objects=[],
    ),
    'turn-trace': dict(
        edits=[(GEN, [
            (STARTUP, startup_line('STRATA_PS5_TURN_TRACE', 'one reuse line and one prompt-phase line per request')
             + STARTUP),
            (R0, R0_NEW),
            (RESUME_END, RESUME_END + REUSE_TRACE),
            (PS, PS_NEW),
            (REFILL_END, REFILL_END_NEW),
            (REUSED, REUSED_NEW),
        ])],
        objects=[],
    ),
}

ORDER = ['turn-fold', 'prefill-keep', 'turn-trace']
