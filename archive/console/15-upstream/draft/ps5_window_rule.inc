        // ---- strata-ps5 r42 spec-pcum (1 Dec 2026, opt-in; 15-upstream/up_draft.py). Two window rules for the MTP drafts of
        // this serial loop, both set at start-up:
        //  STRATA_SPEC_PCUM=base[,deep[,d0,d1]]: ported from upstream Strata PR #4856 (Keoian, open). The window also ends where
        //    the product of its drafts' probabilities (the drafter's own estimate that the whole window is accepted) falls
        //    below a threshold: `base` up to position d0, `deep` from d1 (16384 / 49152), a straight line between.
        //  STRATA_PS5_DRAFT_MORE=N[,sure[,streak]]: ported from project-maya 3ab51d48 src/hy4/hy4_main.cpp `Extra` (--draft-more,
        //    --draft-sure, --draft-streak; MIT, Copyright (c) Peasant Smith and the Project Maya contributors). The usual window
        //    is S_mtp - N rows (start the engine with --spec raised by N); a window may add up to N rows, one for every `streak`
        //    windows in a row (default 1) whose drafts were all kept, while every draft of the window has at least `sure`
        //    (default 0.8). Once fewer than half of the added drafts are kept they pause for 16 windows, twice as long each time.
        // The drafter stops where the window will end (keep(): the same float compares and double product as window()), so it
        // drafts nothing the window drops. Only the window's length changes: every token is still verified. Unset: no rule
        // and no chain callback.
        struct Ps5WindowRule {
            bool on = false;
            double base = 0.0, deep = 0.0;          // STRATA_SPEC_PCUM (0: no product cut)
            int64_t d0 = 16384, d1 = 49152;
            int more_n = 0, need = 1;               // STRATA_PS5_DRAFT_MORE
            float sure = 0.8f;
            int streak = 0, pause = 0, wait = 16;   // project-maya's Extra
            double rate = 0.55;
            float min_p = 0.0f;                     // the window being drafted (arm) and its chain's running state
            double thr = 0.0, prod = 1.0;
            bool all_sure = true;
            int more_cur = 0;
            unsigned long long windows = 0, rows = 0, cut = 0, extra_rows = 0, extra_kept = 0, paused = 0;

            void init(bool mtp_on, bool cost_rule) {
                const char* pc = std::getenv("STRATA_SPEC_PCUM");
                const char* dm = std::getenv("STRATA_PS5_DRAFT_MORE");
                if (pc == nullptr && dm == nullptr) return;
                if (!mtp_on || cost_rule) {
                    std::fprintf(stderr, "strata ps5: STRATA_SPEC_PCUM / STRATA_PS5_DRAFT_MORE need the MTP drafter and no "
                                         "STRATA_SPEC_COST: off\n");
                    return;
                }
                if (pc != nullptr) {
                    double v[4] = {0.0, -1.0, (double) d0, (double) d1};
                    const int got = std::sscanf(pc, "%lf,%lf,%lf,%lf", &v[0], &v[1], &v[2], &v[3]);
                    base = std::clamp(got >= 1 ? v[0] : 0.0, 0.0, 1.0);
                    deep = std::clamp(got >= 2 && v[1] >= 0.0 ? v[1] : base, 0.0, 1.0);
                    if (got >= 4) { d0 = (int64_t) v[2]; d1 = (int64_t) v[3]; }
                    std::fprintf(stderr, "strata ps5: STRATA_SPEC_PCUM: the MTP window ends where its drafts' probability "
                                         "product falls below %.3g (to position %lld) .. %.3g (from %lld)\n", base,
                                 (long long) d0, deep, (long long) d1);
                }
                if (dm != nullptr) {
                    double v[3] = {0.0, 0.8, 1.0};
                    const int got = std::sscanf(dm, "%lf,%lf,%lf", &v[0], &v[1], &v[2]);
                    more_n = got >= 1 ? std::clamp((int) v[0], 0, 4) : 0;
                    sure = (float) std::clamp(got >= 2 ? v[1] : 0.8, 0.0, 1.0);
                    need = got >= 3 ? std::clamp((int) v[2], 0, 64) : 1;
                    if (more_n > 0)
                        std::fprintf(stderr, "strata ps5: STRATA_PS5_DRAFT_MORE=%d: MTP windows of --spec - %d rows, up to %d "
                                             "more after %d window(s) whose drafts were all kept, while every draft is at "
                                             "least %.2f\n", more_n, more_n, more_n, need, (double) sure);
                }
                on = pc != nullptr || more_n > 0;
            }
            double at(int64_t pos) const {   // STRATA_SPEC_PCUM's threshold at a position (upstream's PcumRule::at)
                if (deep == base || d1 <= d0) return pos >= d1 ? deep : base;
                const double t = std::clamp((double) (pos - d0) / (double) (d1 - d0), 0.0, 1.0);
                return base + (deep - base) * t;
            }
            int ucap(int cap) const { return std::max(1, cap - more_n); }   // the usual window's rows
            int now() {                      // rows a window may add now (project-maya's Extra::now)
                if (pause > 0) { --pause; ++paused; return 0; }
                return need > 0 ? std::min(more_n, streak / need) : more_n;
            }
            // before the drafter runs: the floor and threshold of the window it drafts for (at position pos)
            void arm(double mp, int64_t pos) {
                min_p = (float) mp;
                thr = at(pos);
                more_cur = more_n > 0 ? now() : 0;
            }
            // the chain rule: draft idx (probability pj) was just made; draft idx + 1 is made only if the window can hold it
            bool keep(int idx, float pj, int cap) {
                if (idx == 0) { prod = 1.0; all_sure = true; }
                prod *= (double) pj;
                all_sure = all_sure && pj >= sure;
                const int uc = ucap(cap), c = std::min(cap, uc + more_cur);
                const bool kept = pj >= min_p && prod >= thr && idx + 2 <= c && (idx + 1 < uc || all_sure);
                return kept && idx + 3 <= c && (idx + 2 < uc || all_sure);
            }
            // the window: 1 + the drafts kept, at most cap rows (the rule keep() drafted for, operation for operation)
            int window(const float* dprob, int cap, double mp, int64_t pos) {
                const double t = at(pos);
                const int uc = ucap(cap), c = std::min(cap, uc + more_cur);
                int T = 1;
                double pr = 1.0;
                bool sure_all = true;
                while (T < c) {
                    const float pj = dprob[(size_t) T - 1];
                    if (pj < (float) mp) break;
                    pr *= (double) pj;
                    if (pr < t) { ++cut; break; }
                    sure_all = sure_all && pj >= sure;
                    if (T >= uc && !sure_all) break;
                    ++T;
                }
                rows += (unsigned long long) T;
                if (T > uc) extra_rows += (unsigned long long) (T - uc);
                if (++windows % 1000 == 0)
                    std::fprintf(stderr, "strata ps5 window rule: %llu windows, %.3f rows each, %llu cut by the product, %llu "
                                         "rows added (%llu of their drafts kept), %llu windows paused\n", windows,
                                 (double) rows / (double) windows, cut, extra_rows, extra_kept, paused);
                return T;
            }
            // after the verify: an MTP window's k drafts, `kept` of them accepted (project-maya's Extra::seen)
            void seen(int k, int kept, int cap) {
                if (more_n <= 0) return;
                const int base_d = ucap(cap) - 1;
                streak = k > 0 && kept == k ? streak + 1 : 0;
                if (k <= base_d) return;
                const bool held = kept > base_d;
                if (held) extra_kept += (unsigned long long) (kept - base_d);
                rate = 0.875 * rate + (held ? 0.125 : 0.0);
                if (held) wait = 16;
                if (rate < 0.5) { pause = wait; wait = std::min(wait * 2, 512); rate = 0.55; }
            }
        };
