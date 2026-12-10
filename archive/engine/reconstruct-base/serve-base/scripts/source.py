#!/usr/bin/env python3
"""Apply the opt-in fresh-request frequency reset to an isolated cycle checkout."""
from pathlib import Path
import sys


def edit(root, rel, old, new):
    path = root / rel
    text = path.read_text()
    assert text.count(old) == 1, (rel, old[:100])
    path.write_text(text.replace(old, new))


root = Path(sys.argv[1])
edit(root, 'include/strata/core/expert_source.hpp',
     '    void demand_cache_window(); // caller: no preceding GPU window remains in flight',
     '    void demand_cache_request(); // opt-in history reset; serial serve, after GPU quiescence\n'
     '    void demand_cache_window(); // caller: no preceding GPU window remains in flight')
edit(root, 'src/core/expert_source.cpp', 'void FileExpertSource::demand_cache_window() {', '''
void FileExpertSource::demand_cache_request() {
    static const bool reset = [] {
        const char* v = std::getenv("STRATA_PS5_REQUEST_FREQ_RESET");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (!reset || !demand_active_) return;
    const char* policy = std::getenv("STRATA_PS5_DEMAND_POLICY");
    if (!policy || std::strcmp(policy, "cycle-frequency") != 0) return;
    std::unique_lock<std::mutex> lock(demand_mu_);
    demand_ahead_cv_.wait(lock, [&] { return demand_ahead_pending_.empty(); });
    // Invalidate a predictor still computing the preceding request's routes.
    // Slots, pending-publication rules and GPU epoch protection stay intact.
    ++demand_ahead_ticket_;
    demand_slots_.enable_cycle_frequency();
    std::fprintf(stderr, "demand cache: fresh request resets frequency history; slot contents retained\\n");
}

void FileExpertSource::demand_cache_window() {''')
edit(root, 'src/program/generate.cpp',
     '''            if (resume == 0) {
                strata::core::session_zero(ss, g, nullptr, main_cs);''',
     '''            if (resume == 0) {
                // A new conversation may use unrelated experts. Opt-in: forget
                // its predecessor's replacement counts, retaining valid blobs.
                // This cache is supported only by the single serial path.
                if (!multi_gpu && o.batch == 0 && o.pipeline_windows < 2)
                    src.demand_cache_request();
                strata::core::session_zero(ss, g, nullptr, main_cs);''')
print('applied optional request frequency reset')
edit(root, 'tests/core/file_gpu_stage_test.cpp',
     '''            s.demand_ahead_closed_=true;
            const auto reads=s.demand_ahead_reads_;''', '''
            // Frequency reset preserves ready ownership and refuses predictions
            // that were computed for the preceding conversation's ticket.
            s.demand_ahead_failed_=false;
            s.demand_cache_window();
            const auto previous_ticket=s.demand_prediction_ticket();
            std::vector<size_t> owners;
            for (size_t q=0;q<s.demand_slots_.size();++q)
                owners.push_back(s.demand_slots_.slot(q).owner);
            setenv("STRATA_PS5_REQUEST_FREQ_RESET","1",1);
            setenv("STRATA_PS5_DEMAND_POLICY","cycle-frequency",1);
            s.demand_cache_request();
            require(s.demand_prediction_ticket()==previous_ticket+1,"request reset retained stale ticket");
            for (size_t q=0;q<owners.size();++q)
                require(owners[q]==s.demand_slots_.slot(q).owner,"request reset lost a valid owner");
            const auto before_reset_prediction=s.demand_ahead_reads_;
            s.demand_predict(1,predicted,2,previous_ticket,2);
            require(s.demand_ahead_reads_==before_reset_prediction,"request reset accepted stale prediction");
            unsetenv("STRATA_PS5_REQUEST_FREQ_RESET");
            unsetenv("STRATA_PS5_DEMAND_POLICY");
            s.demand_ahead_closed_=true;
            const auto reads=s.demand_ahead_reads_;''')
