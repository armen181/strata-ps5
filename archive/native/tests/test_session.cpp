// SPDX-License-Identifier: MIT
#include "ps5_native/qwen4exp_session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance, const char*);

namespace {
struct Result {
    std::vector<float> logits;
    uint64_t heads = 0;
};

Result run(ps5_native::VulkanCompute& gpu, const char* path, uint32_t window,
           const std::vector<int32_t>& tokens, uint32_t count, bool gpu_qsa = false,
           bool gpu_scores = false, bool gpu_norm = false, bool gpu_pool = false,
           bool gpu_hc = false, bool gpu_ple = false, bool gpu_select = false) {
    ps5_native::Qwen4ExpSession::Config config;
    config.strict_geometry = false;
    config.max_tokens = window;
    config.gpu_qsa_attention = gpu_qsa;
    config.gpu_qsa_scores = gpu_scores;
    config.gpu_qsa_norm = gpu_norm;
    config.gpu_qsa_pool = gpu_pool;
    config.gpu_qsa_select = gpu_select;
    config.gpu_hc = gpu_hc;
    config.gpu_ple = gpu_ple;
    ps5_native::Qwen4ExpSession session(gpu, path, config);
    session.evaluate_trunk(tokens.data(), count);
    const uint64_t trunk_heads = session.head_evaluations();
    if (trunk_heads != 0) throw std::runtime_error("trunk evaluated the output head");
    const float* logits = session.evaluate_last_logits();
    if (session.head_evaluations() != 1) throw std::runtime_error("final head count differs");
    return {std::vector<float>(logits, logits + session.vocabulary()), session.head_evaluations()};
}

uint64_t checkpoint_bytes(const ps5_native::SequenceCheckpoint& state) {
    uint64_t bytes = state.tokens.size() * sizeof(int32_t) + state.residual.size() * 4 + state.logits.size() * 4;
    for (const auto* list : {&state.gdn, &state.qsa, &state.ple})
        for (const auto& blob : *list) bytes += blob.size();
    return bytes;
}

void compare(const std::vector<float>& reference, const Result& candidate, const char* label,
             float& worst_abs, float& worst_rel) {    if (reference.size() != candidate.logits.size()) throw std::runtime_error("logit size differs");
    for (size_t i = 0; i < reference.size(); ++i) {
        if (!std::isfinite(candidate.logits[i])) throw std::runtime_error("nonfinite logits");
        const float diff = std::fabs(reference[i] - candidate.logits[i]);
        const float rel = diff / std::max(1e-6f, std::fabs(reference[i]));
        if (diff > worst_abs) worst_abs = diff;
        if (rel > worst_rel) worst_rel = rel;
        if (diff > 2e-3f && rel > 1e-3f)
            throw std::runtime_error(std::string("window logits differ: ") + label);
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::runtime_error("expected fixture path");
        const int length = argc >= 3 ? std::atoi(argv[2]) : 73;
        if (length < 1 || length > 4096) throw std::runtime_error("invalid sequence length");
        ps5_native::VulkanCompute gpu(vkGetInstanceProcAddr);
        constexpr int32_t kTokens[] = {1, 2, 3, 4, 5, 6};
        std::vector<int32_t> tokens;
        tokens.resize(size_t(length));
        for (int i = 0; i < length; ++i) tokens[size_t(i)] = kTokens[(i * 5 + 3) % 6];

        // Exercise the title's memory-plan path on the same fixture: the plan
        // must be derived from loaded geometry, set a real allocation bound,
        // and still produce a working evaluation.
        {
            ps5_native::Qwen4ExpSession::Config config;
            config.strict_geometry = false;
            config.max_tokens = 32;
            config.use_memory_plan = true;
            config.gpu_hc = true;
            config.gpu_ple = true;
            config.gpu_qsa_select = true;
            ps5_native::Qwen4ExpSession planned(gpu, argv[1], config);
            const auto& plan = planned.memory_plan();
            if (!plan.required_bytes || !plan.gpu_limit_bytes || plan.prefill_window != 32)
                throw std::runtime_error("memory plan was not applied");
            if (!plan.hc_gpu_bytes || plan.hc_gpu_bytes > plan.required_bytes)
                throw std::runtime_error("GPU HC boundary buffers were not charged to the plan");
            if (!plan.ple_gpu_bytes || plan.ple_gpu_bytes > plan.required_bytes)
                throw std::runtime_error("GPU PLE state buffers were not charged to the plan");
            if (!plan.qsa_gpu_bytes || plan.qsa_gpu_bytes > plan.required_bytes)
                throw std::runtime_error("GPU QSA selection buffers were not charged to the plan");
            if (plan.qsa_layers + plan.gdn_layers != planned.layers())
                throw std::runtime_error("memory plan layer split differs from the fixture");
            planned.evaluate_trunk(tokens.data(), 8);
            (void)planned.evaluate_last_logits();
            // A resident head must not reread weights on a repeat projection.
            const uint64_t reads = planned.model_read_bytes();
            (void)planned.evaluate_last_logits();
            if (planned.model_read_bytes() != reads)
                throw std::runtime_error("resident output head performed a steady-state read");
            const auto memory = planned.gpu_memory_stats();
            if (!memory.allocated_bytes || !memory.limit_bytes || memory.peak_allocated_bytes < memory.allocated_bytes)
                throw std::runtime_error("Vulkan allocation accounting is missing");
            if (!memory.dense_limit_bytes || !memory.dense_used_bytes ||
                memory.dense_used_bytes > memory.dense_limit_bytes ||
                memory.dense_peak_bytes > memory.dense_limit_bytes)
                throw std::runtime_error("aggregate dense residency budget was not enforced");
            // R03: the settled plan is enumerated before allocation and the
            // placement log must agree with it.
            const auto& inventory = planned.dense_inventory();
            if (inventory.matrices.empty())
                throw std::runtime_error("dense inventory is empty");
            if (inventory.resident_bytes + inventory.streamed_bytes > inventory.total_bytes)
                throw std::runtime_error("dense inventory categories exceed the total");
            if (inventory.planned)
                throw std::runtime_error("dense inventory was planned without the opt-in flag");
            const auto& placement = planned.dense_placement();
            (void)placement;
            if (!placement.entries().empty())
                throw std::runtime_error("dense placement was logged without a settled plan");
        }
        // The settled inventory decides residency for the whole model at once.
        {
            ps5_native::Qwen4ExpSession::Config config;
            config.strict_geometry = false;
            config.max_tokens = 8;
            config.use_memory_plan = true;
            config.planned_dense_residency = true;
            ps5_native::Qwen4ExpSession settled(gpu, argv[1], config);
            const auto& inventory = settled.dense_inventory();
            if (!inventory.planned || inventory.matrices.empty())
                throw std::runtime_error("dense inventory was not planned");
            if (inventory.resident_bytes > inventory.budget_bytes)
                throw std::runtime_error("planned residency exceeds the aggregate dense budget");
            // Every matrix is either resident or streamed, and the bytes the
            // plan could not admit are a subset of the streamed bytes.
            if (inventory.resident_bytes + inventory.streamed_bytes != inventory.total_bytes)
                throw std::runtime_error("dense plan categories do not cover every matrix");
            if (inventory.unadmitted_bytes > inventory.streamed_bytes)
                throw std::runtime_error("dense plan unadmitted bytes exceed the streamed bytes");
            // Every matrix must be decided: an `undecided` entry means the
            // constructor fell back to its old rule for that matrix.
            for (const auto& matrix : inventory.matrices)
                if (matrix.residency == ps5_native::DenseResidency::undecided)
                    throw std::runtime_error("dense plan left a matrix undecided: " + matrix.name);
            // The head is priority resident, and the placement log must record
            // it as fully resident.
            const std::string head = "output.weight";
            if (ps5_native::residency_of(inventory, head) != ps5_native::DenseResidency::head)
                throw std::runtime_error("output head was not planned resident");
            const auto& placement = settled.dense_placement();
            if (placement.entries().empty())
                throw std::runtime_error("dense placement was not recorded");
            const std::string summary = placement.summary_json();
            if (summary.find("\"agrees\":true") == std::string::npos)
                throw std::runtime_error("dense placement disagrees with the plan: " + summary);
            bool head_resident = false;
            for (const auto& entry : placement.entries())
                if (entry.name.rfind(head, 0) == 0) head_resident = entry.resident;
            if (!head_resident)
                throw std::runtime_error("output head was not resident after allocation");
            // A second projection of the head reads nothing; the plan did not
            // just move the same streaming around.
            settled.evaluate_trunk(tokens.data(), 8);
            (void)settled.evaluate_last_logits();
            const uint64_t reads = settled.model_read_bytes();
            (void)settled.evaluate_last_logits();
            if (settled.model_read_bytes() != reads)
                throw std::runtime_error("planned-resident head performed a steady-state read");
        }
        // Layer-major prefill gives the same logits, bit for bit, as the
        // window-major order, leaves the same last window and state for the next
        // step, and is used only when the call spans more than one window.
        {
            auto make = [](uint32_t major) {
                ps5_native::Qwen4ExpSession::Config c;
                c.strict_geometry = false;
                c.max_tokens = 8;
                c.prefill_layer_major_tokens = major;
                return c;
            };
            ps5_native::Qwen4ExpSession window_major(gpu, argv[1], make(0));
            ps5_native::Qwen4ExpSession layer_major(gpu, argv[1], make(16));
            if (window_major.prefill_chunk() != 8 || layer_major.prefill_chunk() != 16)
                throw std::runtime_error("prefill chunk does not follow the layer-major setting");
            const uint32_t n = uint32_t(std::min<size_t>(tokens.size(), 37));   // 16 + 16 + 5: partial windows
            const uint32_t chunk = layer_major.prefill_chunk();
            for (uint32_t base = 0; base < n; base += 8)
                window_major.evaluate_trunk(tokens.data() + base, std::min(8u, n - base));
            for (uint32_t base = 0; base < n; base += chunk)
                layer_major.evaluate_trunk(tokens.data() + base, std::min(chunk, n - base));
            if (window_major.last_window() != layer_major.last_window())
                throw std::runtime_error("layer-major prefill left a different last window");
            const size_t vocab = window_major.vocabulary();
            for (int step = 0; step < 2; ++step) {
                const float* a = window_major.evaluate_last_logits();
                std::vector<float> first(a, a + vocab);
                const float* b = layer_major.evaluate_last_logits();
                for (size_t i = 0; i < vocab; ++i)
                    if (first[i] != b[i]) throw std::runtime_error("layer-major prefill changed the logits");
                const int32_t next = tokens[size_t(step)];
                window_major.evaluate_trunk(&next, 1);
                layer_major.evaluate_trunk(&next, 1);
            }
            std::fprintf(stderr, "layer-major prefill: %u tokens, logits identical\n", n);
            auto plain_config = make(16);
            auto grouped_config = make(16);
            grouped_config.expert_group = true;
            ps5_native::Qwen4ExpSession plain(gpu, argv[1], plain_config);
            ps5_native::Qwen4ExpSession grouped(gpu, argv[1], grouped_config);
            gpu.reset_stats();
            for (uint32_t base = 0; base < n; base += chunk)
                plain.evaluate_trunk(tokens.data() + base, std::min(chunk, n - base));
            const uint64_t plain_submits = gpu.stats().submits;
            gpu.reset_stats();
            for (uint32_t base = 0; base < n; base += chunk)
                grouped.evaluate_trunk(tokens.data() + base, std::min(chunk, n - base));
            const uint64_t grouped_submits = gpu.stats().submits;
            const float* pa = plain.evaluate_last_logits();
            std::vector<float> plain_logits(pa, pa + vocab);
            const float* ga = grouped.evaluate_last_logits();
            for (size_t i = 0; i < vocab; ++i)
                if (plain_logits[i] != ga[i]) throw std::runtime_error("grouped experts changed the logits");
            if (!(grouped_submits < plain_submits))
                throw std::runtime_error("grouped experts did not reduce GPU submissions");
            std::fprintf(stderr, "grouped experts: logits identical, submits %llu -> %llu\n",
                         (unsigned long long) plain_submits, (unsigned long long) grouped_submits);
            // CPU attention workers: identical logits to the serial heads.
            auto threaded_config = make(16);
            threaded_config.cpu_workers = 3;
            ps5_native::Qwen4ExpSession threaded(gpu, argv[1], threaded_config);
            for (uint32_t base = 0; base < n; base += chunk)
                threaded.evaluate_trunk(tokens.data() + base, std::min(chunk, n - base));
            const float* ta = threaded.evaluate_last_logits();
            for (size_t i = 0; i < vocab; ++i)
                if (plain_logits[i] != ta[i]) throw std::runtime_error("CPU attention workers changed the logits");
            std::fprintf(stderr, "cpu workers: logits identical\n");
            // Next-layer prefetch: identical logits through prefill and decode.
            auto predict_config = make(16);
            predict_config.expert_predict = 10;
            ps5_native::Qwen4ExpSession predicting(gpu, argv[1], predict_config);
            ps5_native::Qwen4ExpSession reference(gpu, argv[1], make(16));
            for (uint32_t base = 0; base < n; base += chunk) {
                predicting.evaluate_trunk(tokens.data() + base, std::min(chunk, n - base));
                reference.evaluate_trunk(tokens.data() + base, std::min(chunk, n - base));
            }
            for (int step = 0; step < 4; ++step) {
                const float* r = reference.evaluate_last_logits();
                std::vector<float> want(r, r + vocab);
                const float* q = predicting.evaluate_last_logits();
                for (size_t i = 0; i < vocab; ++i)
                    if (want[i] != q[i]) throw std::runtime_error("expert prefetch changed the logits");
                const int32_t next = tokens[size_t(step + 3)];
                predicting.evaluate_trunk(&next, 1);
                reference.evaluate_trunk(&next, 1);
            }
            std::fprintf(stderr, "expert prefetch: logits identical, %llu predictions\n",
                         (unsigned long long) predicting.expert_cache_stats().prediction_submitted);
        }
        // Constructor failure must not leave the executor's limits changed. The
        // audit probe started at a 512 MiB GPU / 32 MiB dense limit, failed a
        // planned session after it had installed the plan's limits, and found
        // 13.8 GB / 4 GiB left behind because a throwing constructor never runs
        // the destructor.
        {
            const uint64_t gpu_limit = 512ULL << 20, dense_limit = 32ULL << 20;
            gpu.set_allocation_limit(gpu_limit);
            gpu.set_dense_resident_limit(dense_limit);
            const auto before = gpu.memory_stats();
            bool rejected = false;
            try {
                ps5_native::Qwen4ExpSession::Config config;
                config.strict_geometry = false;
                config.use_memory_plan = true;
                config.max_tokens = 8;
                config.expert_workers = 0; // invalid, detected after the limits change
                ps5_native::Qwen4ExpSession invalid(gpu, argv[1], config);
            } catch (const std::runtime_error&) { rejected = true; }
            if (!rejected) throw std::runtime_error("invalid planned session was admitted");
            const auto after = gpu.memory_stats();
            if (after.limit_bytes != before.limit_bytes || after.dense_limit_bytes != before.dense_limit_bytes)
                throw std::runtime_error("failed construction left changed executor limits");
            if (after.allocated_bytes != before.allocated_bytes || after.dense_used_bytes != before.dense_used_bytes)
                throw std::runtime_error("failed construction leaked tracked allocations");
            // A successful session still restores on destruction.
            {
                ps5_native::Qwen4ExpSession::Config config;
                config.strict_geometry = false;
                config.use_memory_plan = true;
                config.max_tokens = 4;
                ps5_native::Qwen4ExpSession valid(gpu, argv[1], config);
                if (gpu.memory_stats().limit_bytes == gpu_limit)
                    throw std::runtime_error("planned session did not install its limit");
            }
            const auto restored = gpu.memory_stats();
            if (restored.limit_bytes != gpu_limit || restored.dense_limit_bytes != dense_limit)
                throw std::runtime_error("session destruction did not restore executor limits");
            gpu.set_allocation_limit(0);
            gpu.set_dense_resident_limit(0);
        }
        gpu.set_allocation_limit(0);
        const Result reference = run(gpu, argv[1], 1, tokens, tokens.size());
        float worst_abs = 0, worst_rel = 0;
        {
            const Result gpu_attention = run(gpu, argv[1], 4, tokens, tokens.size(), true, false);
            compare(reference.logits, gpu_attention, "gpu-qsa-attention", worst_abs, worst_rel);
            const Result gpu_both = run(gpu, argv[1], 4, tokens, tokens.size(), true, true);
            compare(reference.logits, gpu_both, "gpu-qsa-attention-scores", worst_abs, worst_rel);
            const Result gpu_selected = run(gpu, argv[1], 4, tokens, tokens.size(), false, true, false, false,
                                            false, false, true);
            compare(reference.logits, gpu_selected, "gpu-qsa-scores-select", worst_abs, worst_rel);
            const Result gpu_normed = run(gpu, argv[1], 4, tokens, tokens.size(), true, true, true, true);
            compare(reference.logits, gpu_normed, "gpu-qsa-all", worst_abs, worst_rel);
            // The whole trunk on the device: GPU QSA stages plus the GPU HC
            // boundaries (RMS norm, stream combine, gated residual write) on
            // every mixer, including the final one that feeds the head, and
            // the GPU PLE recurrence.
            const Result gpu_all = run(gpu, argv[1], 4, tokens, tokens.size(), true, true, true, true, true, true, true);
            compare(reference.logits, gpu_all, "gpu-hc-boundaries-ple-state-select", worst_abs, worst_rel);
        }
        for (uint32_t window : {1u, 4u, 8u, 16u, 32u}) {
            const Result candidate = run(gpu, argv[1], window, tokens, tokens.size());
            compare(reference.logits, candidate, "full", worst_abs, worst_rel);
        }

        // Final positions at real window/block boundaries, including the QSA
        // block and the PLE/GDN convolution wrap.
        for (uint32_t prefix : {3u, 7u, 32u, 33u}) {
            if (prefix >= uint32_t(length)) continue;
            const Result expected = run(gpu, argv[1], 1, tokens, prefix);
            for (uint32_t window : {1u, 4u, 8u, 32u}) {
                const Result candidate = run(gpu, argv[1], window, tokens, prefix);
                compare(expected.logits, candidate, "prefix", worst_abs, worst_rel);
            }
        }

        // Replay-based checkpoint/rollback: restore must reproduce the state
        // after the committed prefix, not the rejected continuation.
        {
            const Result prefix_reference = run(gpu, argv[1], 1, tokens, 40);
            ps5_native::Qwen4ExpSession::Config config;
            config.strict_geometry = false;
            config.max_tokens = 4;
            ps5_native::Qwen4ExpSession session(gpu, argv[1], config);
            session.evaluate_trunk(tokens.data(), 32);
            const auto status = session.sequence_status();
            if (!status.valid || status.position != 32 || !status.last_hidden_valid || status.logits_valid)
                throw std::runtime_error("sequence status after prefix differs");
            const auto checkpoint = session.checkpoint();
            session.evaluate_trunk(tokens.data() + 32, 8);
            const uint64_t reads = session.model_read_bytes();
            session.restore(checkpoint);
            if (session.model_read_bytes() != reads)
                throw std::runtime_error("restore reread the model prefix");
            if (session.sequence_status().position != 32) throw std::runtime_error("restore position differs");
            session.evaluate_trunk(tokens.data() + 32, 8);
            const float* rolled = session.evaluate_last_logits();
            compare(prefix_reference.logits, {std::vector<float>(rolled, rolled + session.vocabulary()), 1},
                    "rollback", worst_abs, worst_rel);
        }

        // A checkpoint taken after the head projection restores valid logits
        // without another head evaluation or any model read.
        {
            ps5_native::Qwen4ExpSession::Config config;
            config.strict_geometry = false;
            config.max_tokens = 8;
            ps5_native::Qwen4ExpSession session(gpu, argv[1], config);
            session.evaluate_trunk(tokens.data(), 16);
            const float* original = session.evaluate_last_logits();
            const std::vector<float> expected(original, original + session.vocabulary());
            const auto checkpoint = session.checkpoint();
            // The estimate is an upper bound on the serialized blob, so a
            // caller can budget a cached prefix without discovering the cost on
            // allocation.
            if (session.checkpoint_bytes() < checkpoint_bytes(checkpoint))
                throw std::runtime_error("checkpoint size estimate under-reserves");
            // The QSA term is the active prefix, not the configured context. The
            // full-capacity KV footprint at this context is 32,768 cells of two
            // 256-wide heads, K and V, in FP32: 128 MiB per QSA layer. A
            // 16-token checkpoint must not carry that.
            // The QSA term is the active prefix, not the configured context. The
            // full-capacity KV footprint at this context is 32,768 cells of two
            // 256-wide heads, K and V, in FP32: 128 MiB per QSA layer. A
            // 16-token checkpoint must carry about 70 KB, not that.
            for (const auto& blob : checkpoint.qsa) {
                if (blob.empty()) continue;   // the GDN layers have no QSA state
                if (blob.size() >= (1ULL << 20))
                    throw std::runtime_error("a short-prompt QSA checkpoint still carries the whole context");
                if (blob.size() < 64)
                    throw std::runtime_error("a QSA checkpoint is smaller than its header");
            }
            if (session.checkpoint_bytes() >= (64ULL << 20))
                throw std::runtime_error("a short-prompt checkpoint still reserves the whole context");
            session.evaluate_trunk(tokens.data() + 16, 4);
            (void)session.evaluate_last_logits();
            const uint64_t reads = session.model_read_bytes();
            const uint64_t heads = session.head_evaluations();
            session.restore(checkpoint);
            if (session.model_read_bytes() != reads || session.head_evaluations() != heads)
                throw std::runtime_error("logit checkpoint restore performed work");
            const float* restored = session.logits();
            for (size_t i = 0; i < expected.size(); ++i)
                if (restored[i] != expected[i]) throw std::runtime_error("restored logits differ");
        }

        // Bounded draft-window rollback: restore GDN/QSA/PLE without replaying
        // the prefix, then reproduce the reference continuation.
        {
            const Result expected = run(gpu, argv[1], 4, tokens, 28);
            ps5_native::Qwen4ExpSession::Config config;
            config.strict_geometry = false;
            config.max_tokens = 4;
            ps5_native::Qwen4ExpSession session(gpu, argv[1], config);
            session.evaluate_trunk(tokens.data(), 24);
            const auto window = session.window_checkpoint();
            session.evaluate_trunk(tokens.data() + 24, 4);
            const uint64_t reads = session.model_read_bytes();
            session.restore_window(window);
            if (session.model_read_bytes() != reads)
                throw std::runtime_error("window rollback reread the model");
            session.evaluate_trunk(tokens.data() + 24, 4);
            const float* index_logits = session.evaluate_logits_at(3);
            const std::vector<float> indexed(index_logits, index_logits + session.vocabulary());
            const float* last_logits = session.evaluate_last_logits();
            const std::vector<float> last(last_logits, last_logits + session.vocabulary());
            if (indexed != last) throw std::runtime_error("position logits differ from last logits");
            compare(expected.logits, {last, 1}, "window-rollback", worst_abs, worst_rel);
        }

        // Speculative verification sequence: greedy drafts evaluated in one
        // window must match sequential greedy logits at every position.
        {
            ps5_native::Qwen4ExpSession::Config config;
            config.strict_geometry = false;
            config.max_tokens = 8;
            ps5_native::Qwen4ExpSession session(gpu, argv[1], config);
            session.evaluate_trunk(tokens.data(), 16);
            session.evaluate_last_logits();
            const auto window = session.window_checkpoint();
            const auto argmax = [&](const float* logits) {
                int32_t best = 0;
                for (uint32_t i = 1; i < session.vocabulary(); ++i)
                    if (logits[i] > logits[best]) best = int32_t(i);
                return best;
            };
            const std::vector<float> first(session.logits(), session.logits() + session.vocabulary());
            std::vector<int32_t> drafts;
            for (int i = 0; i < 4; ++i) {
                const int32_t id = argmax(session.logits());
                drafts.push_back(id);
                session.evaluate_trunk(&id, 1);
                session.evaluate_last_logits();
            }
            const std::vector<float> sequential(session.logits(), session.logits() + session.vocabulary());
            session.restore_window(window);
            session.evaluate_trunk(drafts.data(), uint32_t(drafts.size()));
            for (size_t i = 0; i < drafts.size(); ++i) {
                const float* logits = i == 0 ? first.data() : session.evaluate_logits_at(uint32_t(i - 1));
                if (argmax(logits) != drafts[i]) throw std::runtime_error("draft verification differs");
            }
            const float* windowed = session.evaluate_logits_at(uint32_t(drafts.size() - 1));
            compare(sequential, {std::vector<float>(windowed, windowed + session.vocabulary()), 1},
                    "speculative-window", worst_abs, worst_rel);
        }

        // Irregular outer chunks through a window-32 session.
        {
            ps5_native::Qwen4ExpSession::Config config;
            config.strict_geometry = false;
            config.max_tokens = 32;
            ps5_native::Qwen4ExpSession session(gpu, argv[1], config);
            size_t at = 0;
            for (size_t chunk : {size_t(3), size_t(7), size_t(1), size_t(19)}) {
                if (at >= tokens.size()) break;
                const size_t take = std::min(chunk, tokens.size() - at);
                session.evaluate_trunk(tokens.data() + at, uint32_t(take));
                at += take;
            }
            if (at < tokens.size()) session.evaluate_trunk(tokens.data() + at, uint32_t(tokens.size() - at));
            if (session.head_evaluations() != 0) throw std::runtime_error("irregular trunk evaluated head");
            const float* logits = session.evaluate_last_logits();
            compare(reference.logits, {std::vector<float>(logits, logits + session.vocabulary()), 1},
                    "irregular", worst_abs, worst_rel);
        }

        std::printf("{\"status\":\"ok\",\"vocab\":%u,\"layers\":4,\"tokens\":%d,"
                    "\"max_abs\":%.9g,\"max_rel\":%.9g,\"head_evals\":1,\"window_max_diff\":%.9g}\n",
                    reference.logits.size(), length, worst_abs, worst_rel, worst_abs);
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"status\":\"error\",\"error\":\"%s\"}\n", error.what());
        return 1;
    }
}
