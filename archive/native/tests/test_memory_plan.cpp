// SPDX-License-Identifier: MIT
#include "ps5_native/memory_plan.hpp"
#include <cstdio>
#include <stdexcept>
int main() {
    try {
        const auto plan = ps5_native::make_memory_plan(32768, 32, 337715200ULL);
        if (!plan.synthetic)
            throw std::runtime_error("host plan did not mark synthetic capacity");
        if (plan.required_bytes > plan.available_bytes)
            throw std::runtime_error("plan exceeds available memory");
        if (plan.qsa_state_bytes < (1ULL << 30))
            throw std::runtime_error("QSA state was not planned");
        if (plan.head_bytes != 337715200ULL)
            throw std::runtime_error("head reservation differs");
        if (plan.dense_tile_bytes == 0 || plan.expert_slots == 0)
            throw std::runtime_error("plan has no weights/staging budget");
        if (!plan.gpu_limit_bytes || plan.gpu_limit_bytes > plan.available_bytes)
            throw std::runtime_error("plan has no enforced GPU allocation limit");
        // The GPU pool left after the trunk's own GPU categories. This is the
        // figure an optional component (the MTP drafter) is admitted against, so
        // it must be exactly the limit minus those categories and never exceed
        // the limit itself.
        if (plan.gpu_unreserved_bytes > plan.gpu_limit_bytes)
            throw std::runtime_error("plan reserves more GPU bytes than its limit");
        {
            const uint64_t trunk_gpu = plan.dense_resident_bytes + plan.staging_bytes +
                                       plan.head_bytes + plan.qsa_gpu_bytes +
                                       plan.hc_gpu_bytes + plan.ple_gpu_bytes;
            if (plan.gpu_limit_bytes - plan.gpu_unreserved_bytes != trunk_gpu)
                throw std::runtime_error("plan GPU headroom does not match its GPU categories");
        }
        if (!plan.checkpoint_bytes || plan.checkpoint_bytes > plan.available_bytes)
            throw std::runtime_error("plan has no checkpoint reservation");
        if (plan.cpu_reserved_bytes + plan.head_bytes + plan.dense_resident_bytes + plan.staging_bytes
            != plan.required_bytes)
            throw std::runtime_error("plan categories do not add up");
        // A requested expert tier is granted up to what fits, one slot per
        // largest expert payload, and the GPU categories still fit the limit.
        {
            ps5_native::MemoryPlanGeometry g;
            g.expert_slot_bytes = 1441792;
            g.expert_stage_request = 2048ULL << 20;
            const auto tier = ps5_native::make_memory_plan(g);
            const auto gpu = [](const ps5_native::MemoryPlan& q) {
                return q.dense_resident_bytes + q.staging_bytes + q.head_bytes + q.qsa_gpu_bytes +
                       q.hc_gpu_bytes + q.ple_gpu_bytes;
            };
            if (tier.staging_bytes <= plan.staging_bytes || tier.staging_bytes > g.expert_stage_request)
                throw std::runtime_error("requested expert tier was not granted within the request");
            if (tier.expert_slots != tier.staging_bytes / g.expert_slot_bytes || tier.expert_slots <= 128)
                throw std::runtime_error("expert tier slots do not follow the slot size");
            if (tier.required_bytes > tier.available_bytes || gpu(tier) > tier.gpu_limit_bytes)
                throw std::runtime_error("expert tier exceeds the pool or the GPU limit");
            g.expert_stage_request = 64ULL << 30;   // far more than any pool
            const auto reduced = ps5_native::make_memory_plan(g);
            if (reduced.required_bytes > reduced.available_bytes || gpu(reduced) > reduced.gpu_limit_bytes)
                throw std::runtime_error("an oversized request was not reduced to fit");
            if (reduced.limiting.empty())
                throw std::runtime_error("reduced tier does not say what limited it");
        }
        const auto narrow = ps5_native::make_memory_plan(32768, 1, 337715200ULL);
        if (!(plan.activation_bytes > narrow.activation_bytes))
            throw std::runtime_error("prefill window did not affect the activation estimate");
        ps5_native::MemoryPlanGeometry split;
        split.layers = 8; split.qsa_layers = 2; split.gdn_layers = 6;
        split.hidden = 512; split.streams = 4; split.vocabulary = 4096;
        split.head_bytes = 1024 * 1024;
        const auto small = ps5_native::make_memory_plan(split);
        if (small.qsa_layers != 2 || small.gdn_layers != 6)
            throw std::runtime_error("plan did not use the supplied layer split");
        split.gpu_hc = true;
        const auto split_hc = ps5_native::make_memory_plan(split);
        if (!split_hc.hc_gpu_bytes || split_hc.hc_gpu_bytes > split_hc.required_bytes ||
            split_hc.required_bytes != small.required_bytes + split_hc.hc_gpu_bytes)
            throw std::runtime_error("GPU HC boundary plan was not charged");
        if (small.hc_gpu_bytes != 0)
            throw std::runtime_error("CPU HC boundaries were charged to the device");
        ps5_native::MemoryPlanGeometry ple = split;
        ple.gpu_ple = true;
        ple.ple_layers = 4;
        const auto split_ple = ps5_native::make_memory_plan(ple);
        if (!split_ple.ple_gpu_bytes || split_ple.required_bytes != split_hc.required_bytes + split_ple.ple_gpu_bytes)
            throw std::runtime_error("GPU PLE recurrence plan was not charged");
        if (small.ple_gpu_bytes != 0)
            throw std::runtime_error("CPU PLE recurrence was charged to the device");
        ps5_native::MemoryPlanGeometry real;
        real.layers = 48; real.qsa_layers = 12; real.gdn_layers = 36;
        real.hidden = 2560; real.streams = 4; real.vocabulary = 248320;
        real.context_tokens = 32768; real.prefill_window = 32;
        real.head_bytes = 337715200ULL;
        const auto real_plan = ps5_native::make_memory_plan(real);
        if (real_plan.required_bytes >= real_plan.available_bytes ||
            real_plan.gpu_limit_bytes < (4ULL << 30))
            throw std::runtime_error("real-geometry plan did not leave usable GPU headroom");
        // A real plan must leave room for an optional drafter, or MTP could
        // never be admitted on the console.
        if (real_plan.gpu_unreserved_bytes < (256ULL << 20))
            throw std::runtime_error("real-geometry plan leaves no headroom for an optional component");
        real.gpu_qsa_attention = true;
        const auto gpu_qsa_plan = ps5_native::make_memory_plan(real);
        if (gpu_qsa_plan.qsa_gpu_bytes < (1ULL << 30) ||
            gpu_qsa_plan.required_bytes >= gpu_qsa_plan.available_bytes)
            throw std::runtime_error("GPU QSA plan did not charge the device KV cache");
        real.gpu_qsa_scores = true;
        const auto gpu_scores_plan = ps5_native::make_memory_plan(real);
        if (gpu_scores_plan.qsa_gpu_bytes <= gpu_qsa_plan.qsa_gpu_bytes)
            throw std::runtime_error("GPU QSA plan did not charge pooled scoring state");
        real.gpu_qsa_norm = true;
        const auto gpu_norm_plan = ps5_native::make_memory_plan(real);
        if (gpu_norm_plan.qsa_gpu_bytes <= gpu_scores_plan.qsa_gpu_bytes)
            throw std::runtime_error("GPU QSA plan did not charge norm buffers");
        real.gpu_qsa_pool = true;
        const auto gpu_pool_plan = ps5_native::make_memory_plan(real);
        if (gpu_pool_plan.qsa_gpu_bytes <= gpu_norm_plan.qsa_gpu_bytes)
            throw std::runtime_error("GPU QSA plan did not charge pooling buffers");
        real.gpu_qsa_select = true;
        const auto gpu_select_plan = ps5_native::make_memory_plan(real);
        if (gpu_select_plan.qsa_gpu_bytes <= gpu_pool_plan.qsa_gpu_bytes)
            throw std::runtime_error("GPU QSA plan did not charge selection buffers");
        // GDN state now follows the geometry fields instead of a hard-coded
        // 128/48 pair, so a model with more value heads must plan more state.
        ps5_native::MemoryPlanGeometry gdn = split;
        const auto before_gdn = ps5_native::make_memory_plan(gdn);
        gdn.gdn_value_heads = 96;
        const auto after_gdn = ps5_native::make_memory_plan(gdn);
        if (after_gdn.gdn_state_bytes <= before_gdn.gdn_state_bytes)
            throw std::runtime_error("GDN state plan ignored the value-head count");
        // QSA geometry likewise drives the state and the device caches.
        ps5_native::MemoryPlanGeometry qsa = split;
        const auto before_qsa = ps5_native::make_memory_plan(qsa);
        qsa.qsa_head_dim = 512;
        const auto after_qsa = ps5_native::make_memory_plan(qsa);
        if (after_qsa.qsa_state_bytes <= before_qsa.qsa_state_bytes)
            throw std::runtime_error("QSA state plan ignored the head dimension");
        ps5_native::MemoryPlanGeometry bad = split;
        bad.qsa_layers = 7;
        bool rejected = false;
        try { (void)ps5_native::make_memory_plan(bad); }
        catch (const std::runtime_error&) { rejected = true; }
        if (!rejected) throw std::runtime_error("inconsistent layer split was admitted");
        const auto wide = ps5_native::make_memory_plan(131072, 32, 337715200ULL);
        if (wide.qsa_state_bytes < (6ULL << 30))
            throw std::runtime_error("128K QSA state was not planned");
        bool refused = false;
        try { (void)ps5_native::make_memory_plan(524288, 32, 337715200ULL); }
        catch (const std::runtime_error&) { refused = true; }
        if (!refused) throw std::runtime_error("256K plan was admitted without enough memory");
        std::printf("{\"status\":\"ok\",\"required\":%llu,\"available\":%llu,\"qsa\":%llu,\"head\":%llu}\n",
                    (unsigned long long)plan.required_bytes, (unsigned long long)plan.available_bytes,
                    (unsigned long long)plan.qsa_state_bytes, (unsigned long long)plan.head_bytes);
        return 0;
    } catch (const std::exception& error) {
        std::printf("{\"status\":\"error\",\"error\":\"%s\"}\n", error.what());
        return 1;
    }
}
