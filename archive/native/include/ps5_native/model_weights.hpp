// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/expert_stream.hpp"
#include "ps5_native/qsa_state.hpp"
#include "ps5_native/ple_state.hpp"
#include "strata/core/geometry.hpp"
#include <cstdint>
#include <vector>
namespace strata { class GgufModel; }
namespace ps5_native {
struct GdnWeights {
    // GGUF-native convolution order [channel][tap]. a contains the negative,
    // already transformed decay coefficient expected by Strata, not A_log.
    std::vector<float> conv, dt, a, gamma;
};
// Reads only this layer's small constants, checking their actual storage type
// before decoding. Native builds use bounded pread, never whole-file pointers.
GdnWeights load_gdn_weights(const strata::GgufModel&, uint32_t layer);
struct GdnLayerWeights {
    uint32_t hidden=0, key_heads=0, value_heads=0;
    ExpertSpan qkv, z, alpha, beta, output;
    GdnWeights recurrent;
};
GdnLayerWeights load_gdn_layer_weights(const strata::GgufModel&, uint32_t layer);
struct QsaLayerWeights {
    uint32_t hidden=0;
    QsaConfig config;
    QsaNorms norms;
    ExpertSpan query_gate, key, value, index_query, index_key, output;
};
QsaLayerWeights load_qsa_layer_weights(const strata::GgufModel&, uint32_t layer);

struct PleWeights {
    uint32_t layer=0;
    PleConfig config;
    PleConstants constants;
    ExpertSpan table,key,value;
};
// One PLE module, on a recurrent layer, with complete retained hash metadata.
// Standard IQ4_NL/F32/F16/BF16 table only; no optional transformed table packs.
PleWeights load_ple_weights(const strata::GgufModel&,uint32_t layer);

struct HcWeights {
    uint32_t hidden=0, streams=0, rank=0;
    // GGUF qwen4exp gamma is already (1+w); never add one again.
    std::vector<float> gamma;
    ExpertSpan down, up, inject;
    bool final=false;
};
// prefix is blk.N.hc_attn, blk.N.hc_ffn, or output_hc.
HcWeights load_hc_weights(const strata::GgufModel&, const std::string& prefix);

struct MoeWeights {
    uint32_t hidden=0, intermediate=0, experts=0, top_k=0;
    ExpertSpan router, gate, up, down;
    std::vector<float> shared_gate;
};
MoeWeights load_moe_weights(const strata::GgufModel&, uint32_t layer);

// The MTP draft layer of the packed `mtp.*` GGUF (tools/mtp_pack.py). Every name
// below is the checkpoint's own, which differs from the trunk's for the two
// hyper-connections and the self-attention projections, so the trunk loaders
// cannot be reused by name. Shapes are checked against the trunk's geometry;
// the two fused expert tensors keep the checkpoint's layout and get an explicit
// expert stride (see ExpertSpan::stride).
//
// The geometry is the trunk's, because the pack carries its own architecture
// name and the draft layer is defined in terms of the trunk's dimensions, not
// its own.
struct MtpLayerWeights {
    uint32_t hidden=0, streams=0, rank=0, top_k=0, intermediate=0, experts_count=0;
    // Pack norms are the raw GemmaRMSNorm weight, so this loader adds one; the
    // trunk GGUF already carries (1+w) from its converter and is not adjusted.
    std::vector<float> pre_norm_embedding, pre_norm_hidden;
    std::vector<float> q_norm, k_norm;
    ExpertSpan fc_embedding, fc_hidden;
    ExpertSpan q_proj, k_proj, v_proj, o_proj;
    ExpertSpan router, shared_gate_proj, shared_up_proj, shared_down_proj;
    std::vector<float> shared_gate;   // mlp.shared_expert_gate.weight, flattened
    HcWeights attn_hc, mlp_hc, final_hc;
    ExpertLayer experts;              // gate and up fused in one tensor, down separate
};
// `norms_are_raw` false keeps the stored 1-D weights unchanged (when a pack
// already applied the +1, as the trunk converter does).
MtpLayerWeights load_mtp_weights(const strata::GgufModel& mtp, const strata::core::ModelGeometry& trunk,
                                 bool norms_are_raw = true);
} // namespace ps5_native
