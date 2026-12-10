// SPDX-License-Identifier: MIT
#include "ps5_native/model_weights.hpp"
#include "ps5_native/expert_stream.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <cstdio>
#include <stdexcept>
int main(int argc,char** argv) {
    try {
        if (argc!=2) throw std::runtime_error("expected fixture path");
        auto model=strata::GgufModel::open(argv[1]);
        const auto w=ps5_native::load_gdn_weights(model,0);
        if (w.conv.size()!=40960 || w.dt.size()!=48 || w.a.size()!=48 || w.gamma.size()!=128)
            throw std::runtime_error("decoded weight counts differ");
        for (float v : w.conv) if (v!=.25f) throw std::runtime_error("convolution value differs");
        for (float v : w.dt) if (v!=.125f) throw std::runtime_error("dt value differs");
        for (float v : w.a) if (v!=-.5f) throw std::runtime_error("decay value differs");
        for (float v : w.gamma) if (v!=1.25f) throw std::runtime_error("norm value differs");
        const auto span=ps5_native::dense_matrix_span(model,"probe.dense");
        if (span.columns!=256 || span.rows!=3 || span.type!=0 || span.row_bytes!=1024 || span.bytes!=3072)
            throw std::runtime_error("dense span differs");
        const auto hc=ps5_native::load_hc_weights(model,"blk.0.hc_attn");
        const auto final=ps5_native::load_hc_weights(model,"output_hc");
        if (hc.gamma.size()!=64 || hc.hidden!=16 || hc.streams!=4 || hc.rank!=8 || hc.final || !final.final)
            throw std::runtime_error("HC plan differs");
        for (float v : hc.gamma) if (v!=.75f) throw std::runtime_error("GGUF HC norm was folded twice");
        const auto moe=ps5_native::load_moe_weights(model,0);
        if (moe.hidden!=16 || moe.experts!=8 || moe.top_k!=2 || moe.intermediate!=640 || moe.shared_gate.size()!=16)
            throw std::runtime_error("MoE plan differs");
        for (float v : moe.shared_gate) if (v!=-.25f) throw std::runtime_error("MoE scalar gate value differs");
        const auto gdn=ps5_native::load_gdn_layer_weights(model,0);
        if (gdn.hidden!=16 || gdn.key_heads!=16 || gdn.value_heads!=48 || gdn.qkv.rows!=10240 || gdn.output.rows!=16)
            throw std::runtime_error("full GDN plan differs");
        const auto qsa=ps5_native::load_qsa_layer_weights(model,3);
        if (qsa.hidden!=16 || qsa.config.heads!=24 || qsa.config.kv_heads!=2 || qsa.config.dimension!=256 ||
            qsa.config.rope_base!=10000 || qsa.norms.index_key.size()!=128 || qsa.query_gate.rows!=12288)
            throw std::runtime_error("QSA plan differs");
        for (float v : qsa.norms.query) if (v!=.75f) throw std::runtime_error("QSA norm value differs");
        const auto ple=ps5_native::load_ple_weights(model,0);
        if (ple.config.hidden!=16 || ple.config.heads()!=4 || ple.config.head_dimension!=4 ||
            ple.config.multipliers[0]!=UINT64_MAX-18 || ple.config.multipliers[1]!=0xfedcba9876543211ULL ||
            ple.table.rows!=44 || ple.constants.conv.size()!=256 || ple.key.rows!=64)
            throw std::runtime_error("PLE plan differs / uint64 hash constants lost precision");
        for (float v : ple.constants.key_norm) if (v!=.75f) throw std::runtime_error("PLE norm was folded twice");
        unsigned refused=0;
        try { (void)ps5_native::load_gdn_weights(model,3); } catch (const std::runtime_error&) { ++refused; }
        try { (void)ps5_native::dense_matrix_span(model,"missing"); } catch (const std::runtime_error&) { ++refused; }
        try { (void)ps5_native::load_hc_weights(model,"blk.2.hc_attn"); } catch (const std::runtime_error&) { ++refused; }
        try { (void)ps5_native::load_moe_weights(model,1); } catch (const std::runtime_error&) { ++refused; }
        try { (void)ps5_native::load_qsa_layer_weights(model,0); } catch (const std::runtime_error&) { ++refused; }
        try { (void)ps5_native::load_ple_weights(model,1); } catch (const std::runtime_error&) { ++refused; }
        if (refused!=6) throw std::runtime_error("missing/invalid weight request accepted");
        puts("{\"status\":\"ok\",\"gdn_values\":41184,\"dense_span_bytes\":3072}");return 0;
    } catch (const std::exception& e) {
        printf("{\"status\":\"error\",\"error\":%s}\n",ps5_native::json_string(e.what()).c_str());return 1;
    }
}
