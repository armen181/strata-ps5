// SPDX-License-Identifier: MIT
#include "ps5_native/model_weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace {
std::vector<float> values(const strata::GgufModel& model,const std::string& name,const std::vector<uint64_t>& shape,
                          bool allow_flatten=false) {
    size_t shard=0;const auto* tensor=model.find(name,&shard);
    uint64_t count=1;
    for (auto n : shape) {
        if (!n || n>(1U<<20) || count>(1U<<20)/n) throw std::runtime_error("GDN constant size limit: "+name);
        count*=n;
    }
    if (!tensor || (tensor->shape!=shape && !(allow_flatten && tensor->shape==std::vector<uint64_t>{count})) ||
        !model.in_bounds(*tensor,shard))
        throw std::runtime_error("constant shape or payload mismatch: "+name);
    if (tensor->type!=0 && tensor->type!=1 && tensor->type!=30)
        throw std::runtime_error("GDN constant storage type or size unsupported: "+name);
    std::vector<uint8_t> bytes(size_t(count)*(tensor->type==0 ? 4 : 2));
#ifdef STRATA_PS5_NATIVE_TARGET
    model.shard(shard).read_tensor_bytes(*tensor,0,bytes.data(),bytes.size());
#else
    std::memcpy(bytes.data(),model.shard(shard).tensor_data(*tensor),bytes.size());
#endif
    std::vector<float> output;output.reserve(size_t(count));
    for (size_t i=0;i<count;++i) {
        float value;
        if (tensor->type==0) std::memcpy(&value,bytes.data()+4*i,4);
        else {
            uint16_t bits;std::memcpy(&bits,bytes.data()+2*i,2);
            if (tensor->type==30) {
                uint32_t wide=uint32_t(bits)<<16;std::memcpy(&value,&wide,4);
            } else {
                unsigned exponent=(bits>>10)&31;
                if (exponent==31) throw std::runtime_error("nonfinite GDN half constant: "+name);
                value=exponent ? std::ldexp(1.f+(bits&1023)/1024.f,int(exponent)-15) : std::ldexp(float(bits&1023),-24);
                if (bits&0x8000) value=-value;
            }
        }
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite GDN constant: "+name);
        output.push_back(value);
    }
    return output;
}
strata::core::ModelGeometry geometry(const strata::GgufModel& model) {
    strata::core::ModelGeometry g;
    const auto error=strata::read_geometry(model.meta(),g);
    if (!error.empty()) throw std::runtime_error("native weights: "+error);
    if (g.family!=strata::core::ModelGeometry{}.family || g.n_layers<=0 || g.n_layers>512 || g.n_embd<=0 || g.n_embd>32768 ||
        g.hc<2 || g.hc>16 || g.hc_lr<=0 || g.hc_lr>4096 || g.hc_dim()>262144 ||
        g.n_expert<=0 || g.n_expert>4096 || g.n_expert_used<=0 || g.n_expert_used>64 ||
        g.n_expert_used>g.n_expert || g.n_ff<=0 || g.n_ff>32768)
        throw std::runtime_error("native weights exceed qwen4exp geometry limits");
    return g;
}
ExpertSpan matrix(const strata::GgufModel& model,const std::string& name,uint64_t cols,uint64_t rows) {
    auto span=dense_matrix_span(model,name);
    if (span.columns!=cols || span.rows!=rows) throw std::runtime_error("native matrix shape mismatch: "+name);
    return span;
}
}
GdnWeights load_gdn_weights(const strata::GgufModel& model,uint32_t layer) {
    strata::core::ModelGeometry geometry;
    const auto error=strata::read_geometry(model.meta(),geometry);
    if (!error.empty()) throw std::runtime_error("GDN weights: "+error);
    if (geometry.ssm_state_size!=128 || geometry.ssm_d_conv!=4 || geometry.ssm_k_heads>64 || geometry.ssm_v_heads>64)
        throw std::runtime_error("GDN weights exceed the native executor geometry");
    if (layer>=geometry.n_layers || strata::core::is_qsa_layer(geometry,layer))
        throw std::runtime_error("GDN weights requested for an invalid or QSA layer");
    const auto prefix="blk."+std::to_string(layer)+".";
    GdnWeights w;
    w.conv=values(model,prefix+"ssm_conv1d.weight",{uint64_t(geometry.ssm_d_conv),uint64_t(geometry.ssm_conv_channels)});
    w.dt=values(model,prefix+"ssm_dt.bias",{uint64_t(geometry.ssm_v_heads)});
    w.a=values(model,prefix+"ssm_a",{uint64_t(geometry.ssm_v_heads)});
    w.gamma=values(model,prefix+"ssm_norm.weight",{uint64_t(geometry.ssm_state_size)});
    for (float a : w.a) if (a>0) throw std::runtime_error("positive GDN decay coefficient; transform must be established from the pack");
    return w;
}
HcWeights load_hc_weights(const strata::GgufModel& model,const std::string& prefix) {
    const auto g=geometry(model);
    bool valid=prefix=="output_hc";
    for (int64_t l=0;!valid && l<g.n_layers;++l) {
        const auto p="blk."+std::to_string(l)+".";
        valid=prefix==p+"hc_attn" || prefix==p+"hc_ffn";
    }
    if (!valid) throw std::runtime_error("invalid hyper-connection prefix: "+prefix);
    HcWeights w;w.hidden=uint32_t(g.n_embd);w.streams=uint32_t(g.hc);w.rank=uint32_t(g.hc_lr);
    w.final=prefix=="output_hc";
    w.gamma=values(model,prefix+"_norm.weight",{uint64_t(g.n_embd),uint64_t(g.hc)},true);
    w.down=matrix(model,prefix+"_down.weight",g.hc_dim(),g.hc_lr);
    w.up=matrix(model,prefix+"_up.weight",g.hc_lr,g.hc_dim());
    if (!w.final) w.inject=matrix(model,prefix+"_inject.weight",g.hc_dim(),g.hc);
    return w;
}
GdnLayerWeights load_gdn_layer_weights(const strata::GgufModel& model,uint32_t layer) {
    const auto g=geometry(model);
    GdnLayerWeights w;w.hidden=uint32_t(g.n_embd);w.key_heads=uint32_t(g.ssm_k_heads);w.value_heads=uint32_t(g.ssm_v_heads);
    w.recurrent=load_gdn_weights(model,layer);
    const auto p="blk."+std::to_string(layer)+".";
    w.qkv=matrix(model,p+"attn_qkv.weight",g.n_embd,g.ssm_conv_channels);
    w.z=matrix(model,p+"attn_gate.weight",g.n_embd,g.ssm_value_dim);
    w.alpha=matrix(model,p+"ssm_alpha.weight",g.n_embd,g.ssm_v_heads);
    w.beta=matrix(model,p+"ssm_beta.weight",g.n_embd,g.ssm_v_heads);
    w.output=matrix(model,p+"ssm_out.weight",g.ssm_value_dim,g.n_embd);
    return w;
}
MoeWeights load_moe_weights(const strata::GgufModel& model,uint32_t layer) {    const auto g=geometry(model);
    if (layer>=g.n_layers) throw std::runtime_error("invalid MoE layer");
    const auto p="blk."+std::to_string(layer)+".";
    MoeWeights w;w.hidden=uint32_t(g.n_embd);w.intermediate=uint32_t(g.n_ff);
    w.experts=uint32_t(g.n_expert);w.top_k=uint32_t(g.n_expert_used);
    w.router=matrix(model,p+"ffn_gate_inp.weight",g.n_embd,g.n_expert);
    w.gate=matrix(model,p+"ffn_gate_shexp.weight",g.n_embd,g.n_ff_shexp);
    w.up=matrix(model,p+"ffn_up_shexp.weight",g.n_embd,g.n_ff_shexp);
    w.down=matrix(model,p+"ffn_down_shexp.weight",g.n_ff_shexp,g.n_embd);
    w.shared_gate=values(model,p+"ffn_gate_inp_shexp.weight",{uint64_t(g.n_embd)});
    return w;
}
QsaLayerWeights load_qsa_layer_weights(const strata::GgufModel& model,uint32_t layer) {
    const auto g=geometry(model);
    if (layer>=g.n_layers || !strata::core::is_qsa_layer(g,layer)) throw std::runtime_error("QSA weights require a full-attention layer");
    if (g.n_head<=0 || g.n_head>128 || g.n_head_kv<=0 || g.n_head_kv>64 || g.head_dim<=0 || g.head_dim>1024 ||
        g.idx_q_heads<=0 || g.idx_q_heads>32 || g.idx_key_dim<=0 || g.idx_key_dim>1024 ||
        g.n_rot<=0 || g.n_rot%2 || g.n_rot>g.head_dim || g.n_rot>g.idx_key_dim || g.idx_block<2 || g.idx_block>64 ||
        g.idx_top_k<=0 || g.idx_top_k>32768) throw std::runtime_error("native QSA geometry limits exceeded");
    auto number=[&](const char* key,double fallback) {
        const auto* value=model.meta().get(key);
        if (!value) return fallback;
        if (!value->is_num() || !std::isfinite(value->num())) throw std::runtime_error(std::string("invalid QSA numeric metadata: ")+key);
        return value->num();
    };
    const auto* scaling=model.meta().get("qwen4exp.rope.scaling.type");
    if ((scaling && (scaling->type!=strata::MetaType::STRING || scaling->s!="none")) ||
        number("qwen4exp.rope.scaling.factor",1)!=1 || number("qwen4exp.rope.freq_scale",1)!=1)
        throw std::runtime_error("native QSA supports unscaled text RoPE only");
    QsaLayerWeights w;w.hidden=uint32_t(g.n_embd);auto& c=w.config;
    c.heads=uint32_t(g.n_head);c.kv_heads=uint32_t(g.n_head_kv);c.dimension=uint32_t(g.head_dim);
    c.index_heads=uint32_t(g.idx_q_heads);c.index_dimension=uint32_t(g.idx_key_dim);c.rotated=uint32_t(g.n_rot);
    c.block=uint32_t(g.idx_block);c.top_k=uint32_t(g.idx_top_k);c.epsilon=float(g.rms_eps);
    c.rope_base=number("qwen4exp.rope.freq_base",1e7);
    const double scale=number("qwen4exp.attention.scale",0);
    if (c.rope_base<=1 || scale<0 || scale>1e6) throw std::runtime_error("invalid QSA RoPE base or attention scale");
    c.attention_scale=float(scale);
    const auto p="blk."+std::to_string(layer)+".";
    w.norms.query=values(model,p+"attn_q_norm.weight",{uint64_t(g.head_dim)});
    w.norms.key=values(model,p+"attn_k_norm.weight",{uint64_t(g.head_dim)});
    w.norms.index_query=values(model,p+"indexer.q_norm.weight",{uint64_t(g.idx_key_dim)});
    w.norms.index_key=values(model,p+"indexer.k_norm.weight",{uint64_t(g.idx_key_dim)});
    w.query_gate=matrix(model,p+"attn_q.weight",g.n_embd,2*g.n_head*g.head_dim);
    w.key=matrix(model,p+"attn_k.weight",g.n_embd,g.n_head_kv*g.head_dim);
    w.value=matrix(model,p+"attn_v.weight",g.n_embd,g.n_head_kv*g.head_dim);
    w.index_query=matrix(model,p+"indexer.q_proj.weight",g.n_embd,g.idx_q_heads*g.idx_key_dim);
    w.index_key=matrix(model,p+"indexer.k_proj.weight",g.n_embd,g.idx_key_dim);
    w.output=matrix(model,p+"attn_output.weight",g.n_head*g.head_dim,g.n_embd);
    return w;
}
PleWeights load_ple_weights(const strata::GgufModel& model,uint32_t layer) {
    const auto g=geometry(model);
    if (layer>=g.n_layers || strata::core::is_qsa_layer(g,layer)) throw std::runtime_error("PLE requires a recurrent layer");
    auto integer=[](const strata::MetaValue* v,const std::string& name) -> uint64_t {
        if (!v || !v->is_num() || v->type==strata::MetaType::F32 || v->type==strata::MetaType::F64 || v->type==strata::MetaType::BOOL)
            throw std::runtime_error("missing/noninteger PLE metadata: "+name);
        return v->u;
    };
    auto scalar=[&](const std::string& key) -> uint32_t {
        const auto n=integer(model.meta().get(key),key);
        if (n>UINT32_MAX) throw std::runtime_error("PLE metadata exceeds uint32: "+key);
        return uint32_t(n);
    };
    auto array=[&](const std::string& key,uint32_t count) {
        const auto* a=model.meta().get(key);
        if (!a || a->type!=strata::MetaType::ARRAY || a->count!=count || a->items.size()!=count)
            throw std::runtime_error("missing/incomplete PLE metadata array: "+key);
        std::vector<uint64_t> out;out.reserve(count);
        for (const auto& v : a->items) out.push_back(integer(&v,key));
        return out;
    };
    if (array("qwen4exp.ple.layers",1)[0]!=layer) throw std::runtime_error("requested layer is not the PLE module");
    PleWeights w;w.layer=layer;auto& c=w.config;c.hidden=uint32_t(g.n_embd);c.streams=uint32_t(g.hc);
    c.vocabulary=uint32_t(g.n_vocab);c.epsilon=float(g.rms_eps);
    c.ngram=scalar("qwen4exp.ple.ngram_size");c.heads_per_ngram=scalar("qwen4exp.ple.heads_per_ngram");
    c.kernel=scalar("qwen4exp.ple.conv_kernel");c.eos=scalar("qwen4exp.ple.eos_token_id");
    c.head_dimension=scalar("qwen4exp.embedding_length_per_layer_input");
    if (c.ngram<2 || c.ngram>8 || !c.heads_per_ngram || c.heads_per_ngram>64 || c.heads()>64)
        throw std::runtime_error("unsupported PLE hash geometry");
    c.multipliers=array("qwen4exp.ple.layer_multipliers",c.ngram);
    const auto offsets=array("qwen4exp.ple.head_offsets",c.heads()),sizes=array("qwen4exp.ple.head_vocab_sizes",c.heads());
    for (uint32_t h=0;h<c.heads();++h) {
        if (offsets[h]>INT32_MAX || !sizes[h] || sizes[h]>INT32_MAX || offsets[h]+sizes[h]>INT32_MAX)
            throw std::runtime_error("invalid PLE metadata row range");
        c.offsets.push_back(uint32_t(offsets[h]));c.vocab_sizes.push_back(uint32_t(sizes[h]));
    }
    validate_ple_config(c);
    w.table=dense_matrix_span(model,"per_layer_token_embd.weight");
    if (w.table.columns!=c.head_dimension || (w.table.type!=20 && w.table.type!=0 && w.table.type!=1 && w.table.type!=30))
        throw std::runtime_error("unsupported PLE embedding table shape/type");
    for (uint32_t h=0;h<c.heads();++h) if (uint64_t(c.offsets[h])+c.vocab_sizes[h]>w.table.rows)
        throw std::runtime_error("PLE embedding table has too few rows");
    const auto prefix="blk."+std::to_string(layer)+".";
    const std::vector<uint64_t> shape{uint64_t(c.hidden),uint64_t(c.streams)};
    w.constants.key_norm=values(model,prefix+"ple_norm_key.weight",shape,true);
    w.constants.query_norm=values(model,prefix+"ple_norm_query.weight",shape,true);
    w.constants.conv_norm=values(model,prefix+"ple_norm_conv.weight",shape,true);
    w.constants.conv=values(model,prefix+"ple_conv1d.weight",{c.kernel,uint64_t(c.hidden)*c.streams});
    w.key=matrix(model,prefix+"ple_key.weight",c.hidden,uint64_t(c.hidden)*c.streams);
    w.value=matrix(model,prefix+"ple_value.weight",c.hidden,c.hidden);
    return w;
}
MtpLayerWeights load_mtp_weights(const strata::GgufModel& model,const strata::core::ModelGeometry& g,
                                 bool norms_are_raw) {
    // The pack is not a qwen4exp model (its own architecture name), so the
    // trunk geometry is supplied. Every shape is still checked against it.
    if (g.n_embd<=0 || g.n_embd>32768 || g.hc<2 || g.hc>16 || g.hc_lr<=0 || g.hc_lr>4096 ||
        g.n_head<=0 || g.n_head>128 || g.n_head_kv<=0 || g.n_head_kv>64 ||
        g.head_dim<=0 || g.head_dim>1024 || g.n_ff<=0 || g.n_ff>32768 ||
        g.n_expert<=0 || g.n_expert>4096 || g.n_expert_used<=0 || g.n_expert_used>64)
        throw std::runtime_error("MTP draft layer exceeds the native geometry limits");
    // 1-D constants, read with the same type checks as the trunk's, optionally
    // adding the GemmaRMSNorm +1 the pack leaves to the reader.
    auto flat=[&](const char* name,uint64_t count) {
        auto v=values(model,name,{count});
        if (norms_are_raw) for (float& x : v) x=x+1.0f;
        for (float x : v) if (!std::isfinite(x)) throw std::runtime_error(std::string("nonfinite MTP constant: ")+name);
        return v;
    };
    auto mtx=[&](const char* name,uint64_t cols,uint64_t rows) {
        auto span=dense_matrix_span(model,name);
        if (span.columns!=cols || span.rows!=rows)
            throw std::runtime_error(std::string("MTP matrix shape mismatch: ")+name);
        return span;
    };
    // Three-dimensional expert tensors: GGUF shape {columns, rows, experts}, dim 0
    // varies fastest. The shared span reader only accepts 2-D matrices, so the
    // same checks are applied here and the expert count is verified explicitly.
    auto expert_tensor=[&](const char* name,uint64_t cols,uint64_t rows,uint64_t experts) {
        size_t shard=0;const auto* t=model.find(name,&shard);
        if (!t || t->shape.size()!=3 || t->shape[0]!=cols || t->shape[1]!=rows || t->shape[2]!=experts ||
            !model.in_bounds(*t,shard))
            throw std::runtime_error(std::string("MTP expert tensor shape mismatch: ")+name);
        int elements=0,block=0;
        if (!strata::block_geometry(t->type,elements,block) || cols%uint64_t(elements))
            throw std::runtime_error(std::string("MTP expert tensor block geometry unsupported: ")+name);
        const uint64_t row_bytes=cols/uint64_t(elements)*uint64_t(block);
        ExpertSpan span;
        span.shard=shard;span.offset=model.shard(shard).data_start()+t->offset;
        span.bytes=size_t(row_bytes*rows);span.type=t->type;
        span.columns=uint32_t(cols);span.rows=uint32_t(rows);span.row_bytes=uint32_t(row_bytes);
        return span;
    };
    const uint64_t H=uint64_t(g.n_embd),HC=uint64_t(g.hc),LR=uint64_t(g.hc_lr),FF=uint64_t(g.n_ff);
    MtpLayerWeights w;
    w.hidden=uint32_t(H);w.streams=uint32_t(HC);w.rank=uint32_t(LR);
    w.top_k=uint32_t(g.n_expert_used);w.intermediate=uint32_t(FF);w.experts_count=uint32_t(g.n_expert);
    w.pre_norm_embedding=flat("mtp.pre_fc_norm_embedding.weight",H);
    w.pre_norm_hidden=flat("mtp.pre_fc_norm_hidden.weight",HC*H);
    w.q_norm=flat("mtp.layers.0.self_attn.q_norm.weight",uint64_t(g.head_dim));
    w.k_norm=flat("mtp.layers.0.self_attn.k_norm.weight",uint64_t(g.head_dim));
    w.fc_embedding=mtx("mtp.fc_embedding.weight",H,H);
    w.fc_hidden=mtx("mtp.fc_hidden.weight",H,H);
    const uint64_t q_rows=2*uint64_t(g.n_head)*uint64_t(g.head_dim);
    const uint64_t kv_rows=uint64_t(g.n_head_kv)*uint64_t(g.head_dim);
    w.q_proj=mtx("mtp.layers.0.self_attn.q_proj.weight",H,q_rows);
    w.k_proj=mtx("mtp.layers.0.self_attn.k_proj.weight",H,kv_rows);
    w.v_proj=mtx("mtp.layers.0.self_attn.v_proj.weight",H,kv_rows);
    w.o_proj=mtx("mtp.layers.0.self_attn.o_proj.weight",uint64_t(g.n_head)*uint64_t(g.head_dim),H);
    w.router=mtx("mtp.layers.0.mlp.gate.weight",H,uint64_t(g.n_expert));
    w.shared_gate_proj=mtx("mtp.layers.0.mlp.shared_expert.gate_proj.weight",H,FF);
    w.shared_up_proj=mtx("mtp.layers.0.mlp.shared_expert.up_proj.weight",H,FF);
    w.shared_down_proj=mtx("mtp.layers.0.mlp.shared_expert.down_proj.weight",FF,H);
    // [1][hidden] in the checkpoint: read as its flattened row. This is a linear
    // projection weight, not a normalization, so it must not get the +1.
    w.shared_gate=values(model,"mtp.layers.0.mlp.shared_expert_gate.weight",{H},true);
    // Hyper-connections: the pack stores the checkpoint's own names, and its
    // 1-D hc_norm is the raw weight like every other norm here.
    auto hc=[&](const char* prefix,bool final) {
        HcWeights h;h.hidden=uint32_t(H);h.streams=uint32_t(HC);h.rank=uint32_t(LR);h.final=final;
        h.gamma=flat((std::string(prefix)+"hc_norm.weight").c_str(),HC*H);
        h.down=mtx((std::string(prefix)+"input_mix_weight_down.weight").c_str(),HC*H,LR);
        h.up=mtx((std::string(prefix)+"input_mix_weight_up.weight").c_str(),LR,HC*H);
        if (!final) h.inject=mtx((std::string(prefix)+"block_inject_weight.weight").c_str(),HC*H,HC);
        return h;
    };
    w.attn_hc=hc("mtp.layers.0.attn_hyper_connection.",false);
    w.mlp_hc=hc("mtp.layers.0.mlp_hyper_connection.",false);
    w.final_hc=hc("mtp.hyper_connection_mixer.",true);
    // Routed experts keep the checkpoint's fused layout: gate_up_proj holds
    // 2*ff rows per expert (gate rows first, then up), so gate and up are two
    // spans into one tensor and their expert stride is the whole pair. down_proj
    // is a normal per-expert tensor.
    {
        // gate_up_proj is [hidden][2*ff][experts]: for one expert, the gate rows
        // come first and the up rows follow. Both are read from the same tensor
        // and their expert stride is the whole pair, which is what makes the
        // streamed reader's per-expert read land on the right bytes.
        const ExpertSpan gate_up=expert_tensor("mtp.layers.0.mlp.experts.gate_up_proj",H,2*FF,uint64_t(g.n_expert));
        const ExpertSpan down=expert_tensor("mtp.layers.0.mlp.experts.down_proj",FF,H,uint64_t(g.n_expert));
        const uint64_t pair_stride=uint64_t(gate_up.row_bytes)*2*FF;
        const uint64_t half_bytes=uint64_t(gate_up.row_bytes)*FF;
        w.experts.experts=uint32_t(g.n_expert);
        w.experts.roles[0]={gate_up.shard,gate_up.offset,half_bytes,gate_up.type,
                            gate_up.columns,uint32_t(FF),gate_up.row_bytes};
        w.experts.roles[0].stride=pair_stride;
        w.experts.roles[1]={gate_up.shard,gate_up.offset+half_bytes,half_bytes,gate_up.type,
                            gate_up.columns,uint32_t(FF),gate_up.row_bytes};
        w.experts.roles[1].stride=pair_stride;
        w.experts.roles[2]={down.shard,down.offset,down.bytes,down.type,
                            down.columns,down.rows,down.row_bytes};
        // The stride must reach the last expert inside the tensor it indexes.
        const uint64_t fused_bytes=pair_stride*uint64_t(g.n_expert);
        if (gate_up.bytes*uint64_t(g.n_expert)<fused_bytes)
            throw std::runtime_error("MTP fused expert tensor is truncated");
    }
    return w;
}
} // namespace ps5_native
