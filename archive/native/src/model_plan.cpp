// SPDX-License-Identifier: MIT
// Build real dense/expert/HC/GDN/QSA/MoE/PLE plans and load small constants.
// No GPU operations, whole-weight mapping, tensor writes or text generation.
#include "ps5_native/expert_stream.hpp"
#include "ps5_native/model_weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#ifndef STRATA_NATIVE_MODEL_PATH
#define STRATA_NATIVE_MODEL_PATH ""
#endif
using namespace ps5_native;
int main(int argc,char** argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    int rc=0;
    std::string report;
    try {
        if (argc>2) throw std::runtime_error("usage: model-plan model.gguf");
        const std::string path=argc==2 ? argv[1] : STRATA_NATIVE_MODEL_PATH;
        if (path.empty() || path.size()<5 || path.substr(path.size()-5)!=".gguf")
            throw std::runtime_error("a complete GGUF model path is required");
#ifdef STRATA_PS5_NATIVE_TARGET
        auto model=strata::GgufModel::open(path,16U<<20);
#else
        auto model=strata::GgufModel::open(path);
#endif
        const auto error=strata::check_engine_architecture(model.meta());
        if (!error.empty()) throw std::runtime_error(error);
        strata::core::ModelGeometry g;
        const auto geometry_error=strata::read_geometry(model.meta(),g);
        if (!geometry_error.empty()) throw std::runtime_error(geometry_error);
        const auto experts=expert_layers(model);
        uint64_t dense_bytes=0,dense_count=0,constants=0,fingerprint=fnv_basis;
        uint32_t gdn_layers=0,qsa_layers=0,hc_mixers=0,moe_plans=0;
        uint64_t hc_constants=0,shared_constants=0,graph_fingerprint=fnv_basis;
        uint64_t qsa_constants=0,qsa_fingerprint=fnv_basis;QsaConfig qsa_config;
        uint64_t ple_constants=0,ple_fingerprint=fnv_basis,ple_sample_fingerprint=fnv_basis;
        float min_a=0,max_a=-INFINITY,min_gamma=INFINITY,max_gamma=-INFINITY;
        auto hc=[&](const std::string& prefix) {
            const auto w=load_hc_weights(model,prefix);++hc_mixers;hc_constants+=w.gamma.size();
            graph_fingerprint=fnv1a64(w.gamma.data(),w.gamma.size()*sizeof(float),graph_fingerprint);
            for (float v : w.gamma) { min_gamma=std::min(min_gamma,v);max_gamma=std::max(max_gamma,v); }
        };
        auto matrix=[&](const std::string& name,uint64_t cols,uint64_t rows) {
            auto span=dense_matrix_span(model,name);
            if (span.columns!=cols || span.rows!=rows) throw std::runtime_error("dense projection shape mismatch: "+name);
            switch (span.type) {
                case 0:case 1:case 8:case 12:case 13:case 14:case 16:case 17:case 18:case 20:case 21:case 22:case 23:case 29:case 30:case 42:break;
                default:throw std::runtime_error("dense projection type unavailable: "+name);
            }
            dense_bytes+=span.bytes;++dense_count;
        };
        for (int64_t l=0;l<g.n_layers;++l) {
            const auto p="blk."+std::to_string(l)+".";
            for (const char* family : {"hc_attn","hc_ffn"}) {
                hc(p+family);
                matrix(p+family+"_down.weight",g.hc_dim(),g.hc_lr);
                matrix(p+family+"_up.weight",g.hc_lr,g.hc_dim());
                matrix(p+family+"_inject.weight",g.hc_dim(),g.hc);
            }
            matrix(p+"ffn_gate_inp.weight",g.n_embd,g.n_expert);
            matrix(p+"ffn_gate_shexp.weight",g.n_embd,g.n_ff);
            matrix(p+"ffn_up_shexp.weight",g.n_embd,g.n_ff);
            matrix(p+"ffn_down_shexp.weight",g.n_ff,g.n_embd);
            const auto moe=load_moe_weights(model,uint32_t(l));++moe_plans;shared_constants+=moe.shared_gate.size();
            graph_fingerprint=fnv1a64(moe.shared_gate.data(),moe.shared_gate.size()*sizeof(float),graph_fingerprint);
            if (!strata::core::is_qsa_layer(g,l)) {
                ++gdn_layers;
                matrix(p+"attn_qkv.weight",g.n_embd,g.ssm_conv_channels);
                matrix(p+"attn_gate.weight",g.n_embd,g.ssm_value_dim);
                matrix(p+"ssm_out.weight",g.ssm_value_dim,g.n_embd);
                matrix(p+"ssm_alpha.weight",g.n_embd,g.ssm_v_heads);
                matrix(p+"ssm_beta.weight",g.n_embd,g.ssm_v_heads);
                const auto full=load_gdn_layer_weights(model,uint32_t(l));
                const auto& w=full.recurrent;
                for (const auto* v : {&w.conv,&w.dt,&w.a,&w.gamma}) {
                    constants+=v->size();fingerprint=fnv1a64(v->data(),v->size()*sizeof(float),fingerprint);
                }
                for (float a : w.a) { min_a=std::min(min_a,a);max_a=std::max(max_a,a); }
            } else {
                ++qsa_layers;
                matrix(p+"attn_q.weight",g.n_embd,2*g.n_head*g.head_dim);
                matrix(p+"attn_k.weight",g.n_embd,g.n_head_kv*g.head_dim);
                matrix(p+"attn_v.weight",g.n_embd,g.n_head_kv*g.head_dim);
                matrix(p+"attn_output.weight",g.n_head*g.head_dim,g.n_embd);
                matrix(p+"indexer.q_proj.weight",g.n_embd,g.idx_q_heads*g.idx_key_dim);
                matrix(p+"indexer.k_proj.weight",g.n_embd,g.idx_key_dim);
                const auto w=load_qsa_layer_weights(model,uint32_t(l));qsa_config=w.config;
                for (const auto* v : {&w.norms.query,&w.norms.key,&w.norms.index_query,&w.norms.index_key}) {
                    qsa_constants+=v->size();qsa_fingerprint=fnv1a64(v->data(),v->size()*sizeof(float),qsa_fingerprint);
                }
            }
        }
        matrix("token_embd.weight",g.n_embd,g.n_vocab);
        matrix("output.weight",g.n_embd,g.n_vocab);
        matrix("output_hc_down.weight",g.hc_dim(),g.hc_lr);
        matrix("output_hc_up.weight",g.hc_lr,g.hc_dim());
        hc("output_hc");
        const auto* ple_layers=model.meta().get("qwen4exp.ple.layers");
        if (!ple_layers || ple_layers->type!=strata::MetaType::ARRAY || ple_layers->count!=1 ||
            ple_layers->items.size()!=1 || ple_layers->items[0].u>=uint64_t(g.n_layers))
            throw std::runtime_error("model planner requires one complete PLE layer declaration");
        const auto ple=load_ple_weights(model,uint32_t(ple_layers->items[0].u));
        const auto& pc=ple.config;
        matrix("blk."+std::to_string(ple.layer)+".ple_key.weight",g.n_embd,g.hc_dim());
        matrix("blk."+std::to_string(ple.layer)+".ple_value.weight",g.n_embd,g.n_embd);
        for (const auto* v : {&ple.constants.key_norm,&ple.constants.query_norm,&ple.constants.conv_norm,&ple.constants.conv}) {
            ple_constants+=v->size();ple_fingerprint=fnv1a64(v->data(),v->size()*sizeof(float),ple_fingerprint);
        }
        const std::shared_ptr<ReadSource> table_source=open_read_only_file(model.shard(ple.table.shard).path());
        PleTable table(ple.table,table_source,pc.heads()*4);PleHash ple_hash(pc);std::vector<uint32_t> sample_rows;
        for (uint32_t token : {1u,2u,pc.eos,3u}) {
            const auto& rows=ple_hash.step(int32_t(std::min(token,pc.vocabulary-1)));
            sample_rows.insert(sample_rows.end(),rows.begin(),rows.end());
        }
        const float* gathered=table.gather(sample_rows.data(),uint32_t(sample_rows.size()));
        ple_sample_fingerprint=fnv1a64(gathered,sample_rows.size()*pc.head_dimension*sizeof(float));
        std::string transform_keys="[";bool first_key=true;
        for (const auto& kv : model.meta().metadata()) {
            const auto& k=kv.first;
            if (k.find("rotation")!=std::string::npos || k.find("hadamard")!=std::string::npos ||
                k.find("gsq")!=std::string::npos || k.find("rco")!=std::string::npos || k.find("scale")!=std::string::npos) {
                if (!first_key) transform_keys+=",";
                first_key=false;transform_keys+=json_string(k);
            }
        }
        transform_keys+="]";
        char text[4096];
        const int written=std::snprintf(text,sizeof(text),"{\"schema\":\"strata-native-model-plan-v4\",\"status\":\"ok\","
            "\"architecture\":\"qwen4exp\",\"dense_matrices\":%llu,\"dense_matrix_bytes\":%llu,"
            "\"expert_layers\":%zu,\"gdn_layers\":%u,\"qsa_layers\":%u,\"gdn_constants_loaded\":%llu,"
            "\"gdn_constants_fnv1a64\":\"%016llx\",\"decay_min\":%.9g,\"decay_max\":%.9g,"
            "\"hc_mixers\":%u,\"moe_plans\":%u,\"hc_gamma_values\":%llu,\"shared_gate_values\":%llu,"
            "\"hc_and_shared_fnv1a64\":\"%016llx\",\"hc_gamma_min\":%.9g,\"hc_gamma_max\":%.9g,"
            "\"possible_transform_metadata_keys\":%s,"
            "\"qsa_norm_values\":%llu,\"qsa_norm_fnv1a64\":\"%016llx\",\"qsa_rope_base\":%.9g,"
            "\"qsa_attention_scale\":%.9g,\"qsa_heads\":%u,\"qsa_kv_heads\":%u,\"qsa_head_dim\":%u,"
            "\"qsa_index_heads\":%u,\"qsa_index_dim\":%u,\"qsa_rotated\":%u,\"qsa_block\":%u,\"qsa_top_k\":%u,"
            "\"ple_layers\":1,\"ple_layer\":%u,\"ple_heads\":%u,\"ple_head_dim\":%u,\"ple_ngram\":%u,\"ple_kernel\":%u,"
            "\"ple_eos\":%u,\"ple_table_type\":%u,\"ple_table_rows\":%u,\"ple_table_bytes\":%llu,"
            "\"ple_constant_values\":%llu,\"ple_constants_fnv1a64\":\"%016llx\","
            "\"ple_sample_rows\":%zu,\"ple_sample_fnv1a64\":\"%016llx\","
            "\"ps5_gpu_tested\":false,\"inference_available\":false,\"generated_tokens\":0}",
            (unsigned long long)dense_count,(unsigned long long)dense_bytes,experts.size(),gdn_layers,qsa_layers,
            (unsigned long long)constants,(unsigned long long)fingerprint,double(min_a),double(max_a),hc_mixers,moe_plans,
            (unsigned long long)hc_constants,(unsigned long long)shared_constants,(unsigned long long)graph_fingerprint,
            double(min_gamma),double(max_gamma),transform_keys.c_str(),(unsigned long long)qsa_constants,
            (unsigned long long)qsa_fingerprint,qsa_config.rope_base,double(qsa_config.attention_scale),qsa_config.heads,
            qsa_config.kv_heads,qsa_config.dimension,qsa_config.index_heads,qsa_config.index_dimension,
            qsa_config.rotated,qsa_config.block,qsa_config.top_k,ple.layer,pc.heads(),pc.head_dimension,pc.ngram,pc.kernel,
            pc.eos,ple.table.type,ple.table.rows,(unsigned long long)ple.table.bytes,(unsigned long long)ple_constants,
            (unsigned long long)ple_fingerprint,sample_rows.size(),(unsigned long long)ple_sample_fingerprint);
        if (written<0 || size_t(written)>=sizeof(text)) throw std::runtime_error("model-plan report exceeds fixed buffer");
        report=text;
    } catch (const std::exception& e) {
        report="{\"schema\":\"strata-native-model-plan-v1\",\"status\":\"error\",\"error\":"+json_string(e.what())+",\"inference_available\":false}";rc=1;
    }
    puts("STRATA_NATIVE_JSON_BEGIN");puts(report.c_str());puts("STRATA_NATIVE_JSON_END");fflush(stdout);
#ifdef STRATA_PS5_NATIVE_TARGET
    _Exit(rc);
#else
    return rc;
#endif
}
