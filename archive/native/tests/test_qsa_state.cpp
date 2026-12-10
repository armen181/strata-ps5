// SPDX-License-Identifier: MIT
#include "qsa_state_cases.hpp"
#include <cstdio>
#include <cstdlib>
#ifndef STRATA_PS5_NATIVE_TARGET
#include <fstream>
#endif
namespace {
#ifndef STRATA_PS5_NATIVE_TARGET
template<class T> T read(std::ifstream& f) {
    T v{};f.read(reinterpret_cast<char*>(&v),sizeof(v));qsa_test::require(bool(f),"truncated QSA fixture");return v;
}
void floats(std::ifstream& f,std::vector<float>& v) { for (auto& x : v) x=read<float>(f); }
template<class T> void array(const char* name,const T* values,size_t n,bool comma=true) {
    std::printf("%s\"%s\":[",comma ? "," : "",name);
    for (size_t i=0;i<n;++i) std::printf("%s%.9g",i ? "," : "",double(values[i]));std::printf("]");
}
void fixture(const char* path) {
    using namespace ps5_native;std::ifstream f(path,std::ios::binary);qsa_test::require(bool(f),"cannot open QSA fixture");
    qsa_test::require(read<uint32_t>(f)==0x53515341,"invalid QSA fixture magic");QsaConfig c;
    c.heads=read<uint32_t>(f);c.kv_heads=read<uint32_t>(f);c.dimension=read<uint32_t>(f);
    c.index_heads=read<uint32_t>(f);c.index_dimension=read<uint32_t>(f);c.rotated=read<uint32_t>(f);
    c.block=read<uint32_t>(f);c.top_k=read<uint32_t>(f);c.context=read<uint32_t>(f);
    const auto nt=read<uint32_t>(f),base=read<uint32_t>(f);c.epsilon=read<float>(f);c.attention_scale=read<float>(f);c.rope_base=read<double>(f);
    qsa_test::require(c.dimension<=1024 && c.index_dimension<=1024 && nt && nt<=256,"QSA fixture allocation limits");
    auto w=qsa_test::norms(c);for (auto* v : {&w.query,&w.key,&w.index_query,&w.index_key}) floats(f,*v);
    QsaState state(c,w,64U<<20);state.reset(base);
    const uint32_t q=c.heads*c.dimension,kv=c.kv_heads*c.dimension;
    std::vector<float> full(2*q),key(kv),value(kv),iq(c.index_heads*c.index_dimension),raw(c.index_dimension);
    std::printf("{\"status\":\"ok\",\"steps\":[");
    for (uint32_t t=0;t<nt;++t) {
        for (auto* v : {&full,&key,&value,&iq,&raw}) floats(f,*v);
        const float* out=state.step(full.data(),key.data(),value.data(),iq.data(),raw.data());
        std::printf("%s{",t ? "," : "");array("output",out,q,false);
        array("selected",state.selected().data(),state.selected().size());array("scores",state.cell_scores(),t+1);
        array("pooled",state.pooled_keys(),size_t((t+1)/c.block)*c.index_dimension);
        array("key",state.keys()+size_t(t)*kv,kv);array("value",state.values()+size_t(t)*kv,kv);std::printf("}");
    }
    std::printf("]}\n");
}
#endif
}
int main(int argc,char** argv) {
    int rc=0;
    try {
#ifndef STRATA_PS5_NATIVE_TARGET
        if (argc==2) { fixture(argv[1]);return 0; }
#else
        (void)argc;(void)argv;
#endif
        const auto s=qsa_test::run();
        std::printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-qsa-state-check-v1\",\"status\":\"ok\","
            "\"cases\":%zu,\"comparisons\":%zu,\"worst_scaled_error\":%.9g,\"tolerance\":2e-5,"
            "\"cache_precision\":\"FP32\",\"execution\":\"CPU\",\"cache_allocation_test_context\":32768,"
            "\"real_geometry_sequence_tokens\":12,\"inference_available\":false,\"generated_tokens\":0}\nSTRATA_NATIVE_JSON_END\n",
            s.cases,s.comparisons,s.worst);
    } catch (const std::exception& e) {
        std::fprintf(stderr,"QSA check: %s\n",e.what());
        std::puts("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-qsa-state-check-v1\",\"status\":\"error\"}\nSTRATA_NATIVE_JSON_END");rc=1;
    }
#ifdef STRATA_PS5_NATIVE_TARGET
    _Exit(rc);
#else
    return rc;
#endif
}
