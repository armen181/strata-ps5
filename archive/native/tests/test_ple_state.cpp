// SPDX-License-Identifier: MIT
#include "ple_state_cases.hpp"
#include <cstdio>
#include <cstdlib>
#ifndef STRATA_PS5_NATIVE_TARGET
#include <fstream>
namespace {
template<class T> T read(std::ifstream& f) { T v{};f.read(reinterpret_cast<char*>(&v),sizeof(v));ple_test::require(bool(f),"truncated PLE fixture");return v; }
void floats(std::ifstream& f,std::vector<float>& v) { for (auto& x : v) x=read<float>(f); }
void fixture(const char* path) {
    using namespace ps5_native;std::ifstream f(path,std::ios::binary);ple_test::require(bool(f),"cannot open PLE fixture");
    ple_test::require(read<uint32_t>(f)==0x504c4531,"invalid PLE fixture magic");PleConfig c;
    c.hidden=read<uint32_t>(f);c.streams=read<uint32_t>(f);c.head_dimension=read<uint32_t>(f);c.ngram=read<uint32_t>(f);
    c.heads_per_ngram=read<uint32_t>(f);c.kernel=read<uint32_t>(f);c.eos=read<uint32_t>(f);c.vocabulary=read<uint32_t>(f);
    c.epsilon=read<float>(f);const auto nt=read<uint32_t>(f);
    ple_test::require(c.ngram>=2 && c.ngram<=8 && c.heads_per_ngram && c.heads_per_ngram<=64 && c.heads()<=64 && nt && nt<=64,
                      "PLE fixture allocation limits");
    for (uint32_t i=0;i<c.ngram;++i) c.multipliers.push_back(read<uint64_t>(f));
    for (uint32_t i=0;i<c.heads();++i) c.offsets.push_back(read<uint32_t>(f));
    for (uint32_t i=0;i<c.heads();++i) c.vocab_sizes.push_back(read<uint32_t>(f));
    validate_ple_config(c);auto w=ple_test::constants(c);
    for (auto* v : {&w.key_norm,&w.query_norm,&w.conv_norm,&w.conv}) floats(f,*v);
    PleState state(c,w);PleHash hash(c);
    std::vector<float> x(size_t(c.hidden)*c.streams),key(x.size()),value(c.hidden);
    std::printf("{\"status\":\"ok\",\"steps\":[");
    for (uint32_t t=0;t<nt;++t) {
        const auto token=read<int32_t>(f);for (auto* v : {&x,&key,&value}) floats(f,*v);
        const auto& rows=hash.step(token);const float* out=state.step(x.data(),key.data(),value.data());
        std::printf("%s{\"rows\":[",t ? "," : "");
        for (size_t i=0;i<rows.size();++i) std::printf("%s%u",i ? "," : "",rows[i]);
        std::printf("],\"output\":[");for (size_t i=0;i<x.size();++i) std::printf("%s%.9g",i ? "," : "",double(out[i]));
        std::printf("]}");
    }
    std::printf("]}\n");
}
}
#endif
int main(int argc,char** argv) {
    int rc=0;
    try {
#ifndef STRATA_PS5_NATIVE_TARGET
        if (argc==2) { fixture(argv[1]);return 0; }
#else
        (void)argc;(void)argv;
#endif
        auto scores=ple_test::run();
        // Fixed wraparound/EOS golden rows, independent of the numerical state.
        auto c=ple_test::config();ps5_native::PleHash hash(c);
        const int32_t tokens[]={5,6,7,8,9,10};
        const uint32_t expected[6][4]={{897,1467,2917,3639},{64,1753,2276,3905},{293,1920,2371,3601},
                                     {714,1284,2988,3710},{326,1831,2842,3185},{743,1191,2710,3498}};
        for (unsigned t=0;t<6;++t) { const auto& rows=hash.step(tokens[t]);for (unsigned h=0;h<4;++h) scores.check(rows[h],expected[t][h]); }
        hash.reset();ple_test::refused([&] { hash.step(-1); });ple_test::refused([&] { hash.step(int32_t(c.vocabulary)); });
        const auto& first=hash.step(tokens[0]);for (unsigned h=0;h<4;++h) scores.check(first[h],expected[0][h]);
        ++scores.cases;
        std::printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-ple-state-check-v1\",\"status\":\"ok\","
            "\"cases\":%zu,\"comparisons\":%zu,\"worst_scaled_error\":%.9g,\"tolerance\":2e-5,"
            "\"execution\":\"CPU\",\"real_geometry_sequence_tokens\":29,"
            "\"inference_available\":false,\"generated_tokens\":0}\nSTRATA_NATIVE_JSON_END\n",scores.cases,scores.comparisons,scores.worst);
    } catch (const std::exception& e) {
        std::fprintf(stderr,"PLE check: %s\n",e.what());
        std::puts("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-ple-state-check-v1\",\"status\":\"error\"}\nSTRATA_NATIVE_JSON_END");rc=1;
    }
#ifdef STRATA_PS5_NATIVE_TARGET
    _Exit(rc);
#else
    return rc;
#endif
}
