// SPDX-License-Identifier: MIT
// Independent scalar FP64 sequence oracle, including carried history and state.
#pragma once
#include "ps5_native/gdn_compute.hpp"
namespace {
void gdn_cases(VulkanCompute& gpu, Scores& scores) {
    constexpr unsigned s=128;
    for (unsigned hk : {2u,16u}) for (unsigned nt : {1u,4u}) {
        const unsigned hv=3*hk,c=(2*hk+hv)*s,vn=hv*s;
        GdnWeights w;w.conv.resize(c*4);w.dt.resize(hv);w.a.resize(hv);w.gamma.resize(s);
        for (auto& v : w.conv) v=random_float()/4;
        for (unsigned h=0;h<hv;++h) {
            w.dt[h]=random_float();
            w.a[h]=h%3==0 ? -157.984985f : h%3==1 ? -.000804733019f : -.1f-std::fabs(random_float());
        }
        for (auto& v : w.gamma) v=1+random_float()/4;
        std::vector<float> qkv(size_t(c)*nt),z(size_t(vn)*nt),alpha(hv*nt),beta(hv*nt),initial_h(c*3),initial_s(size_t(s)*vn);
        for (auto* vector : {&qkv,&z,&alpha,&beta,&initial_h,&initial_s}) for (auto& v : *vector) v=random_float()/8;
        for (unsigned h=0;h<hv;++h) {
            alpha[h]=(h%4==0 ? -32 : h%4==1 ? 32 : h%4==2 ? -16 : 0);
            beta[h]=(h%3==0 ? -32 : h%3==1 ? 32 : 0);
        }
        // Zero Q/K head 0 exercises the absolute L2 epsilon floor.
        for (unsigned j=0;j<s;++j) {
            for (unsigned tap=0;tap<3;++tap) { initial_h[3*j+tap]=0;initial_h[3*(hk*s+j)+tap]=0; }
            for (unsigned t=0;t<nt;++t) { qkv[t*c+j]=0;qkv[t*c+hk*s+j]=0; }
        }
        std::vector<double> history(initial_h.begin(),initial_h.end()),state(initial_s.begin(),initial_s.end());
        std::vector<double> expected(size_t(vn)*nt),conv(c),raw(vn),gate(hv),update(hv);
        for (unsigned t=0;t<nt;++t) {
            for (unsigned j=0;j<c;++j) {
                double v=0;
                for (unsigned tap=0;tap<3;++tap) v+=history[3*j+tap]*w.conv[4*j+tap];
                v+=double(qkv[t*c+j])*w.conv[4*j+3];
                conv[j]=v/(1+std::exp(-v));
                history[3*j]=history[3*j+1];history[3*j+1]=history[3*j+2];history[3*j+2]=qkv[t*c+j];
            }
            for (unsigned head=0;head<2*hk;++head) {
                double square=1e-6;
                for (unsigned j=0;j<s;++j) square+=conv[head*s+j]*conv[head*s+j];
                for (unsigned j=0;j<s;++j) conv[head*s+j]/=std::sqrt(square);
            }
            for (unsigned h=0;h<hv;++h) {
                const double a=double(alpha[t*hv+h])+w.dt[h];
                gate[h]=std::exp(std::log1p(std::exp(a))*w.a[h]);
                update[h]=1/(1+std::exp(-double(beta[t*hv+h])));
            }
            for (unsigned h=0;h<hv;++h) for (unsigned col=0;col<s;++col) {
                double prior=0;
                for (unsigned row=0;row<s;++row) prior+=state[(row*hv+h)*s+col]*conv[hk*s+(h%hk)*s+row];
                const double delta=(conv[2*hk*s+h*s+col]-gate[h]*prior)*update[h];
                double out=0;
                for (unsigned row=0;row<s;++row) {
                    auto& current=state[(row*hv+h)*s+col];
                    current=current*gate[h]+conv[hk*s+(h%hk)*s+row]*delta;
                    out+=current*conv[(h%hk)*s+row];
                }
                raw[h*s+col]=out/std::sqrt(double(s));
            }
            for (unsigned h=0;h<hv;++h) {
                double square=0;
                for (unsigned j=0;j<s;++j) square+=raw[h*s+j]*raw[h*s+j];
                const double inv=1/std::sqrt(square/s+1e-6);
                for (unsigned j=0;j<s;++j)
                    expected[t*vn+h*s+j]=raw[h*s+j]*inv*w.gamma[j]/(1+std::exp(-double(z[t*vn+h*s+j])));
            }
        }
        GdnCompute block(gpu,hk,hv,w,nt);block.reset(initial_h.data(),initial_s.data());
        const auto submits_before=gpu.stats().submits;
        const float* got=block.evaluate(qkv.data(),z.data(),alpha.data(),beta.data(),nt);
        if (gpu.stats().submits-submits_before!=1)
            throw std::runtime_error("GDN chain did not submit as one batch");
        for (size_t i=0;i<expected.size();++i) scores.check(got[i],expected[i]);
        for (size_t i=0;i<state.size();++i) scores.check(block.state()[i],state[i]);
        for (size_t i=0;i<history.size();++i) scores.check(block.history()[i],history[i]);
        ++scores.cases;
        // Replaying the same sequence one token at a time must carry the same
        // history and recurrence as a single multi-token call.
        block.reset(initial_h.data(),initial_s.data());
        for (unsigned t=0;t<nt;++t) {
            got=block.evaluate(qkv.data()+t*c,z.data()+t*vn,alpha.data()+t*hv,beta.data()+t*hv,1);
            for (unsigned j=0;j<vn;++j) scores.check(got[j],expected[t*vn+j]);
        }
        for (size_t i=0;i<state.size();++i) scores.check(block.state()[i],state[i]);
        for (size_t i=0;i<history.size();++i) scores.check(block.history()[i],history[i]);
        ++scores.cases;
        block.reset();
        for (size_t i=0;i<state.size();++i) if (block.state()[i]!=0) throw std::runtime_error("GDN state reset failed");
        for (size_t i=0;i<history.size();++i) if (block.history()[i]!=0) throw std::runtime_error("GDN history reset failed");
        expect_failure([&] { block.evaluate(qkv.data(),z.data(),alpha.data(),beta.data(),nt+1); });
        expect_failure([&] { block.evaluate(nullptr,z.data(),alpha.data(),beta.data(),1); });
        OperatorParams bad;bad.width=128;bad.rows=hk;bad.experts=hv;bad.tokens=1;
        auto tiny=gpu.make_buffer(4);
        expect_failure([&] { gpu.dispatch(Operator::gdn_step,{&tiny,&tiny,&tiny,&tiny},bad); });
        bad.experts=hv+1;
        auto a=gpu.make_buffer(4),b=gpu.make_buffer(4),o=gpu.make_buffer(4),r=gpu.make_buffer(4);
        expect_failure([&] { gpu.dispatch(Operator::gdn_step,{&a,&b,&o,&r},bad); });
        expect_failure([&] { GdnCompute invalid(gpu,0,hv,w,nt); });
    }
}
} // namespace
