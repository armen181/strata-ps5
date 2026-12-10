// probe_rates.hip - issue rate of the instructions a GEMV inner loop uses on gfx1013 (8 independent chains a thread,
// 144 blocks of 256 threads, inline asm so the instruction is the one named). Rates are per lane per clock relative
// to v_fmac_f32 (= 1.0 at full rate).
#include <hip/hip_runtime.h>
#include <cstdio>

#define CHAIN8(INSN)                                                                         \
    asm volatile(INSN : "+v"(a0) : "v"(b), "v"(c)); asm volatile(INSN : "+v"(a1) : "v"(b), "v"(c)); \
    asm volatile(INSN : "+v"(a2) : "v"(b), "v"(c)); asm volatile(INSN : "+v"(a3) : "v"(b), "v"(c)); \
    asm volatile(INSN : "+v"(a4) : "v"(b), "v"(c)); asm volatile(INSN : "+v"(a5) : "v"(b), "v"(c)); \
    asm volatile(INSN : "+v"(a6) : "v"(b), "v"(c)); asm volatile(INSN : "+v"(a7) : "v"(b), "v"(c));

template <int K>
__global__ void __launch_bounds__(256) rate_kernel(float* out, int iters, float seed) {
    float a0 = seed, a1 = seed + 1, a2 = seed + 2, a3 = seed + 3, a4 = seed + 4, a5 = seed + 5, a6 = seed + 6, a7 = seed + 7;
    float b = seed * 0.5f, c = seed * 0.25f;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (K == 0) { CHAIN8("v_fmac_f32 %0, %1, %2") }
            if (K == 1) { CHAIN8("v_fma_mix_f32 %0, %1, %2, %0 op_sel_hi:[1,1,0]") }
            if (K == 2) { CHAIN8("v_pk_fma_f16 %0, %1, %2, %0") }
            if (K == 3) { CHAIN8("v_fma_mix_f32 %0, %1, %2, %0 op_sel_hi:[0,1,0]") }
            if (K == 4) { CHAIN8("v_perm_b32 %0, %1, %2, %0") }
            if (K == 5) { CHAIN8("v_cvt_f32_ubyte1 %0, %1") }
            if (K == 6) { CHAIN8("v_pk_add_f16 %0, %1, %0") }
            if (K == 7) { CHAIN8("v_and_or_b32 %0, %1, %2, %0") }
            if (K == 8) { CHAIN8("v_fma_f32 %0, %1, %2, %0") }
        }
    }
    out[blockIdx.x * 256 + threadIdx.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

int main() {
    float* out;
    hipMalloc(&out, 144 * 256 * 4);
    hipEvent_t e0, e1;
    hipEventCreate(&e0);
    hipEventCreate(&e1);
    const char* names[] = {"v_fmac_f32", "v_fma_mix_f32 (f16 x f16 + f32)", "v_pk_fma_f16", "v_fma_mix_f32 (f32 x f16 + f32)",
                           "v_perm_b32", "v_cvt_f32_ubyte1", "v_pk_add_f16", "v_and_or_b32", "v_fma_f32 (VOP3)"};
    const int iters = 20000;
    double base = 0;
    for (int k = 0; k < 9; ++k) {
        auto run = [&](int kk) {
            switch (kk) {
                case 0: rate_kernel<0><<<144, 256>>>(out, iters, 1.0f); break;
                case 1: rate_kernel<1><<<144, 256>>>(out, iters, 1.0f); break;
                case 2: rate_kernel<2><<<144, 256>>>(out, iters, 1.0f); break;
                case 3: rate_kernel<3><<<144, 256>>>(out, iters, 1.0f); break;
                case 4: rate_kernel<4><<<144, 256>>>(out, iters, 1.0f); break;
                case 5: rate_kernel<5><<<144, 256>>>(out, iters, 1.0f); break;
                case 6: rate_kernel<6><<<144, 256>>>(out, iters, 1.0f); break;
                case 7: rate_kernel<7><<<144, 256>>>(out, iters, 1.0f); break;
                case 8: rate_kernel<8><<<144, 256>>>(out, iters, 1.0f); break;
            }
        };
        run(k);
        hipDeviceSynchronize();
        hipEventRecord(e0);
        run(k);
        hipEventRecord(e1);
        hipEventSynchronize(e1);
        float ms = 0;
        hipEventElapsedTime(&ms, e0, e1);
        const double insn = 144.0 * 256 * iters * 32;   // lane-instructions
        const double rate = insn / (ms * 1e-3) / 1e12;   // T lane-instr / s
        if (k == 0) base = rate;
        std::printf("%-34s %8.3f ms  %6.3f T lane-instr/s  %5.2f x v_fmac_f32\n", names[k], ms, rate, rate / base);
    }
    return 0;
}
