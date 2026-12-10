// probe_isa.hip - what gfx1013 offers for a GEMV inner loop: unaligned global loads, fma_mix, fdot2, pk_fma.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

__global__ void unaligned_probe(const uint8_t* base, uint32_t* out1, uint2* out2, uint4* out4) {
    const int i = threadIdx.x;               // offset i bytes
    out1[i] = *reinterpret_cast<const uint32_t*>(base + 2 * i + 2);   // 2 mod 4
    out2[i] = *reinterpret_cast<const uint2*>(base + 2 * i + 2);
    out4[i] = *reinterpret_cast<const uint4*>(base + 2 * i + 2);
}

// v_fma_mix_f32 from fpext + fma: does the compiler fold it?
__global__ void mix_probe(const __half2* w, const float* x, float* y, int n) {
    float acc = 0.f;
    for (int k = threadIdx.x; k < n; k += blockDim.x) {
        const __half2 h = w[k];
        acc = fmaf(__low2float(h), x[2 * k], acc);
        acc = fmaf(__high2float(h), x[2 * k + 1], acc);
    }
    y[threadIdx.x] = acc;
}

__global__ void pk_probe(const __half2* w, const __half2* x, __half2* y, int n) {
    __half2 acc = __float2half2_rn(0.f);
    for (int k = threadIdx.x; k < n; k += blockDim.x) acc = __hfma2(w[k], x[k], acc);
    y[threadIdx.x] = acc;
}

int main() {
    std::vector<uint8_t> h(4096);
    for (int i = 0; i < 4096; ++i) h[i] = (uint8_t) (i * 7 + 3);
    uint8_t* d; uint32_t* o1; uint2* o2; uint4* o4;
    hipMalloc(&d, 4096); hipMalloc(&o1, 64 * 4); hipMalloc(&o2, 64 * 8); hipMalloc(&o4, 64 * 16);
    hipMemcpy(d, h.data(), 4096, hipMemcpyHostToDevice);
    unaligned_probe<<<1, 64>>>(d, o1, o2, o4);
    hipDeviceSynchronize();
    std::vector<uint32_t> r1(64); std::vector<uint2> r2(64); std::vector<uint4> r4(64);
    hipMemcpy(r1.data(), o1, 64 * 4, hipMemcpyDeviceToHost);
    hipMemcpy(r2.data(), o2, 64 * 8, hipMemcpyDeviceToHost);
    hipMemcpy(r4.data(), o4, 64 * 16, hipMemcpyDeviceToHost);
    int bad1 = 0, bad2 = 0, bad4 = 0;
    for (int i = 0; i < 64; ++i) {
        uint32_t e1; uint2 e2; uint4 e4;
        std::memcpy(&e1, h.data() + 2 * i + 2, 4);
        std::memcpy(&e2, h.data() + 2 * i + 2, 8);
        std::memcpy(&e4, h.data() + 2 * i + 2, 16);
        bad1 += r1[i] != e1;
        bad2 += std::memcmp(&r2[i], &e2, 8) != 0;
        bad4 += std::memcmp(&r4[i], &e4, 16) != 0;
    }
    std::printf("unaligned (2 mod 4) global loads: dword bad %d/64, dwordx2 bad %d/64, dwordx4 bad %d/64\n", bad1, bad2, bad4);
    return 0;
}
