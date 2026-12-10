// n12_mtp.hip (12 Nov 2026): two small kernels for the MTP drafter's experts (patch mtp-keep in exact_patch.py).
//   mtp_hist : counts the router's picks per expert (STRATA_PS5_MTP_HIST=1, a usage profile)
//   mtp_remap: expert ids -> slots of the compact kept set (STRATA_PS5_MTP_KEEP=file); every pick is already a kept
//              expert (route-resident with an unbounded margin runs first), an unexpected one maps to slot 0.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace n12 {
__global__ void mtp_hist_k(const int32_t* ids, unsigned* hist, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        const int e = ids[i];
        if (e >= 0 && e < 512) atomicAdd(hist + e, 1u);
    }
}
__global__ void mtp_remap_k(int32_t* ids, const int32_t* res, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        const int e = ids[i];
        const int s = (e >= 0 && e < 512) ? res[e] : -1;
        ids[i] = s >= 0 ? s : 0;
    }
}
void mtp_hist(const int32_t* ids, unsigned* hist, int n, void* stream) {
    if (n > 0) mtp_hist_k<<<(n + 255) / 256, 256, 0, (hipStream_t) stream>>>(ids, hist, n);
}
void mtp_remap(int32_t* ids, const int32_t* res, int n, void* stream) {
    if (n > 0) mtp_remap_k<<<(n + 255) / 256, 256, 0, (hipStream_t) stream>>>(ids, res, n);
}
}  // namespace n12
