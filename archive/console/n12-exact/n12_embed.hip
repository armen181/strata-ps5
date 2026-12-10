// n12_embed.hip (12 Nov 2026): token ids -> rows of the compact embedding table (patch embed-compact in exact_patch.py).
// A token without a row maps to row 0; the host places every token it hands to the main model before the gather.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace n12 {
__global__ void embed_remap_k(const int32_t* tok, const int32_t* map, int32_t* out, int n, int n_vocab) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        const int t = tok[i];
        const int r = (t >= 0 && t < n_vocab) ? map[t] : -1;
        out[i] = r >= 0 ? r : 0;
    }
}
void embed_remap(const int32_t* tok, const int32_t* map, int32_t* out, int n, int n_vocab, void* stream) {
    if (n > 0) embed_remap_k<<<(n + 255) / 256, 256, 0, (hipStream_t) stream>>>(tok, map, out, n, n_vocab);
}
}  // namespace n12
