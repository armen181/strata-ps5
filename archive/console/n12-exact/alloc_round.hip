// alloc_round.hip (n12, 12 Nov 2026): does hipMalloc round allocations up on gfx1013 (report 11's unexplained 219 MiB
// around the 300 native dense matrices)? Allocates N buffers of sizes like the dense matrices (1-13 MiB, not 2 MiB
// multiples), then one buffer of the same total, and compares hipMemGetInfo and mem_info_gtt_used with the request.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>
static long long gtt() { std::ifstream f("/sys/class/drm/card0/device/mem_info_gtt_used"); long long v = -1; f >> v; return v; }
int main(int argc, char** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 300;
    hipFree(0);
    size_t f0, t; hipMemGetInfo(&f0, &t); const long long g0 = gtt();
    std::mt19937 rng(1); std::vector<void*> v; size_t req = 0;
    for (int i = 0; i < n; ++i) {
        size_t sz = ((1u << 20) + rng() % (12u << 20)) / 256 * 256;
        void* p = nullptr;
        if (hipMalloc(&p, sz) != hipSuccess) { printf("hipMalloc failed at %d\n", i); break; }
        v.push_back(p); req += sz;
    }
    size_t f1; hipMemGetInfo(&f1, &t); const long long g1 = gtt();
    printf("separate: %zu allocations, requested %.1f MiB; hipMemGetInfo free fell %.1f MiB; gtt_used rose %.1f MiB "
           "(%.2f MiB per allocation over the request)\n", v.size(), req / 1048576.0, (f0 - f1) / 1048576.0,
           (g1 - g0) / 1048576.0, ((g1 - g0) - (double) req) / 1048576.0 / v.size());
    for (void* p : v) hipFree(p);
    size_t f2; hipMemGetInfo(&f2, &t); const long long g2 = gtt();
    void* one = nullptr;
    if (hipMalloc(&one, req) != hipSuccess) { printf("single hipMalloc of %.1f MiB failed\n", req / 1048576.0); return 1; }
    size_t f3; hipMemGetInfo(&f3, &t); const long long g3 = gtt();
    printf("single: requested %.1f MiB; hipMemGetInfo free fell %.1f MiB; gtt_used rose %.1f MiB\n", req / 1048576.0,
           (f2 - f3) / 1048576.0, (g3 - g2) / 1048576.0);
    hipFree(one);
    return 0;
}
