// kv_alias_probe: can the host KV copy be pinned in steps and still be one flat GPU range? (10 Nov 2026)
//
// Option A of investigations-2026-11-10/06-engine-code.md section 1.5: reserve the whole address range once,
// then hipHostRegister it in steps. The kernels index one flat device pointer, so this only works if the
// device pointers of the separate registrations line up (d_i == d_0 + i * step). This program checks that,
// checks a GPU read and write across a step boundary, and prints HIP's memory figures and VMM support.
//
// Build: hipcc --offload-arch=gfx1013 -O2 kv_alias_probe.hip -o kv_alias_probe
// Run:   ./kv_alias_probe [step_mib=64] [steps=4]   (pins at most steps * step_mib MiB, then releases it)
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::printf("FAIL %s: %s\n", #x, hipGetErrorString(e_)); return 1; } } while (0)

__global__ void touch(uint32_t* p, size_t n_words, uint32_t salt) {
    size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x;
    if (i < n_words) p[i] = p[i] * 2654435761u + salt;
}

int main(int argc, char** argv) {
    const size_t step = (size_t) (argc > 1 ? std::atoi(argv[1]) : 64) << 20;
    const int steps = argc > 2 ? std::atoi(argv[2]) : 4;
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    size_t free_b = 0, total_b = 0;
    CHECK(hipMemGetInfo(&free_b, &total_b));
    int vmm = 0;
    (void) hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, 0);
    std::printf("device %s %s totalGlobalMem %zu hipMemGetInfo free %zu total %zu vmm %d integrated %d\n",
                prop.name, prop.gcnArchName, (size_t) prop.totalGlobalMem, free_b, total_b, vmm, prop.integrated);

    const size_t span = step * (size_t) steps;
    uint8_t* base = (uint8_t*) mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                                    -1, 0);
    if (base == MAP_FAILED) { std::printf("FAIL mmap\n"); return 1; }
    std::vector<uint8_t*> dev(steps, nullptr);
    bool contiguous = true, identity = true;
    for (int i = 0; i < steps; ++i) {
        uint8_t* h = base + (size_t) i * step;
        std::memset(h, 0, step);                           // the engine registers before touching; both are tried below
        CHECK(hipHostRegister(h, step, hipHostRegisterMapped | hipHostRegisterPortable));
        CHECK(hipHostGetDevicePointer((void**) &dev[i], h, 0));
        CHECK(hipMemGetInfo(&free_b, &total_b));
        const bool line_up = dev[i] == dev[0] + (size_t) i * step;
        contiguous &= line_up;
        identity &= dev[i] == h;
        std::printf("step %d host %p dev %p lines_up %d same_as_host %d hip_free %zu\n", i, (void*) h, (void*) dev[i],
                    (int) line_up, (int) (dev[i] == h), free_b);
    }
    // A GPU pass over a window that crosses the first step boundary, through the first registration's pointer.
    if (steps >= 2 && contiguous) {
        const size_t words = 1 << 20;                      // 4 MiB window centred on the boundary
        uint32_t* hw = (uint32_t*) (base + step - (words * 2));
        for (size_t i = 0; i < words; ++i) hw[i] = (uint32_t) i;
        uint32_t* dw = (uint32_t*) (dev[0] + step - (words * 2));
        hipLaunchKernelGGL(touch, dim3((words + 255) / 256), dim3(256), 0, 0, dw, words, 7u);
        CHECK(hipDeviceSynchronize());
        size_t bad = 0;
        for (size_t i = 0; i < words; ++i) bad += hw[i] != (uint32_t) i * 2654435761u + 7u;
        std::printf("cross-boundary GPU write through registration 0's pointer: %zu wrong words of %zu\n", bad, words);
    } else if (steps >= 2) {
        std::printf("cross-boundary test skipped: registrations do not line up\n");
    }
    // A second layout: register one step, use it, then register the next step later (the grow-on-demand order).
    uint8_t* base2 = (uint8_t*) mmap(nullptr, 2 * step, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                                     -1, 0);
    uint8_t *d0 = nullptr, *d1 = nullptr;
    CHECK(hipHostRegister(base2, step, hipHostRegisterMapped | hipHostRegisterPortable));
    CHECK(hipHostGetDevicePointer((void**) &d0, base2, 0));
    void* tmp = nullptr;
    CHECK(hipMalloc(&tmp, 16 << 20));                      // an unrelated allocation in between
    CHECK(hipHostRegister(base2 + step, step, hipHostRegisterMapped | hipHostRegisterPortable));
    CHECK(hipHostGetDevicePointer((void**) &d1, base2 + step, 0));
    std::printf("later registration: dev0 %p dev1 %p lines_up %d same_as_host %d %d\n", (void*) d0, (void*) d1,
                (int) (d1 == d0 + step), (int) (d0 == base2), (int) (d1 == base2 + step));
    CHECK(hipFree(tmp));
    CHECK(hipHostUnregister(base2 + step));
    CHECK(hipHostUnregister(base2));
    munmap(base2, 2 * step);
    for (int i = 0; i < steps; ++i) CHECK(hipHostUnregister(base + (size_t) i * step));
    munmap(base, span);
    CHECK(hipMemGetInfo(&free_b, &total_b));
    std::printf("RESULT contiguous %d identity %d; after release hip_free %zu\n", (int) contiguous, (int) identity,
                free_b);
    return 0;
}
