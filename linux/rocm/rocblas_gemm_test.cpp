#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

#define HIP_CHECK(x) do { hipError_t e=(x); if(e!=hipSuccess){printf("HIP error: %s (%s:%d)\n", hipGetErrorString(e), __FILE__, __LINE__); return 1;} } while(0)
#define RB_CHECK(x) do { rocblas_status s=(x); if(s!=rocblas_status_success){printf("rocBLAS error: %d (%s:%d)\n", (int)s, __FILE__, __LINE__); return 1;} } while(0)

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 512;
    size_t bytes = (size_t)n * n * sizeof(float);
    printf("n=%d bytes=%zu\n", n, bytes);
    std::vector<float> hA(n*n, 1.0f), hB(n*n, 1.0f), hC(n*n, 0.0f);
    float *dA=nullptr, *dB=nullptr, *dC=nullptr;
    HIP_CHECK(hipMalloc(&dA, bytes));
    HIP_CHECK(hipMalloc(&dB, bytes));
    HIP_CHECK(hipMalloc(&dC, bytes));
    HIP_CHECK(hipMemcpy(dA, hA.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB, hB.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(dC, 0, bytes));
    rocblas_handle handle;
    RB_CHECK(rocblas_create_handle(&handle));
    float alpha = 1.0f, beta = 0.0f;
    RB_CHECK(rocblas_sgemm(handle, rocblas_operation_none, rocblas_operation_none,
                           n, n, n, &alpha, dA, n, dB, n, &beta, dC, n));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(hC.data(), dC, bytes, hipMemcpyDeviceToHost));
    printf("C[0]=%f C[last]=%f expected=%d\n", hC[0], hC[n*n-1], n);
    hipFree(dA); hipFree(dB); hipFree(dC);
    rocblas_destroy_handle(handle);
    bool ok = std::fabs(hC[0] - n) < 1e-3f && std::fabs(hC[n*n-1] - n) < 1e-3f;
    printf(ok ? "GEMM OK\n" : "GEMM WRONG\n");
    return ok ? 0 : 2;
}
