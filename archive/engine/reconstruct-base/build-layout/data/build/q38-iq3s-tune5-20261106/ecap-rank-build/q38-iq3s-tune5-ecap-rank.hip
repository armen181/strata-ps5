// Isolated PS5 port of Strata PR3545. Entry cap, not a unique-ID cap.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace strata::kernels {
namespace {
constexpr int MaxEntries = 80;
__global__ void ecap_redirect(int32_t* ids, float* w, int n, int k, int cap, bool rank_fold) {
    __shared__ int32_t kept[MaxEntries];
    __shared__ int verdict[MaxEntries];
    if (threadIdx.x == 0) {
        int count = 0;
        for (int i = 0; i < n; ++i) verdict[i] = -1;
        for (int i = 0; i < k; ++i) kept[count++] = ids[i];
        for (int s = 0; s < cap - k; ++s) {
            int best = -1;
            for (int j = k; j < n; ++j)
                if (verdict[j] == -1 && (best < 0 || w[j] > w[best])) best = j;
            if (best < 0) break;
            verdict[best] = -2;
            kept[count++] = ids[best];
        }
        int ranks[MaxEntries];
        for(int q=0;q<count;++q) {
            ranks[q]=99;
            for(int j=0;j<n;++j)
                if((j<k || verdict[j]==-2) && ids[j]==kept[q]) ranks[q]=min(ranks[q],j%k);
        }
        int fold = 0;
        for (int j = k; j < n; ++j) if (verdict[j] == -1) {
            int target=fold%count;
            if(rank_fold) for(int attempt=0;attempt<count;++attempt) {
                int candidate=(fold+attempt)%count;
                if(ranks[candidate]<=j%k) {target=candidate;break;}
            }
            verdict[j]=target;fold=target+1;
        }
    }
    __syncthreads();
    const int i = threadIdx.x;
    if (i < n && verdict[i] >= 0) {
        ids[i] = kept[verdict[i]];
        w[i] = 0.0f;
    }
}
}
void ps5_verify_ecap_rank(int32_t* ids, float* w, int n, int k, int cap, void* stream, bool rank_fold) {
    if (n <= k || cap <= k || cap >= n) return;
    if (n > MaxEntries || k != 10 || n % k || !ids || !w)
        throw std::runtime_error("PS5 verify cap: invalid bounded top10 window");
    ecap_redirect<<<1, MaxEntries, 0, (hipStream_t)stream>>>(ids, w, n, k, cap, rank_fold);
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("PS5 verify cap launch failed");
}
}

#ifdef STRATA_PS5_ECAP_PROBE
static void ck(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    constexpr int K = 10, Capacity = 84;
    int32_t* di = nullptr; float* dw = nullptr;
    ck(hipMalloc(&di, Capacity * sizeof(int32_t)));
    ck(hipMalloc(&dw, Capacity * sizeof(float)));
    std::mt19937 rng(3545512);
    int cases = 0;
    for (int T : {1, 2, 3, 4, 6, 8}) for (int cap : {0, 10, 11, 16, 20, 24, 40, 80, 90})
    for (bool rank_fold : {false,true})
    for (int trial = 0; trial < 12; ++trial) {
        const int n = T * K;
        std::vector<int32_t> ids(Capacity, -1234567), expected;
        std::vector<float> weights(Capacity, 1234.25f), ew;
        for (int t = 0; t < T; ++t) {
            std::vector<int> pool(512); std::iota(pool.begin(), pool.end(), 0);
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int j = 0; j < K; ++j) {
                ids[t*K+j] = pool[j];
                weights[t*K+j] = float(rng() % 17) / 32.0f; // includes ties and zero
            }
        }
        if (trial % 3 == 0) for (int i = K; i < n; ++i) ids[i] = ids[i % K];
        expected = ids; ew = weights;
        if (n > K && cap > K && cap < n) {
            std::vector<int> order(n-K); std::iota(order.begin(), order.end(), K);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return weights[a] > weights[b]; });
            std::vector<int> kept(ids.begin(), ids.begin()+K);
            std::vector<bool> keep(n, false);
            for (int i = 0; i < K; ++i) keep[i] = true;
            for (int s = 0; s < cap-K; ++s) {keep[order[s]]=true; kept.push_back(ids[order[s]]);}
            int fold = 0;
            for (int i = K; i < n; ++i) if (!keep[i]) {
                int target=fold%kept.size();
                if(rank_fold) for(int attempt=0;attempt<(int)kept.size();++attempt) {
                    int candidate=(fold+attempt)%kept.size(),rank=99;
                    for(int j=0;j<n;++j)if(keep[j]&&ids[j]==kept[candidate])rank=std::min(rank,j%K);
                    if(rank<=i%K){target=candidate;break;}
                }
                expected[i]=kept[target];ew[i]=0.0f;fold=target+1;
            }
            if(rank_fold) for(int e=0;e<512;++e) {
                int intended=99,actual=99;
                for(int j=0;j<n;++j) {
                    if(keep[j]&&ids[j]==e)intended=std::min(intended,j%K);
                    if(expected[j]==e)actual=std::min(actual,j%K);
                }
                if(intended!=actual)throw std::runtime_error("rank-preserving reference failed");
            }
        }
        for (int repeat = 0; repeat < 2; ++repeat) {
            ck(hipMemcpy(di, ids.data(), Capacity*4, hipMemcpyHostToDevice));
            ck(hipMemcpy(dw, weights.data(), Capacity*4, hipMemcpyHostToDevice));
            strata::kernels::ps5_verify_ecap_rank(di, dw, n, K, cap, nullptr, rank_fold);
            ck(hipDeviceSynchronize());
            std::vector<int32_t> got(Capacity); std::vector<float> gw(Capacity);
            ck(hipMemcpy(got.data(), di, Capacity*4, hipMemcpyDeviceToHost));
            ck(hipMemcpy(gw.data(), dw, Capacity*4, hipMemcpyDeviceToHost));
            if (got != expected || std::memcmp(gw.data(), ew.data(), Capacity*4)) {
                std::printf("FAIL T=%d cap=%d trial=%d repeat=%d\n",T,cap,trial,repeat); return 1;
            }
        }
        ++cases;
    }
    bool refused = false;
    try {strata::kernels::ps5_verify_ecap_rank(di,dw,90,K,20,nullptr,true);} catch (const std::runtime_error&) {refused=true;}
    if (!refused) return 2;
    ck(hipFree(di)); ck(hipFree(dw));
    std::printf("PASS %d GPU/reference cases twice: 512 IDs, duplicates, ties, zero weights, anchor/padding parity, bounded refusal\n", cases);
}
#endif
